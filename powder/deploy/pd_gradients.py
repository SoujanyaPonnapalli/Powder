"""Gradient-ranked replacement advice for a patched PD (score table version 2).

Plan: ``docs/plans/tidb-pd-gradient-repair.md``. For every Region placement P and every peer slot, the table stores a
first-order model of the steady-state unavailability of ``P - {slot} + {candidate}`` around a *typical* machine of the
slot's region: ``U ~= U_ref + g . (theta_candidate - theta_ref)`` over the failure, recovery and data-loss rates. The
scores rank PD's already-filtered candidates; they are not availability estimates (absolute error can exceed 100%).
Missing or invalid advice defers to PD's own ranking. This module never issues PD operators.

The same request format (version 1, sent by ``infra/tidb/patches/pd-powder-repair.patch``) is served; responses keep
the version-1 fields and add ``score`` (predicted unavailability) and ``tie``.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from powder.deploy.pd_oracle import OracleError, StoreSignature, _store_id

PARAMS = ("failure_rate", "recovery_rate", "data_loss_rate")
#: Model level per replication factor (decided 2026-12-02, plan §0.5).
LEVELS = {3: "NO_ORPHANS", 5: "COLLAPSED_PIPELINE", 7: "SIMPLIFIED"}
DEFAULT_TIE_REL = 0.01
DEFAULT_CAP_FRACTION = 0.25
DEFAULT_CAP_MIN = 4
DEFAULT_CAP_WINDOW_S = 600.0


def level_for(rf: int) -> str:
    if rf in LEVELS:
        return LEVELS[rf]
    return "NO_ORPHANS" if rf <= 3 else "COLLAPSED_PIPELINE" if rf <= 5 else "SIMPLIFIED"


def _finite(value: Any, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise OracleError(f"{name} must be finite")
    if nonnegative and value < 0:
        raise OracleError(f"{name} must be nonnegative")
    return float(value)


def _rates(doc: Any, name: str) -> tuple[float, ...]:
    if not isinstance(doc, dict) or set(doc) != set(PARAMS):
        raise OracleError(f"{name} needs exactly {', '.join(PARAMS)}")
    return tuple(_finite(doc[p], f"{name}.{p}", nonnegative=True) for p in PARAMS)


@dataclass(frozen=True)
class StoreEntry:
    labels: StoreSignature
    rates: tuple[float, ...]
    cost_per_hour: float


@dataclass(frozen=True)
class SlotEntry:
    placement: tuple[int, ...]
    slot_store: int
    reference_store: int | None
    level: str
    u_ref: float
    ref_rates: tuple[float, ...]
    gradient: tuple[float, ...]

    def score(self, rates: Sequence[float]) -> float:
        return self.u_ref + sum(g * (c - r) for g, c, r in zip(self.gradient, rates, self.ref_rates))


class RepairWaveCap:
    """Limits how many Regions of one repair wave the oracle sends to the same store (anti-herding).

    A wave is the decisions of the last ``window_s`` seconds. A store may take a new Region while its count is below
    ``max(min_cap, ceil(max(fraction, 1/candidates) * (wave size + 1)))``: never stricter than an even split over the
    candidates allowed for this Region (same rule as PD's Go scorer). Repeated requests for the same Region replace its earlier pick,
    so PD's patrol re-asking does not inflate counts.
    """

    def __init__(self, fraction: float = DEFAULT_CAP_FRACTION, min_cap: int = DEFAULT_CAP_MIN,
                 window_s: float = DEFAULT_CAP_WINDOW_S, clock: Callable[[], float] = time.monotonic):
        if not 0 < fraction <= 1 or min_cap < 1 or window_s <= 0:
            raise OracleError("cap needs 0 < fraction <= 1, min_cap >= 1 and window_s > 0")
        self.fraction, self.min_cap, self.window_s, self.clock = fraction, min_cap, window_s, clock
        self._events: deque[tuple[float, int, int]] = deque()  # (time, region, store)
        self._region: dict[int, tuple[float, int]] = {}

    def _expire(self) -> None:
        cutoff = self.clock() - self.window_s
        while self._events and self._events[0][0] < cutoff:
            t, region, store = self._events.popleft()
            if self._region.get(region) == (t, store):
                del self._region[region]

    def _counts(self, exclude_region: int) -> tuple[dict[int, int], int]:
        counts: dict[int, int] = {}
        for region, (_, store) in self._region.items():
            if region != exclude_region:
                counts[store] = counts.get(store, 0) + 1
        return counts, sum(counts.values())

    def allowed(self, region: int, store: int, candidates: int = 0) -> bool:
        self._expire()
        counts, total = self._counts(region)
        fraction = max(self.fraction, 1.0 / candidates) if candidates > 0 else self.fraction
        return counts.get(store, 0) < max(self.min_cap, math.ceil(fraction * (total + 1)))

    def record(self, region: int, store: int) -> None:
        now = self.clock()
        self._region[region] = (now, store)
        self._events.append((now, region, store))


@dataclass
class GradientTable:
    model_id: str
    stores: dict[int, StoreEntry]
    slots: list[SlotEntry]
    tie_rel: float = DEFAULT_TIE_REL
    cap: RepairWaveCap = field(default_factory=RepairWaveCap)

    def __post_init__(self) -> None:
        if not self.model_id:
            raise OracleError("model_id is required")
        if not 0 <= self.tie_rel < 1:
            raise OracleError("tie_rel must be in [0, 1)")
        self._by_survivors: dict[tuple[int, ...], list[SlotEntry]] = {}
        seen = set()
        for entry in self.slots:
            key = (entry.placement, entry.slot_store)
            if key in seen:
                raise OracleError(f"duplicate slot {key}")
            seen.add(key)
            if entry.slot_store not in entry.placement or any(s not in self.stores for s in entry.placement):
                raise OracleError("slot references an unknown store")
            survivors = tuple(s for s in entry.placement if s != entry.slot_store)
            self._by_survivors.setdefault(survivors, []).append(entry)

    # -- serialization -------------------------------------------------------
    @classmethod
    def from_dict(cls, doc: Any, *, cap: RepairWaveCap | None = None) -> GradientTable:
        if not isinstance(doc, dict) or doc.get("version") != 2:
            raise OracleError("gradient table must have version 2")
        model_id = doc.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise OracleError("model_id is required")
        stores = {}
        for item in doc.get("stores") or []:
            if not isinstance(item, dict):
                raise OracleError("store must be an object")
            sid = _store_id(item.get("store_id"))
            if sid in stores:
                raise OracleError(f"duplicate store {sid}")
            stores[sid] = StoreEntry(StoreSignature.parse(item.get("labels")), _rates(item.get("rates"), "rates"),
                                     _finite(item.get("cost_per_hour", 0.0), "cost_per_hour", nonnegative=True))
        slots = []
        for item in doc.get("placements") or []:
            if not isinstance(item, dict) or not isinstance(item.get("store_ids"), list) or not item["store_ids"]:
                raise OracleError("placement needs store_ids")
            placement = tuple(sorted(_store_id(s) for s in item["store_ids"]))
            if len(set(placement)) != len(placement):
                raise OracleError("placement contains a duplicate store")
            level = item.get("level")
            if level not in ("SIMPLIFIED", "COLLAPSED_PIPELINE", "NO_ORPHANS", "MERGED_PIPELINE", "FULL"):
                raise OracleError("placement level is required")
            for slot in item.get("slots") or []:
                ref = slot.get("reference_store_id")
                slots.append(SlotEntry(placement, _store_id(slot.get("store_id")),
                                       None if ref is None else _store_id(ref), level,
                                       _finite(slot.get("u_ref"), "u_ref", nonnegative=True),
                                       _rates(slot.get("ref_rates"), "ref_rates"),
                                       tuple(_finite(v, "gradient") for v in _rates_any(slot.get("gradient")))))
        return cls(model_id, stores, slots, _finite(doc.get("tie_rel", DEFAULT_TIE_REL), "tie_rel", nonnegative=True),
                   cap or _cap_from(doc.get("cap")))

    @classmethod
    def load(cls, path: str | Path, **kwargs) -> GradientTable:
        return cls.from_dict(json.loads(Path(path).read_text()), **kwargs)

    def to_dict(self) -> dict[str, Any]:
        placements: dict[tuple[int, ...], list[SlotEntry]] = {}
        for entry in self.slots:
            placements.setdefault(entry.placement, []).append(entry)
        return {
            "version": 2, "model_id": self.model_id, "tie_rel": self.tie_rel,
            "cap": {"fraction": self.cap.fraction, "min_cap": self.cap.min_cap, "window_s": self.cap.window_s},
            "stores": [{"store_id": sid, "labels": vars(s.labels), "cost_per_hour": s.cost_per_hour,
                        "rates": dict(zip(PARAMS, s.rates))} for sid, s in sorted(self.stores.items())],
            "placements": [{"store_ids": list(p), "level": entries[0].level,
                            "slots": [{"store_id": e.slot_store, "reference_store_id": e.reference_store,
                                       "u_ref": e.u_ref, "ref_rates": dict(zip(PARAMS, e.ref_rates)),
                                       "gradient": dict(zip(PARAMS, e.gradient))}
                                      for e in sorted(entries, key=lambda e: e.slot_store)]}
                           for p, entries in sorted(placements.items())],
        }

    # -- advice --------------------------------------------------------------
    def recommend(self, request: Any) -> dict[str, Any]:
        if not isinstance(request, dict) or request.get("version") != 1:
            raise OracleError("request must have version 1")
        event = request.get("event")
        if event not in ("replace", "missing"):
            raise OracleError("only peer replacement and missing-peer repair are supported")
        if request.get("model_id") != self.model_id:
            return self._defer("model_mismatch")
        region_id = _store_id(request.get("region_id"))
        epoch = request.get("epoch")
        if (not isinstance(epoch, dict) or not all(isinstance(epoch.get(k), int) and not isinstance(epoch[k], bool)
                                                   and epoch[k] >= 0 for k in ("version", "conf_ver"))):
            raise OracleError("region epoch is required")
        peers, candidates = request.get("peers"), request.get("candidates")
        if not isinstance(peers, list) or not isinstance(candidates, list):
            raise OracleError("peers and candidates must be arrays")
        old = request.get("old_store_id")
        if event == "replace":
            old = _store_id(old)
        elif old is not None:
            raise OracleError("missing-peer repair cannot name an old store")

        seen, other_down = set(), False
        for peer in peers:
            if not isinstance(peer, dict):
                raise OracleError("peer must be an object")
            sid = _store_id(peer.get("store_id"))
            if sid in seen:
                raise OracleError("duplicate peer store")
            seen.add(sid)
            if peer.get("role") != "voter" or peer.get("witness") is not False:
                return self._defer("unsupported_peer_role")
            if peer.get("pending", False):
                return self._defer("other_peer_unavailable")
            if peer.get("down", False) and sid != old:
                other_down = True
            if not self._matches(sid, peer.get("labels")):
                return self._defer("store_labels_changed")
        if old is not None and old not in seen:
            raise OracleError("old store is not a Region peer")

        cand_ids: list[int] = []
        region_scores: dict[int, float] = {}
        for cand in candidates:
            if not isinstance(cand, dict):
                raise OracleError("candidate must be an object")
            sid = _store_id(cand.get("store_id"))
            if sid in region_scores or sid in seen:
                raise OracleError("duplicate candidate or candidate already a peer")
            region_scores[sid] = _finite(cand.get("region_score"), "candidate region_score", nonnegative=True)
            if self._matches(sid, cand.get("labels")):
                cand_ids.append(sid)

        survivors = tuple(sorted(seen - {old}))
        entries = self._by_survivors.get(survivors)
        if not entries:
            return self._defer("no_gradient_entry")
        if other_down and len(entries[0].placement) < 5:
            return self._defer("other_peer_unavailable")  # RF=3 with two down has no quorum (plan §0.4)
        ranked, _, reason = self.rank(survivors, old, {s: region_scores[s] for s in cand_ids})
        if not ranked:
            return self._defer(reason)
        for i, (sid, score, tie) in enumerate(ranked):
            if self.cap.allowed(region_id, sid, len(ranked)):
                self.cap.record(region_id, sid)
                return {"version": 1, "model_id": self.model_id, "region_id": region_id, "epoch": epoch,
                        "store_id": sid, "score": score, "tie": tie, "reason": "scored" if i == 0 else "scored_capped"}
        return self._defer("store_cap")

    def rank(self, survivors: Sequence[int], old: int | None,
             region_scores: Mapping[int, float]) -> tuple[list[tuple[int, float, bool]], SlotEntry | None, str]:
        """Candidates (``store -> PD region score``) best-first as ``(store, score, tie)``; the same ordering as PD's Go
        scorer (``pkg/schedule/powder``): within ``tie_rel`` of the best by $/h, then region score, then store ID;
        the rest by score, $/h, region score, store ID. Unknown stores are dropped. Empty list + reason if none."""
        entries = self._by_survivors.get(tuple(sorted(survivors)))
        if not entries:
            return [], None, "no_gradient_entry"
        cand_ids = [sid for sid in region_scores if sid in self.stores]
        entry = self._entry_for(entries, old, cand_ids)
        scored = {sid: entry.score(self.stores[sid].rates) for sid in cand_ids}
        if not scored:
            return [], entry, "no_scored_candidate"
        best = min(scored.values())
        ties = [sid for sid, u in scored.items() if u <= best * (1 + self.tie_rel)]
        rest = [sid for sid in scored if sid not in ties]

        def tie_key(sid):
            return (self.stores[sid].cost_per_hour, region_scores[sid], sid)

        order = sorted(ties, key=tie_key) + sorted(rest, key=lambda sid: (scored[sid],) + tie_key(sid))
        return [(sid, scored[sid], sid in ties and len(ties) > 1) for sid in order], entry, ""

    def _entry_for(self, entries: list[SlotEntry], old: int | None, cand_ids: list[int]) -> SlotEntry:
        for e in entries:
            if e.slot_store == old:
                return e
        # Same survivors, different removed store (e.g. a missing peer): prefer the reference in the candidates' region.
        regions = [self.stores[s].labels.region for s in cand_ids]

        def votes(e):
            ref = e.reference_store if e.reference_store is not None else e.slot_store
            return (-sum(r == self.stores[ref].labels.region for r in regions), e.slot_store)
        return min(entries, key=votes)

    def _matches(self, store_id: int, labels: Any) -> bool:
        try:
            actual = StoreSignature.parse(labels)
        except OracleError:
            return False
        entry = self.stores.get(store_id)
        return entry is not None and entry.labels == actual

    def _defer(self, reason: str) -> dict[str, Any]:
        return {"version": 1, "model_id": self.model_id, "store_id": None, "reason": reason}


def _rates_any(doc: Any) -> tuple[float, ...]:
    if not isinstance(doc, dict) or set(doc) != set(PARAMS):
        raise OracleError(f"gradient needs exactly {', '.join(PARAMS)}")
    return tuple(doc[p] for p in PARAMS)


def _cap_from(doc: Any) -> RepairWaveCap:
    if doc is None:
        return RepairWaveCap()
    if not isinstance(doc, dict):
        raise OracleError("cap must be an object")
    return RepairWaveCap(_finite(doc.get("fraction", DEFAULT_CAP_FRACTION), "cap.fraction"),
                         int(doc.get("min_cap", DEFAULT_CAP_MIN)),
                         _finite(doc.get("window_s", DEFAULT_CAP_WINDOW_S), "cap.window_s"))


# -- table construction (offline) -----------------------------------------------------------------------------------

def typical_store(pool: Mapping[int, Any]) -> int:
    """Store whose log failure and recovery rates are closest (L1) to the pool's median; ties by store ID."""
    if not pool:
        raise OracleError("typical_store needs a nonempty pool")

    def logs(r):
        return (math.log(max(r.failure_rate, 1e-300)), math.log(max(r.recovery_rate, 1e-300)))

    xs = {sid: logs(r) for sid, r in pool.items()}
    med = [sorted(v[i] for v in xs.values())[len(xs) // 2] for i in range(2)]
    return min(xs, key=lambda s: (abs(xs[s][0] - med[0]) + abs(xs[s][1] - med[1]), s))


def _slot_job(args):
    placement, slot_index, rates, level, protocol, backend = args
    from powder.markov_builders.raft import build_raft_sensitivity_model
    from powder.markov_solver import steady_state_sensitivity
    from powder.scenario import QualityLevel

    model = build_raft_sensitivity_model(rates, protocol, QualityLevel[level], slot=slot_index, params=PARAMS)
    sens = steady_state_sensitivity(model, backend=backend)
    return sens.unavailability, tuple(float(g) for g in sens.gradient)


def build_gradient_table(placements: Sequence[Sequence[int]], store_rates: Mapping[int, Any],
                         store_labels: Mapping[int, StoreSignature], store_cost: Mapping[int, float], *,
                         protocol: Any, model_id: str, levels: Mapping[int, str] | None = None,
                         backend: str = "auto", workers: int = 1, tie_rel: float = DEFAULT_TIE_REL,
                         cap: RepairWaveCap | None = None,
                         store_group: Mapping[int, str] | None = None) -> GradientTable:
    """Precompute every (placement, slot) entry. ``store_rates`` maps PD store IDs to the ``ExtractedRates`` of the
    physical machine behind each store; stores without rates cannot appear in placements or be scored.
    ``store_group`` (e.g. user vs system stores under the placement rules) limits each slot's typical-machine
    reference to stores of the slot's own group; within it the reference is the most typical store of any region."""
    from powder.markov_builders.raft import SENSITIVITY_RATE_FLOOR

    distinct = sorted({tuple(sorted(int(s) for s in p)) for p in placements})
    for p in distinct:
        if len(set(p)) != len(p) or any(s not in store_rates or s not in store_labels for s in p):
            raise OracleError(f"placement {p} has a duplicate store or a store without rates/labels")
    jobs, keys = [], []
    for p in distinct:
        level = (levels or {}).get(len(p), level_for(len(p)))
        for i, slot_store in enumerate(p):
            # Candidates are any store of the slot's placement domain that the majority rule allows (live plan §3.1),
            # not only the failed peer's region, and the Markov rates do not depend on the region: the reference is a
            # typical machine of the whole domain.
            group = (store_group or {}).get(slot_store)
            pool = {s: r for s, r in store_rates.items()
                    if s not in p and s in store_labels and (store_group or {}).get(s) == group}
            ref = typical_store(pool) if pool else None
            rates = [store_rates[s] for s in p]
            if ref is not None:
                rates[i] = store_rates[ref]
            jobs.append((p, i, rates, level, protocol, backend))
            keys.append((p, slot_store, ref, level, rates[i]))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool_exec:
            results = list(pool_exec.map(_slot_job, jobs))
    else:
        results = [_slot_job(j) for j in jobs]
    slots = []
    for (p, slot_store, ref, level, ref_rates), (u, grad) in zip(keys, results):
        # The chain used the floored rate for an exactly-zero differentiated rate; expand around the same point.
        point = tuple(max(getattr(ref_rates, name), SENSITIVITY_RATE_FLOOR) for name in PARAMS)
        slots.append(SlotEntry(p, slot_store, ref, level, u, point, grad))
    stores = {s: StoreEntry(store_labels[s], tuple(float(getattr(store_rates[s], n)) for n in PARAMS),
                            float(store_cost.get(s, 0.0)))
              for s in store_rates if s in store_labels}
    return GradientTable(model_id, stores, slots, tie_rel, cap or RepairWaveCap())


def update_gradient_table(table: GradientTable, placements: Sequence[Sequence[int]], store_rates: Mapping[int, Any],
                          store_labels: Mapping[int, StoreSignature], store_cost: Mapping[int, float], *,
                          protocol: Any, workers: int = 1, backend: str = "auto",
                          store_group: Mapping[int, str] | None = None) -> tuple[GradientTable, int]:
    """Add entries for placements the table does not cover yet (e.g. after a repair, plan §2), keeping the existing
    entries and the anti-herding state. Returns the new table and the number of placements computed."""
    have = {e.placement for e in table.slots}
    new = sorted({tuple(sorted(int(s) for s in p)) for p in placements} - have)
    if not new:
        return table, 0
    for sid, entry in table.stores.items():
        if sid in store_labels and store_labels[sid] != entry.labels:
            raise OracleError(f"store {sid} labels changed; rebuild the table with a new model_id")
    levels = {len(e.placement): e.level for e in table.slots}
    built = build_gradient_table(new, store_rates, store_labels, store_cost, protocol=protocol,
                                 model_id=table.model_id, levels=levels, backend=backend, workers=workers,
                                 tie_rel=table.tie_rel, cap=table.cap, store_group=store_group)
    stores = {**table.stores, **built.stores}
    return GradientTable(table.model_id, stores, table.slots + built.slots, table.tie_rel, table.cap), len(new)


def write_table(table: GradientTable, path: str | Path) -> None:
    """Atomically replace ``path`` (readers never see a partial file)."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(table.to_dict(), allow_nan=False, indent=1) + "\n")
    os.replace(tmp, path)


class ReloadingTable:
    """Serves ``path`` and reloads it when its modification time changes; the anti-herding state carries over
    while the model ID stays the same. A file that fails to load keeps the last good table (and logs nothing to PD)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._mtime = self.path.stat().st_mtime_ns
        self.table = load_table(self.path)
        self.reload_errors = 0

    @property
    def model_id(self) -> str:
        return self.table.model_id

    def recommend(self, request: Any) -> dict[str, Any]:
        try:
            mtime = self.path.stat().st_mtime_ns
        except OSError:
            mtime = self._mtime
        if mtime != self._mtime:
            self._mtime = mtime
            try:
                fresh = load_table(self.path)
            except (OSError, ValueError):
                self.reload_errors += 1
            else:
                if (isinstance(fresh, GradientTable) and isinstance(self.table, GradientTable)
                        and fresh.model_id == self.table.model_id):
                    fresh.cap = self.table.cap
                self.table = fresh
        return self.table.recommend(request)


def load_table(path: str | Path):
    """Load a version-1 score table or a version-2 gradient table."""
    from powder.deploy.pd_oracle import ScoreTable

    doc = json.loads(Path(path).read_text())
    return GradientTable.from_dict(doc) if isinstance(doc, dict) and doc.get("version") == 2 else ScoreTable.from_dict(doc)
