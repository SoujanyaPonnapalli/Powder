"""Verification worker and executor for a live Powder-mode cluster (docs/plans/tidb-pd-gradient-live.md §5).

After a change wave settles (no pending operators and no store-state change for ``quiet_s``), the worker builds the
fleet from PD's Region map (Regions as ILP shards on catalogue machines), runs ``repair_verify.repair_plan`` (MC
re-certification of changed Regions, fleet-target check, budgeted local search, restricted ILP) and, when the spec
enables the executor, submits each move as a PD ``transfer-peer`` operator. Guards: the Region is re-read first and
skipped if its epoch or voters changed; at most ``max_moves_per_wave`` operators, one Region at a time; stop on a
failed operator or a new store failure. Escalations to the global solve are logged, never executed.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping

from powder.faults.transition_costs import ShardSpec

from .live_table import cluster_inputs
from .pd_acceptance import majority_ok
from .regionmap import from_pd_json, parse_stores
from .repair_verify import Certifier, FleetState, FleetTargets, RepairDecision, affected_shards, repair_plan
from .spec import ClusterSpec, load_catalogue

UP_STATES = {"Up"}


class PdApi:
    """PD's HTTP API through the deploy runner (curl on ``node``), as the install stage uses it."""

    def __init__(self, runner, node: str, pd_url: str):
        self.runner, self.node, self.pd_url = runner, node, pd_url

    def get(self, path: str):
        return json.loads(self.runner.run(self.node, f"curl -fsS --max-time 20 {self.pd_url}{path}", timeout=40).stdout)

    def post(self, path: str, body: dict) -> str:
        data = json.dumps(body).replace("'", "'\\''")
        return self.runner.run(self.node, f"curl -fsS -X POST -H 'Content-Type: application/json' --data '{data}' "
                                          f"{self.pd_url}{path}", timeout=40).stdout

    def operator_status(self, region_id: int) -> str | None:
        try:
            text = self.get(f"/pd/api/v1/operators/{region_id}")
        except Exception:
            return None
        m = re.match(r"status: (\w+)", str(text))
        return m.group(1) if m else None


@dataclass
class ClusterView:
    state: FleetState
    region_ids: dict[str, int]                 # shard -> PD Region ID
    epochs: dict[str, tuple[int, int, tuple[int, ...]]]  # shard -> (conf_ver, version, voters)
    machine_to_store: dict[str, int]
    store_group: dict[str, str]                # machine -> "user" / "system"
    region_count: dict[str, int]               # machine -> PD Region count
    down_machines: set[str]


def cluster_view(spec: ClusterSpec, stores_doc: dict, regions_doc: dict, *, price: str | None = None) -> ClusterView:
    inputs = cluster_inputs(spec, stores_doc)
    cat, _ = load_catalogue(spec.catalogue)
    by_id = {m["id"]: m for m in cat["machines"]}
    store_to_machine = inputs.machines
    rmap = from_pd_json(regions_doc, 0.0, stores_doc)
    shards, region_ids, epochs = [], {}, {}
    for r in rmap.regions:
        if not r.voters or any(s not in store_to_machine for s in r.voters):
            continue
        sid = str(r.id)
        shards.append(ShardSpec(sid, 0.0, r.size_mb / 1024.0, tuple(store_to_machine[s] for s in r.voters)))
        region_ids[sid] = r.id
        epochs[sid] = (r.conf_ver, r.version, tuple(sorted(r.voters)))
    from powder.faults.catalogue import machine_price
    machines = set(store_to_machine.values())
    state = FleetState(tuple(shards),
                       {m: machine_price(by_id[m], price or spec.catalogue_price) or 0.0 for m in machines},
                       {m: (by_id[m]["region"], by_id[m].get("az") or by_id[m]["region"]) for m in machines},
                       lambda a, b, same: 0.0, lambda a, b: 0.0, 24.0)
    counts = {int(s["store"]["id"]): int(s.get("status", {}).get("region_count", 0)) for s in stores_doc["stores"]}
    states = parse_stores(stores_doc)
    return ClusterView(state, region_ids, epochs, {m: s for s, m in store_to_machine.items()},
                       {store_to_machine[s]: g for s, g in inputs.groups.items()},
                       {store_to_machine[s]: counts.get(s, 0) for s in store_to_machine},
                       {store_to_machine[s] for s, st in states.items() if s in store_to_machine
                        and st.state not in UP_STATES})


def eligible_for(view: ClusterView) -> Callable[[str, tuple[str, ...]], list[str]]:
    """Replacement machines for ``machine`` in ``placement`` that PD would accept and not undo: Up, same placement
    group, the majority rule holds, and the target holds no more Regions than the source (so balance-region has no
    reason to move it back)."""
    region_of = {m: loc[0] for m, loc in view.state.locations.items()}

    def eligible(machine: str, placement: tuple[str, ...]) -> list[str]:
        rest = [m for m in placement if m != machine]
        out = []
        for e in sorted(view.machine_to_store):
            if (e in placement or e in view.down_machines or view.store_group.get(e) != view.store_group.get(machine)
                    or view.region_count.get(e, 0) > view.region_count.get(machine, 0)):
                continue
            if majority_ok(rest + [e], region_of):
                out.append(e)
        return out
    return eligible


@dataclass
class ExecutionResult:
    submitted: list[tuple[str, int, int]] = field(default_factory=list)   # (shard, from store, to store)
    skipped: list[tuple[str, str]] = field(default_factory=list)          # (shard, reason)
    failed: list[tuple[str, str]] = field(default_factory=list)
    stopped: str = ""


def execute(decision: RepairDecision, view: ClusterView, api: PdApi, *, max_moves: int = 10,
            timeout_s: float = 900.0, poll_s: float = 5.0, clock: Callable[[], float] = time.monotonic,
            sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print) -> ExecutionResult:
    """Submit a local fix's moves as PD transfer-peer operators, one Region at a time, with the guards above."""
    out = ExecutionResult()
    if decision.status != "local_fix":
        if decision.status == "escalate":
            log("repair worker: restricted ILP infeasible; the global solve is logged, not executed")
        return out
    n = 0
    for shard, (old, new) in sorted(decision.moves.items()):
        rid = view.region_ids[shard]
        region = api.get(f"/pd/api/v1/region/id/{rid}")
        voters = tuple(sorted(p["store_id"] for p in region.get("peers", []) if p.get("role_name", "Voter") == "Voter"))
        epoch = region.get("epoch", {})
        if (epoch.get("conf_ver"), epoch.get("version"), voters) != view.epochs[shard]:
            out.skipped.append((shard, "region changed since the plan"))
            continue
        stores = api.get("/pd/api/v1/stores")
        if any(s["store"].get("state_name", "Up") not in UP_STATES and s["store"]["id"] not in voters
               for s in stores["stores"]) and n:
            out.stopped = "a store failed during execution"
            break
        region_of = view.state.locations
        leaving = sorted(set(old) - set(new))
        joining = sorted(set(new) - set(old))
        for src in leaving:
            if n >= max_moves:
                out.stopped = f"max_moves_per_wave ({max_moves}) reached"
                return out
            dst = next((d for d in joining if region_of[d][0] == region_of[src][0]), joining[0])
            joining.remove(dst)
            frm, to = view.machine_to_store[src], view.machine_to_store[dst]
            api.post("/pd/api/v1/operators", {"name": "transfer-peer", "region_id": rid, "from_store_id": frm,
                                              "to_store_id": to})
            n += 1
            # Success is judged from the Region itself: GET /operators/{region} reports the *latest* operator on the
            # Region, and PD often follows a finished move with its own short-lived operator (seen live: the move
            # finished, then a remove-orphan-peer was created and cancelled, and the status read CANCEL).
            deadline = clock() + timeout_s
            status, moved = None, False
            while clock() < deadline:
                now = api.get(f"/pd/api/v1/region/id/{rid}")
                voters_now = {p["store_id"] for p in now.get("peers", []) if p.get("role_name", "Voter") == "Voter"}
                if to in voters_now and frm not in voters_now:
                    moved = True
                    break
                status = api.operator_status(rid)
                if status in ("TIMEOUT", "CANCEL", "REPLACE") and to not in voters_now:
                    break
                sleep(poll_s)
            if not moved:
                out.failed.append((shard, f"operator {status or 'unknown'}; peer not on store {to}"))
                out.stopped = "an operator did not succeed"
                return out
            out.submitted.append((shard, frm, to))
            log(f"repair worker: region {rid} peer {frm} -> {to} done")
    return out


@dataclass
class WaveMonitor:
    """A wave settles once nothing moved (no pending operators, same store states) for ``quiet_s`` after activity."""

    quiet_s: float = 60.0
    clock: Callable[[], float] = time.monotonic
    _last_states: dict[int, str] = field(default_factory=dict)
    _last_activity: float | None = None

    def observe(self, stores_doc: dict, operators: list) -> bool:
        states = {int(s["store"]["id"]): s["store"].get("state_name", "Up") for s in stores_doc["stores"]}
        now = self.clock()
        if operators or (self._last_states and states != self._last_states):
            self._last_activity = now
        self._last_states = states
        if self._last_activity is not None and now - self._last_activity >= self.quiet_s and not operators:
            self._last_activity = None
            return True
        return False


class RepairWorker:
    def __init__(self, spec: ClusterSpec, api: PdApi, targets: FleetTargets, certifier: Certifier,
                 stored_availability: Mapping[tuple[str, ...], float], *, timeline_for=None, global_solve=None,
                 monitor: WaveMonitor | None = None, log: Callable[[str], None] = print, executor_kwargs=None):
        self.spec, self.api, self.targets, self.certifier = spec, api, targets, certifier
        self.stored = dict(stored_availability)
        self.timeline_for, self.global_solve = timeline_for, global_solve
        self.monitor = monitor or WaveMonitor()
        self.log, self.executor_kwargs = log, executor_kwargs or {}
        self.baseline: dict[str, tuple[str, ...]] | None = None
        self.history: list[tuple[RepairDecision, ExecutionResult | None]] = []

    def snapshot(self) -> ClusterView:
        return cluster_view(self.spec, self.api.get("/pd/api/v1/stores"), self.api.get("/pd/api/v1/regions"))

    def start(self) -> None:
        self.baseline = self.snapshot().state.current()

    def poll(self) -> RepairDecision | None:
        """Call periodically; runs the verification (and executor) once per settled wave."""
        if not self.monitor.observe(self.api.get("/pd/api/v1/stores"), self.api.get("/pd/api/v1/operators") or []):
            return None
        return self.run_wave()

    def run_wave(self) -> RepairDecision:
        view = self.snapshot()
        current = view.state.current()
        before = {s: self.baseline.get(s, p) for s, p in current.items()} if self.baseline else current
        waiting = {s for s, p in current.items() if set(p) & view.down_machines}
        affected = affected_shards(before, current, waiting)
        for p, a in self.stored.items():
            self.stored.setdefault(p, a)
        decision = repair_plan(view.state, self.targets, affected, self.certifier, self._availability(current, affected),
                               eligible_for(view), local_search_budget_s=self.spec.powder.local_search_budget_s,
                               timeline_for=self.timeline_for, global_solve=self.global_solve)
        self.log(f"repair worker: wave with {len(affected)} affected Regions -> {decision.status}"
                 + (f" ({len(decision.moves)} moves)" if decision.moves else ""))
        result = None
        if self.spec.powder.verify_execute:
            result = execute(decision, view, self.api, max_moves=self.spec.powder.max_moves_per_wave, log=self.log,
                             **self.executor_kwargs)
        for shard in affected:  # the re-certified values become the stored ones
            if shard in decision.check.certified:
                self.stored[decision.check.certified[shard].placement] = decision.check.certified[shard].availability
        self.baseline = self.snapshot().state.current() if result and result.submitted else current
        self.history.append((decision, result))
        return decision

    def _availability(self, current, affected) -> dict[tuple[str, ...], float]:
        """Stored values for unaffected placements; certify any unaffected placement never certified before."""
        out = dict(self.stored)
        for shard, p in current.items():
            if shard not in affected and p not in out:
                out[p] = self.certifier.certify(p).availability
        return out
