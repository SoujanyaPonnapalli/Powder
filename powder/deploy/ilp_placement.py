"""Deploy a solved per-partition placement (fleet ILP or a baseline) on TiDB (docs/plans/exec-09-live-ilp.md).

A placement plan assigns each key partition of the experiment table (the workload's ``regions_target`` equal row
slices, one pre-split Region each) a replication factor and the TiKV slots that hold its voters::

    {"format": "powder-partition-placement/1", "name": "ilp-7.5", "keys": 1000000,
     "partitions": [{"index": 0, "rf": 5, "slots": ["tikv-1", "tikv-4", ...]}, ...]}

It is realized with PD's own placement rules, in two phases (``POST /pd/api/v1/config/placement-rule`` replaces the
whole rule set, so each phase posts the install's system/experiment rules plus one rule per partition in group
``powder-partitions``, which overrides them on its key ranges):

1. **pinned**: each partition's rule wants ``rf`` voters on exactly its slots (``host in [...]``); PD's rule checker
   moves the replicas;
2. **final**, once every partition's Regions have exactly those voters: the host pins are dropped; each rule keeps
   ``count = rf`` on experiment stores, so PD repairs a failed replica onto any other experiment store (Powder mode
   ranks the candidates by availability, stock PD by its own scores).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .placement import SYSTEM_CLASS, rule_bundles, table_prefix
from .regionmap import RegionMap, from_pd_json, row_key
from .topology import LOCATION_LABELS

FORMAT = "powder-partition-placement/1"
GROUP = "powder-partitions"
# Region only: with region/zone/host labels, stock PD's better-location check moved planned replicas between zones
# within 3 minutes of the pins being dropped (local_placement_check P1), so a baseline drifted from its placement.
# Repairs still spread replicas over regions; Powder mode disables that check and keeps its majority rule.
PARTITION_LOCATION_LABELS = ["region"]
SPLIT_AFTER_S = 120.0


class PlacementPlanError(ValueError):
    pass


@dataclass(frozen=True)
class Partition:
    index: int
    rf: int
    slots: tuple[str, ...]


@dataclass(frozen=True)
class PlacementPlan:
    name: str
    keys: int
    partitions: tuple[Partition, ...]
    doc: dict

    @property
    def buckets(self) -> int:
        return len(self.partitions)


def load_plan(source: str | Path | dict) -> PlacementPlan:
    doc = source if isinstance(source, dict) else json.loads(Path(source).read_text())
    if doc.get("format") != FORMAT:
        raise PlacementPlanError(f"not a {FORMAT} document")
    parts = tuple(Partition(int(p["index"]), int(p["rf"]), tuple(p["slots"])) for p in doc["partitions"])
    if [p.index for p in parts] != list(range(len(parts))):
        raise PlacementPlanError("partitions must be indexed 0..n-1 in order")
    for p in parts:
        if len(p.slots) != p.rf or len(set(p.slots)) != p.rf:
            raise PlacementPlanError(f"partition {p.index}: rf {p.rf} needs {p.rf} distinct slots, got {p.slots}")
    return PlacementPlan(str(doc.get("name", "")), int(doc["keys"]), parts, doc)


def check_plan(plan: PlacementPlan, spec, workload) -> list[str]:
    """Problems with running ``plan`` on ``spec`` with ``workload`` (empty list = fine)."""
    p = []
    slots = {s.name for s in spec.slots}
    for part in plan.partitions:
        if set(part.slots) - slots:
            p.append(f"partition {part.index}: unknown or system slots {sorted(set(part.slots) - slots)}")
    if int(workload.regions_target) != plan.buckets:
        p.append(f"workload.regions_target {workload.regions_target} != {plan.buckets} plan partitions")
    if int(workload.keys) != plan.keys:
        p.append(f"workload.keys {workload.keys} != plan keys {plan.keys}")
    return p


def partition_range(table_id: int, keys: int, buckets: int, b: int) -> tuple[bytes, bytes]:
    """Encoded key range of partition ``b``: rows [ceil(b*keys/B), ceil((b+1)*keys/B)), the first and last partitions
    extended to the table's start and end (the split points of ``SPLIT TABLE ... BETWEEN (0) AND (keys)``)."""
    lo = table_prefix(table_id) if b == 0 else row_key(table_id, -(-b * keys // buckets))
    hi = table_prefix(table_id + 1) if b == buckets - 1 else row_key(table_id, -(-(b + 1) * keys // buckets))
    return lo, hi


def partition_rules(plan: PlacementPlan, table_id: int, *, pinned: bool) -> dict:
    rules = []
    for part in plan.partitions:
        lo, hi = partition_range(table_id, plan.keys, plan.buckets, part.index)
        constraints = [{"key": "machine_class", "op": "notIn", "values": [SYSTEM_CLASS]}]
        if pinned:
            constraints.append({"key": "host", "op": "in", "values": sorted(part.slots)})
        rules.append({"group_id": GROUP, "id": f"partition-{part.index}", "index": 0, "start_key": lo.hex(),
                      "end_key": hi.hex(), "role": "voter", "count": part.rf,
                      "location_labels": PARTITION_LOCATION_LABELS, "isolation_level": "",
                      "label_constraints": constraints})
    return {"group_id": GROUP, "group_index": 20, "group_override": True, "rules": rules}


def rule_set(plan: PlacementPlan, table_id: int, first_user_id: int, spec, *, pinned: bool) -> list[dict]:
    isolation = "" if spec.oracle_enabled else "region"
    return rule_bundles(first_user_id, spec.replication_factor, LOCATION_LABELS + ["machine_class"],
                        data_isolation=isolation) + [partition_rules(plan, table_id, pinned=pinned)]


def targets(plan: PlacementPlan, store_of_slot: dict[str, int]) -> dict[int, frozenset[int]]:
    return {p.index: frozenset(store_of_slot[s] for s in p.slots) for p in plan.partitions}


def mismatches(m: RegionMap, plan: PlacementPlan, table_id: int, want: dict[int, frozenset[int]]) -> list[str]:
    """Partitions whose Regions do not have exactly the planned voters (and no learners or pending peers)."""
    out = []
    for part in plan.partitions:
        lo, hi = partition_range(table_id, plan.keys, plan.buckets, part.index)
        regions = [r for r in m.regions if r.start < hi and (r.end == b"" or r.end > lo)]
        for r in regions:
            if not (lo <= r.start and (r.end != b"" and r.end <= hi)):
                out.append(f"partition {part.index}: Region {r.id} crosses the partition boundary")
            elif frozenset(r.voters) != want[part.index] or r.learners or r.pending:
                out.append(f"partition {part.index}: Region {r.id} voters {sorted(r.voters)}, want "
                           f"{sorted(want[part.index])}" + (" (learners/pending)" if r.learners or r.pending else ""))
    return out


def store_of_slot(stores_doc: dict) -> dict[str, int]:
    out = {}
    for item in stores_doc.get("stores", []):
        st = item["store"]
        labels = {l["key"]: l["value"] for l in st.get("labels", [])}
        if labels.get("host") and st.get("state_name") != "Tombstone":
            out[labels["host"]] = int(st["id"])
    return out


def apply(plan: PlacementPlan, spec, api, table_id: int, first_user_id: int, *, timeout_s: float = 1800,
          interval_s: float = 10, log: Callable[[str], None] = print, sleep=time.sleep,
          clock=time.monotonic) -> dict:
    """Post the pinned rules, wait for every partition to sit on its slots, then post the final rules. ``api`` has
    ``get(path)`` / ``post(path, body)`` (e.g. :class:`powder.deploy.repair_worker.PdApi`). Returns a record."""
    sos = store_of_slot(api.get("/pd/api/v1/stores"))
    missing = sorted({s for p in plan.partitions for s in p.slots} - set(sos))
    if missing:
        raise PlacementPlanError(f"slots without a store: {missing}")
    want = targets(plan, sos)
    api.post("/pd/api/v1/config/placement-rule", rule_set(plan, table_id, first_user_id, spec, pinned=True))
    t0 = clock()
    while True:
        m = from_pd_json(api.get("/pd/api/v1/regions"), time.time(), api.get("/pd/api/v1/stores"))
        bad = mismatches(m, plan, table_id, want)
        if not bad:
            break
        if clock() - t0 > timeout_s:
            raise PlacementPlanError(f"placement not reached in {timeout_s:.0f}s: {len(bad)} problems, e.g. {bad[:3]}")
        if any("crosses" in x for x in bad) and clock() - t0 > SPLIT_AFTER_S:
            # PD splits at rule boundaries itself; once seen live it did not (local_powder_check): ask explicitly
            keys = sorted({k for i in range(plan.buckets)
                           for k in partition_range(table_id, plan.keys, plan.buckets, i)})
            api.post("/pd/api/v1/regions/split", {"split_keys": [k.hex() for k in keys], "retry_limit": 5})
        log(f"  placing partitions: {len(bad)} not yet on their slots, e.g. {bad[0]}")
        sleep(interval_s)
    waited = clock() - t0
    api.post("/pd/api/v1/config/placement-rule", rule_set(plan, table_id, first_user_id, spec, pinned=False))
    log(f"  placement {plan.name!r} reached in {waited:.0f}s; host pins dropped")
    return {"plan": plan.name, "placed_s": waited, "stores": {str(k): sorted(v) for k, v in want.items()}}
