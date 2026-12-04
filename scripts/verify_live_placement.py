#!/usr/bin/env python3
"""Monte Carlo verification of a live run's placements (docs/plans/exec-09-live-ilp.md).

    python scripts/verify_live_placement.py ~/powder-runs/tidb/<HANDLE> <experiment id> [--runs 65000]

Reads PD's Region-map snapshots of the experiment and, for every key partition, the voters of the Region holding its
probe key at the start of the load and at its end; maps stores (host label = slot) to catalogue machines through the
run's spec and scores each placement with the Rust MC at the spec's fault-rate scale -- the same sampler the Powder
agent's verification worker certifies with (catalogue hazard curves, region/AZ outages on). Writes
``<experiment>/mc_verification.json``: per-partition placements and availability, and the means at start and end.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.deploy import collect  # noqa: E402
from powder.deploy.regionmap import row_key  # noqa: E402
from powder.deploy.spec import load_catalogue, parse_spec  # noqa: E402


def partition_placements(m, table_id: int, keys: int, buckets: int, machine_of_store: dict[int, str]):
    out = []
    for b in range(buckets):
        r = m.find(row_key(table_id, int((b + 0.5) * keys / buckets)))
        out.append(sorted(machine_of_store[s] for s in r.voters) if r else None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("experiment")
    ap.add_argument("--runs", type=int, default=65_000, help="MC runs per placement (fleet ILP: 500k/sqrt(scale))")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    exp = a.run_dir / "experiments" / a.experiment
    spec = parse_spec(a.run_dir / "spec.yaml")
    cfg = json.loads((exp / "config.json").read_text())["experiment"]
    table_id = int(json.loads((exp / "prepare.json").read_text())["table_id"])
    keys, buckets = int(cfg["workload"]["keys"]), int(cfg["workload"]["regions_target"])
    series, _ = collect.load_snapshots(exp / "pd" / "snapshots")
    t0, t1 = collect._window(exp, [])
    slot_machine = {s.name: s.machine for s in spec.slots + spec.system_slots}
    start = next((m for m in series.maps if m.ts >= t0), series.maps[0])
    end = series.at(t1)
    machine_of_store = {sid: slot_machine[s.host] for m in series.maps for sid, s in m.stores.items()
                        if s.host in slot_machine}

    from powder.faults import FaultLibrary
    from powder.faults.election_profiles import measured_raft_protocol
    from powder.faults.mc_scoring import catalogue_batch_sampler
    from powder.simulation import NodeReplacementStrategy
    lib, (cat, _) = FaultLibrary.load(), load_catalogue(spec.catalogue)
    protocol, strategy = measured_raft_protocol(), NodeReplacementStrategy(failure_timeout=600.0)
    memo: dict[tuple, dict] = {}

    def score(p):
        key = tuple(p)
        if key not in memo:
            s = catalogue_batch_sampler(lib, cat, list(p), spec.scenario, spec.catalogue_price, protocol, strategy,
                                        include_region_outages=True, rate_scale=spec.fault_rate_scale)(a.runs, 0)
            memo[key] = {"availability": s.mean, "se": s.sample_std / math.sqrt(s.count)}
        return memo[key]

    res = {"runs": a.runs, "fault_rate_scale": spec.fault_rate_scale, "window": [t0, t1]}
    for name, m in (("start", start), ("end", end)):
        pls = partition_placements(m, table_id, keys, buckets, machine_of_store)
        with ThreadPoolExecutor(a.threads) as tp:
            scores = list(tp.map(lambda p: score(p) if p else None, pls))
        avail = [s["availability"] for s in scores if s]
        mean = sum(avail) / len(avail)
        res[name] = {"snapshot_ts": m.ts, "mean_availability": mean, "nines": -math.log10(1 - mean),
                     "partitions": [{"index": b, "machines": p, **(s or {})} for b, (p, s) in enumerate(zip(pls, scores))]}
        print(f"{name}: mean availability {mean:.6f} ({res[name]['nines']:.3f} nines) over {len(avail)} partitions")
    res["changed_partitions"] = [b for b, (x, y) in enumerate(zip(res["start"]["partitions"], res["end"]["partitions"]))
                                 if x["machines"] != y["machines"]]
    (exp / "mc_verification.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {exp / 'mc_verification.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
