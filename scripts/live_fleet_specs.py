#!/usr/bin/env python3
"""Deployment specs, placement plans and experiment configs for the exec #9 live comparison
(docs/plans/exec-09-live-ilp.md) from a fleet-pipeline result row (scripts/pilot_fleet_frontier.py).

    python scripts/live_fleet_specs.py outputs/exec09-live-fleet/rows/x60-rho1.json --budget 7.5 \
        --out infra/tidb/specs/exec09

Writes, for the ILP deployment (Powder mode) and the rf5-blind baseline (stock PD): ``<name>.spec.yaml`` (every TiKV
a catalogue machine, the same three system stores in both), ``<name>.placement.json`` (partition -> RF and slots, in
the ILP's order) and ``<name>.experiment.yaml`` (12 h uniform workload, emulator, balance-region off). Both runs use
the same run seed, so region/AZ/global outages are identical; each machine's own faults come from its node seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.deploy import ilp_placement as IP  # noqa: E402
from powder.deploy import spec as S  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402

CATALOGUE = "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
SCENARIO = "scenario/canonical-central-az-aware@v3"
SYSTEM_REGIONS = ("us-east-1", "us-east-2", "us-west-2")


def system_machines(cat: dict, exclude: set[str]) -> list[str]:
    """One on-demand machine per system region: the median by node downtime (deterministic), not in any fleet."""
    out = []
    for region in SYSTEM_REGIONS:
        pool = sorted((m for m in cat["machines"] if m["region"] == region and m.get("tier") == "ondemand"
                       and m["id"] not in exclude), key=lambda m: (C.reliability_score(m, 24.0), m["id"]))
        out.append(pool[len(pool) // 2]["id"])
    return out


def deployment(name: str, placements: list[list[str]], system: list[str], *, powder: bool, seed: int, scale: float,
               budget: float | None, capacity: int, pred_unavail: float, keys: int, hours: float, rate: float,
               max_hourly: float) -> tuple[dict, dict, dict]:
    machines = sorted({m for p in placements for m in p})
    slot = {m: f"tikv-{i + 1}" for i, m in enumerate(machines)}
    spec = {
        "handle": "auto", "label": f"exec09 {name}", "scenario": SCENARIO, "seed": seed, "replication_factor": 3,
        "catalogue": CATALOGUE, "catalogue_price": "rho1", "fault_rate_scale": scale,
        "control_plane": {"region": "us-east-1", "pd": 3, "tidb_per_region": 1, "loadgen_per_region": 1,
                          "system_tikv_per_region": 0},
        "slots": {slot[m]: {"machine": m} for m in machines},
        "system_slots": {f"systikv-{i + 1}": {"machine": m} for i, m in enumerate(system)},
        # the simulator replaces a failed node after 600 s (NodeReplacementStrategy(failure_timeout=600))
        "pd_config": {"schedule.max-store-down-time": "10m"},
        "tikv_config": {"raftstore.max-peer-down-duration": "10m"},
        "limits": {"max_hourly_usd": max_hourly, "max_hours": hours + 3},
    }
    if powder:
        # worker targets: one spare Region slot per store (the fleets are packed to capacity, so any repair after a
        # permanent failure adds a 6th Region somewhere) and 25% slack on the predicted unavailability (MC noise)
        spec["oracle"] = {"enabled": True, "verify_execute": True, "targets": {
            "capacity": capacity + 1, "budget": budget, "max_unavailability_ppm": round(pred_unavail * 1e6 * 1.25, 1)}}
    plan = {"format": IP.FORMAT, "name": name, "keys": keys,
            "partitions": [{"index": i, "rf": len(p), "slots": [slot[m] for m in sorted(p)]}
                           for i, p in enumerate(placements)]}
    exp = {"name": f"exec09-{name}", "workload": {"type": "smoke", "key_dist": "uniform", "arrival": "constant",
                                                  "rate_per_region": rate, "duration": f"{hours:g}h", "keys": keys,
                                                  "regions_target": len(placements)},
           "request_timeout": "5s", "prober": {"interval": "1s"}, "injector": "emulator",
           "disable_schedulers": ["balance-region-scheduler"]}
    return spec, plan, exp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("row", type=Path)
    ap.add_argument("--budget", type=float, required=True, help="the ILP budget ($/h modeled) to deploy")
    ap.add_argument("--baseline", default="rf5-blind")
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--rate", type=float, default=500.0)
    ap.add_argument("--keys", type=int, default=1_000_000)
    ap.add_argument("--max-hourly-usd", type=float, default=25.0)
    ap.add_argument("--out", type=Path, default=ROOT / "infra" / "tidb" / "specs" / "exec09")
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    row = json.loads(a.row.read_text())
    key = next(k for k, v in row["budgets"].items() if abs(v - a.budget) < 1e-6)
    ilp = row["new_ilp_raw"][key] if "new_ilp_raw" in row else row["new_ilp"][key]
    if not ilp.get("feasible"):
        raise SystemExit(f"the ILP at ${a.budget}/h is infeasible")
    base = row["baselines"][a.baseline]
    cat = C.load(ROOT / CATALOGUE)
    system = system_machines(cat, {m for p in ilp["placements"] + base["placements"] for m in p})
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, d, powder in (("ilp", ilp, True), (a.baseline, base, False)):
        spec, plan, exp = deployment(name, d["placements"], system, powder=powder, seed=a.seed,
                                     scale=row["rate_scale"], budget=a.budget if powder else None,
                                     capacity=5, pred_unavail=1 - d["mean_availability"], keys=a.keys,
                                     hours=a.hours, rate=a.rate, max_hourly=a.max_hourly_usd)
        exp["placement"] = str((a.out / f"{name}.placement.json").relative_to(ROOT))
        (a.out / f"{name}.spec.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        (a.out / f"{name}.placement.json").write_text(json.dumps(plan, indent=1) + "\n")
        (a.out / f"{name}.experiment.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))
        parsed = S.parse_spec(a.out / f"{name}.spec.yaml")
        S.parse_experiment(a.out / f"{name}.experiment.yaml")
        from powder.deploy.pricing import estimate
        summary[name] = {"machines": len(parsed.slots), "rf_counts": d.get("rf_counts"),
                         "modeled_cost_per_hour": d["cost_per_hour"], "predicted_mean_availability":
                         d["mean_availability"], "aws_hourly_usd": round(estimate(parsed).hourly_total, 2),
                         "spec_hash": parsed.spec_hash()}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
