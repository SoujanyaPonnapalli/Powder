"""Fig 11 with a joint-model SLA check (docs/plans/figs-06-sensitivity-ondemand-joint.md).

1. Frontiers under assumed rates m x truth (the fleet ILP optimizes the per-RSM product availability):

    python scripts/pilot_fleet_frontier.py --tier ondemand --scales 1 --prices rho1 \
        --budget-fractions 0.1 0.125 0.15 0.175 0.2 0.25 0.3 0.35 0.4 0.5 0.75 --cheapest-budgets \
        --validate-runs 1000000 --output outputs/figs/sensitivity-ondemand \
        --cache-dir outputs/figs/sensitivity-ondemand/cache

2. This script, per m: walk the saved deployments from the cheapest; skip those whose independent validation at
   rates m misses the SLA; score the next one with the joint estimator (all RSMs on shared fault timelines) at
   rates m. A joint miss is a *violation*: record it and try the next-cheapest. The first joint pass is accepted
   and scored at the true 1x rates, jointly (the plotted value) and per placement (comparable with old Fig 11).
   If nothing passes, the m is reported as needing a pipeline re-run at larger budgets.

    python scripts/figs/sensitivity_joint.py --rows outputs/figs/sensitivity-ondemand/rows --threads 32
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

JOINT_SEED_M = 3 * 10**9      # joint at assumed rates (optimizer: placement hash + b x runs; validation +1e9;
JOINT_SEED_TRUTH = 4 * 10**9  # joint_validate 2e9); joint at 1x
TRUTH_SEED_OFFSET = 7 * 10**9  # per-placement truth, as scripts/figs/sensitivity.py


def nines(a: float) -> float:
    return -math.log10(1 - a) if a < 1 else math.inf


def candidates(row: dict, sla_nines: float) -> list[tuple[str, dict]]:
    """Saved deployments whose validation at the row's rates meets the SLA, cheapest first."""
    ok = [(k, r) for k, r in row["new_ilp"].items() if r.get("feasible") and "placements" in r]
    if any("validated" not in r for _, r in ok):
        raise ValueError(f"x{row['rate_scale']}: rows need --validate-runs")
    ok = [(k, r) for k, r in ok if r["validated"]["nines"] >= sla_nines]
    return sorted(ok, key=lambda kr: (kr[1]["cost_per_hour"], -kr[1]["validated"]["nines"]))


def select(row: dict, sla_nines: float, joint_at_m: Callable[[dict], dict]) -> dict:
    """Walk the candidates with the joint check; returns accepted (key, row, joint) or None, and the violations."""
    rejected = []
    for key, r in candidates(row, sla_nines):
        j = joint_at_m(r)
        if j["nines"] >= sla_nines:
            return {"accepted": (key, r, j), "rejected": rejected}
        rejected.append({"budget": key, "cost_per_hour": r["cost_per_hour"], "believed_nines": r["nines"],
                         "validated_nines": r["validated"]["nines"], "joint_nines": j["nines"],
                         "joint_nines_ci95": j["nines_ci95"]})
    return {"accepted": None, "rejected": rejected}


def _slim(j: dict) -> dict:
    return {k: v for k, v in j.items() if k not in ("per_user_availability", "per_user_joint_availability")}


def main() -> int:
    from powder.faults.joint_mc import joint_availability
    from scripts.joint_validate import setup
    from scripts.pilot_fleet_frontier import validate

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "outputs/figs/sensitivity-ondemand/rows"))
    ap.add_argument("--price", default="rho1")
    ap.add_argument("--sla-nines", type=float, default=5.0)
    ap.add_argument("--joint-runs", type=int, default=1_000_000)
    ap.add_argument("--truth-runs", type=int, default=1_000_000, help="per-placement 1x truth runs")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--output", default=None, help="default: <rows>/../sensitivity-joint.json")
    a = ap.parse_args()
    rows_dir = Path(a.rows)
    out_path = Path(a.output) if a.output else rows_dir.parent / "sensitivity-joint.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}
    done = {p["assumed_multiplier"]: p for p in prev.get("points", [])}
    truth_in = None
    points = []
    for path in sorted(rows_dir.glob(f"x*-{a.price}.json"), key=lambda p: float(p.stem[1:].split("-")[0])):
        row = json.loads(path.read_text())
        m = float(row["rate_scale"])
        if m in done and done[m].get("runs") == a.joint_runs:
            points.append(done[m])
            continue
        t0 = time.time()
        by_id, protocol, strategy, horizon_s, network = setup(row)
        gates = lambda r: [(g["name"], g["threshold_s"], g["placement"]) for g in r.get("gates", ())]  # noqa: E731

        def joint_at_m(r):
            j = _slim(joint_availability(r["placements"], gates(r), by_id, protocol, strategy, horizon_s, network,
                                         runs=a.joint_runs, threads=a.threads, seed=JOINT_SEED_M))
            print(f"  m={m:g} ${r['cost_per_hour']:.2f}/h validated {r['validated']['nines']:.3f} -> joint at m "
                  f"{j['nines']:.3f} [{j['nines_ci95'][0]:.3f}, {j['nines_ci95'][1]:.3f}]", flush=True)
            return j

        sel = select(row, a.sla_nines, joint_at_m)
        point = {"assumed_multiplier": m, "runs": a.joint_runs, "rejected": sel["rejected"],
                 "n_candidates": len(candidates(row, a.sla_nines))}
        if sel["accepted"] is None:
            point.update(accepted=False, needs_rerun=True)
            print(f"m={m:g}: no saved deployment passes the joint check ({len(sel['rejected'])} violations); "
                  "re-run the pipeline with larger budgets", flush=True)
        else:
            key, r, j = sel["accepted"]
            if truth_in is None or truth_in[0] != row.get("tier", "all"):
                truth_in = (row.get("tier", "all"), setup({**row, "rate_scale": 1.0}))
            tb, tp, ts, th, tn = truth_in[1]
            jt = _slim(joint_availability(r["placements"], gates(r), tb, tp, ts, th, tn, runs=a.joint_runs,
                                          threads=a.threads, seed=JOINT_SEED_TRUTH))
            pt = validate(r["placements"], tb, tp, ts, th, tn, a.truth_runs, a.threads, seed_offset=TRUTH_SEED_OFFSET)
            point.update(accepted=True, needs_rerun=False, budget=key, cost_per_hour=r["cost_per_hour"],
                         rf_counts=r.get("rf_counts"), believed_nines=r["nines"],
                         validated_nines=r["validated"]["nines"], joint_at_m=j, true_joint=jt,
                         true_joint_nines=jt["nines"], true_joint_nines_ci95=jt["nines_ci95"],
                         true_per_placement=pt, true_meets_sla=jt["nines"] >= a.sla_nines)
            print(f"m={m:g}: budget {key} ${r['cost_per_hour']:.2f}/h believed {r['nines']:.2f} validated "
                  f"{r['validated']['nines']:.2f} joint@m {j['nines']:.2f} ({len(sel['rejected'])} violations) -> "
                  f"true joint {jt['nines']:.2f} [{jt['nines_ci95'][0]:.2f}, {jt['nines_ci95'][1]:.2f}], "
                  f"per placement {pt['nines']:.2f}  {time.time() - t0:.0f}s", flush=True)
        points.append(point)
        out_path.write_text(json.dumps({"sla_nines": a.sla_nines, "price": a.price, "joint_runs": a.joint_runs,
                                        "truth_runs": a.truth_runs, "points": points}, indent=1) + "\n")
    out_path.write_text(json.dumps({"sla_nines": a.sla_nines, "price": a.price, "joint_runs": a.joint_runs,
                                    "truth_runs": a.truth_runs, "points": points}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
