"""Joint final availability of pilot_fleet_frontier deployments (docs/plans/joint-final-estimator.md).

    python scripts/joint_validate.py outputs/figs/pareto-gates/machines/rows/x1-rho0.json --runs 100000 --threads 32

For each budget's final deployment in ``new_ilp`` (``--section`` to change) the user RSMs and the row's gate RSMs are
simulated on shared fault timelines (powder/faults/joint_mc.py). A user RSM is down when it cannot commit itself or a
gate has been down longer than its lease (``threshold_s``, e.g. 45 s). ``--no-gates`` scores the user RSMs alone.
Writes ``<rows dir>/../joint/<row file>`` with one record per budget: the joint estimate next to the row's believed
and (if present) validated independence-product composite.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.faults import catalogue as C  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.ilp import catalogue_machines  # noqa: E402
from powder.faults.joint_mc import joint_availability  # noqa: E402
from powder.faults.library import FaultLibrary  # noqa: E402
from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol  # noqa: E402
from scripts.pilot_fleet_frontier import CATALOGUE, SCENARIO, filter_tier  # noqa: E402


def setup(row: dict):
    """The engine inputs pilot_fleet_frontier.run_one scored this row with."""
    lib = FaultLibrary.load()
    cat = filter_tier(C.load(ROOT / CATALOGUE), row.get("tier", "all"))
    machines = catalogue_machines(lib, cat, scenario_id=SCENARIO, price=row["price"], rate_scale=row["rate_scale"])
    protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    strategy = NodeReplacementStrategy(failure_timeout=600.0, default_node_config=None)
    network = scenario_network_config(lib, SCENARIO).as_network_config(engine=True)
    return {m.machine_id: m for m in machines}, protocol, strategy, cat["horizon_h"] * 3600.0, network


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", type=Path)
    ap.add_argument("--section", default="new_ilp", help="row section holding the deployments (per budget key)")
    ap.add_argument("--budgets", nargs="*", default=None, help="only these budget keys")
    ap.add_argument("--runs", type=int, default=100_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2 * 10**9, help="base seed (disjoint from optimizer/validation)")
    ap.add_argument("--no-gates", action="store_true", help="user RSMs only (shared timelines, no gate term)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    for path in a.rows:
        row = json.loads(path.read_text())
        by_id, protocol, strategy, horizon_s, network = setup(row)
        out_path = a.out or path.parent.parent / "joint" / path.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        done = json.loads(out_path.read_text()) if out_path.exists() else {}
        for key, dep in row[a.section].items():
            if not dep.get("feasible") or (a.budgets and key not in a.budgets) or key in done:
                continue
            gates = [] if a.no_gates else [(g["name"], g["threshold_s"], g["placement"]) for g in dep.get("gates", ())]
            t = time.time()
            j = joint_availability(dep["placements"], gates, by_id, protocol, strategy, horizon_s, network,
                                   runs=a.runs, threads=a.threads, seed=a.seed)
            j["seconds"] = time.time() - t
            j.pop("per_user_joint_availability")
            done[key] = {"cost_per_hour": dep["cost_per_hour"], "believed_nines": dep["nines"],
                         "validated_nines": dep.get("validated", {}).get("nines"), "joint": j}
            out_path.write_text(json.dumps(done, indent=1) + "\n")
            print(f"{path.name} {key}: ${dep['cost_per_hour']:.2f}/h believed {dep['nines']:.3f} "
                  f"validated {done[key]['validated_nines'] or float('nan'):.3f} | joint {j['nines']:.3f} "
                  f"[{j['nines_ci95'][0]:.3f}, {j['nines_ci95'][1]:.3f}] (users alone {j['user_nines']:.3f}, "
                  f"product {j['independent_product_nines']:.3f}) {j['seconds']:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
