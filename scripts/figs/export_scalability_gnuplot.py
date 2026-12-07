"""Export scalability rows (scripts/figs/scalability_joint.py) as gnuplot data for paper/figs/scalability (LazyLog).

    python scripts/figs/export_scalability_gnuplot.py --price rho0 --vm-usd-per-h 8.568 \
        outputs/figs/scalability/joint-matched/rows outputs/figs/scalability/capped-markov/rows

Rows dirs are merged in order; a later dir's row replaces an earlier one at the same N (so the capped-Markov run
supersedes full screening where both exist). Writes ``paper/figs/scalability/data/<price>.dat`` with columns
N, optimizer $ per solve (wall seconds x VM $/h), savings $ per month ((rf5-blind - ILP) $/h x 730), ILP/rf5 cost
ratio, ILP joint nines, target nines, optimizer wall seconds, and the rows dir index the point came from.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOURS_PER_MONTH = 730.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", help="rows dirs, later ones take precedence")
    ap.add_argument("--price", default="rho0")
    ap.add_argument("--vm-usd-per-h", type=float, required=True)
    ap.add_argument("--out", default=str(ROOT / "paper/figs/scalability/data"))
    ap.add_argument("--name", default=None, help="data file stem (default: the price, e.g. rho0)")
    a = ap.parse_args()
    pts = {}
    for i, d in enumerate(a.rows):
        for p in Path(d).glob(f"{a.price}-n*.json"):
            r = json.loads(p.read_text())
            if r.get("ilp"):
                pts[r["num_rsms"]] = (i, r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# N optimizer_usd_per_solve savings_usd_per_month ilp_over_rf5 ilp_joint_nines target_nines "
             "optimizer_wall_s source"]
    for n in sorted(pts):
        i, r = pts[n]
        lines.append(f"{n} {r['optimizer_wall_s'] / 3600 * a.vm_usd_per_h:.5f} {r['savings_per_hour'] * HOURS_PER_MONTH:.2f} "
                     f"{r['ilp']['cost_per_hour'] / r['rf5_blind']['cost_per_hour']:.4f} {r['ilp']['joint']['nines']:.4f} "
                     f"{r['target_nines']:.4f} {r['optimizer_wall_s']:.1f} {i}")
    (out / f"{a.name or a.price}.dat").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
