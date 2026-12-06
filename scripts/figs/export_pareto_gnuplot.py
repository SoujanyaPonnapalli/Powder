"""Export a Pareto run (pilot_fleet_frontier rows) as gnuplot data for paper/figs/pareto/pareto.gp (LazyLog style).

    python scripts/figs/export_pareto_gnuplot.py outputs/figs/pareto-product/machines [all-up|joint-mean|validated]

Writes ``paper/figs/pareto/data/<price>-{frontier,max,min,blind,cheap,arrows}.dat`` for price in rho0, rho1:
frontier = step line of the non-dominated Powder points; max / min = Powder at each baseline's cost / availability
(cost, nines, lower, upper); blind / cheap = random / min-cost placement baselines (cost, nines, label); arrows =
baseline -> Powder point (x0, y0, x1, y1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/figs"))
import render as R  # noqa: E402


def main() -> int:
    rows_dir = Path(sys.argv[1])
    R.PARETO_METRIC = sys.argv[2] if len(sys.argv) > 2 else "all-up"
    out = ROOT / "paper/figs/pareto/data"
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((rows_dir / "rows").glob("x1-*.json")):
        row, price = json.loads(f.read_text()), f.stem.split("-")[1]
        pts = R.pareto_points(row)
        env = R.pareto_envelope([p[k][:2] for p in pts for k in ("max", "min") if p[k]])
        steps = [xy for (c, n), nxt in zip(env, env[1:] + [None]) for xy in ([(c, n)] if nxt is None else [(c, n), (nxt[0], n)])]
        w = lambda name, lines: (out / f"{price}-{name}.dat").write_text("\n".join(lines) + "\n")  # noqa: E731
        w("frontier", [f"{c:.4f} {n:.4f}" for c, n in steps])
        for key in ("max", "min"):
            w(key, [" ".join(f"{v:.4f}" for v in p[key]) for p in pts if p[key]])
        for pol in ("blind", "cheap"):
            w(pol, [f"{p['base'][0]:.4f} {p['base'][1]:.4f} RF{p['rf']}" for p in pts if p["policy"] == pol])
        w("arrows", [f"{p['base'][0]:.4f} {p['base'][1]:.4f} {p[k][0]:.4f} {p[k][1]:.4f}" for p in pts
                     for k in ("max", "min") if p[k]])
        print(f"{price}: {len(pts)} baselines, {len(env)} frontier points -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
