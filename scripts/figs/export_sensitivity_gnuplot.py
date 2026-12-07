"""Export Fig 11 (sensitivity, scripts/figs/sensitivity_joint.py) as gnuplot data for paper/figs/sensitivity/ (LazyLog style).

    python scripts/figs/export_sensitivity_gnuplot.py BASE.json [OVERRIDE.json ...]

Points of later files replace those of earlier ones with the same assumed multiplier (e.g. the 2x/2.8x/4x rerun with
larger budgets over the first sweep). Writes ``paper/figs/sensitivity/data/``:
truth.dat (m, true nines, CI low, CI high), expected.dat (m, joint nines at the assumed rates), cost.dat (m, $/h),
unreachable.dat (m), and params.gp (target, x tics, miss shading) that sensitivity.gp loads.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def merge(paths: list[Path]) -> tuple[float, list[dict]]:
    sla, pts = None, {}
    for p in paths:
        d = json.loads(p.read_text())
        if sla is not None and d["sla_nines"] != sla:
            raise ValueError(f"{p}: target {d['sla_nines']} != {sla}")
        sla = d["sla_nines"]
        pts.update({q["assumed_multiplier"]: q for q in d["points"]})
    return sla, [pts[m] for m in sorted(pts)]


def main() -> int:
    paths = [Path(x) for x in sys.argv[1:]]
    if not paths:
        print(__doc__)
        return 2
    sla, pts = merge(paths)
    out = ROOT / "paper/figs/sensitivity/data"
    out.mkdir(parents=True, exist_ok=True)
    ok = [p for p in pts if p.get("accepted")]
    w = lambda name, lines: (out / name).write_text("\n".join(lines) + "\n")  # noqa: E731
    w("truth.dat", [f"{p['assumed_multiplier']:g} {p['true_joint_nines']:.4f} {p['true_joint_nines_ci95'][0]:.4f} "
                    f"{p['true_joint_nines_ci95'][1]:.4f}" for p in ok])
    w("expected.dat", [f"{p['assumed_multiplier']:g} {p['joint_at_m']['nines']:.4f}" for p in ok])
    w("cost.dat", [f"{p['assumed_multiplier']:g} {p['cost_per_hour']:.4f}" for p in ok])
    w("unreachable.dat", [f"{p['assumed_multiplier']:g}" for p in pts if not p.get("accepted")] or ["# none"])
    miss = [p["assumed_multiplier"] for p in ok if not p["true_meets_sla"]]
    labelled = {0.25, 0.5, 1.0, 2.0, 4.0}   # the rest get a tic without a label (nine labels collide at half column)
    tics = ", ".join((f'"{m:g}x" {m:g}' if m in labelled else f'"" {m:g}')
                     for m in (p["assumed_multiplier"] for p in pts))
    lines = [f"SLA = {sla:g}", f"set xtics ({tics})",
             f"XMIN = {pts[0]['assumed_multiplier'] / 1.25:g}; XMAX = {pts[-1]['assumed_multiplier'] * 1.25:g}"]
    if miss:   # misses are contiguous on the optimistic side; shade from the left edge to halfway past the last
        lines.append(f"MISS_HI = {max(miss) * 1.18:g}")
    else:
        lines.append("MISS_HI = 0")
    w("params.gp", lines)
    print(f"target {sla:g}: {len(ok)} points, {len(miss)} below target, "
          f"{len(pts) - len(ok)} unreachable -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
