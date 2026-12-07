"""Export Fig 11 (sensitivity, scripts/figs/sensitivity_joint.py) as gnuplot data for paper/figs/sensitivity/ (LazyLog style).

    python scripts/figs/export_sensitivity_gnuplot.py [--metric all-up|mean] BASE.json [OVERRIDE.json ...]
    python scripts/figs/export_sensitivity_gnuplot.py outputs/figs/sensitivity-all-up      # all-up run rows

``--metric all-up`` (default): joint availability = fraction of time all RSMs are up (``all_users_up`` of the joint
MC). The target line and miss shading are drawn only when the file's target is on that metric (``target_metric``;
sensitivity_joint.py files select on the per-RSM mean, so their target is not drawn on the all-up scale).
``--metric mean``: the per-RSM mean (the earlier figure).

Points of later files replace those of earlier ones with the same assumed multiplier (e.g. the 2x/2.8x/4x rerun with
larger budgets over the first sweep). Writes ``paper/figs/sensitivity/data/``:
truth.dat (m, true nines, CI low, CI high), expected.dat (m, joint nines at the assumed rates), cost.dat (m, $/h),
unreachable.dat (m), and params.gp (target, x tics, miss shading) that sensitivity.gp loads.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
YLABEL = {"all-up": "Joint availability (nines)", "mean": "Mean RSM availability (nines)"}


def from_all_up_rows(rows_dir: Path) -> dict:
    """scripts/figs/sensitivity_all_up.py rows (one per multiplier) as a sensitivity_joint-style record whose target
    is on the all-up metric. A multiplier with no deployment meeting the target at its assumed rates is unreachable."""
    pts, sla = [], None
    for f in sorted(rows_dir.glob("x*-*.json"), key=lambda q: float(q.stem[1:].split("-")[0])):
        r = json.loads(f.read_text())
        sla = r["target_nines"]
        dep = r.get("deployment")
        rec = lambda j: {"all_users_up": j["all_up"], "all_users_up_se": j["all_up_se"],  # noqa: E731
                         "nines": j["mean_nines"], "nines_ci95": [j["mean_nines"], j["mean_nines"]]}
        if not (r["matched"] and dep):
            pts.append({"assumed_multiplier": r["rate_scale"], "accepted": False})
            continue
        pts.append({"assumed_multiplier": r["rate_scale"], "accepted": True, "cost_per_hour": dep["cost_per_hour"],
                    "joint_at_m": rec(dep["joint_at_m"]), "true_joint": rec(dep["true_joint"])})
    return {"sla_nines": sla, "target_metric": "all-up", "points": pts}


def load(p: Path) -> dict:
    return from_all_up_rows(p / "rows" if (p / "rows").is_dir() else p) if p.is_dir() else json.loads(p.read_text())


def merge(paths: list[Path]) -> tuple[float, list[dict]]:
    sla, pts = None, {}
    for p in paths:
        d = load(p)
        if sla is not None and d["sla_nines"] != sla:
            raise ValueError(f"{p}: target {d['sla_nines']} != {sla}")
        sla = d["sla_nines"]
        pts.update({q["assumed_multiplier"]: q for q in d["points"]})
    return sla, [pts[m] for m in sorted(pts)]


def nines(a: float) -> float:
    return -math.log10(1 - a) if a < 1 else math.inf


def value(rec: dict, metric: str) -> tuple[float, float, float]:
    """(nines, CI low, CI high) of a joint record under ``metric``."""
    if metric == "mean":
        return rec["nines"], rec["nines_ci95"][0], rec["nines_ci95"][1]
    a, se = rec["all_users_up"], rec["all_users_up_se"]
    return nines(a), nines(a - 1.96 * se), nines(min(a + 1.96 * se, 1 - 1e-15))


def main() -> int:
    args = sys.argv[1:]
    metric = "all-up"
    if args[:1] == ["--metric"]:
        metric, args = args[1], args[2:]
    paths = [Path(x) for x in args]
    if not paths:
        print(__doc__)
        return 2
    sla, pts = merge(paths)
    target_metric = load(paths[0]).get("target_metric", "mean")
    show_target = target_metric == metric
    out = ROOT / "paper/figs/sensitivity/data"
    out.mkdir(parents=True, exist_ok=True)
    ok = [p for p in pts if p.get("accepted")]
    w = lambda name, lines: (out / name).write_text("\n".join(lines) + "\n")  # noqa: E731
    tv = {p["assumed_multiplier"]: value(p["true_joint"], metric) for p in ok}
    ev = {p["assumed_multiplier"]: value(p["joint_at_m"], metric)[0] for p in ok}
    w("truth.dat", [f"{m:g} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" for m, v in tv.items()])
    w("expected.dat", [f"{m:g} {v:.4f}" for m, v in ev.items()])
    w("cost.dat", [f"{p['assumed_multiplier']:g} {p['cost_per_hour']:.4f}" for p in ok])
    w("unreachable.dat", [f"{p['assumed_multiplier']:g}" for p in pts if not p.get("accepted")] or ["# none"])
    miss = [m for m, v in tv.items() if v[0] < sla] if show_target else []
    labelled = {0.25, 0.5, 1.0, 2.0, 4.0}   # the rest get a tic without a label (nine labels collide at half column)
    tics = ", ".join((f'"{m:g}x" {m:g}' if m in labelled else f'"" {m:g}')
                     for m in (p["assumed_multiplier"] for p in pts))
    vals = [v for t in tv.values() for v in t[:3]] + list(ev.values()) + ([sla] if show_target else [])
    lo, hi = math.floor(min(vals) * 5 - 0.5) / 5, math.ceil(max(vals) * 5 + 0.5) / 5   # 0.2-nine steps, padded
    lines = [f"SLA = {sla:g}", f"SHOW_TARGET = {int(show_target)}", f'YLABEL = "{YLABEL[metric]}"',
             f"YMIN = {lo:g}; YMAX = {hi:g}; YTIC = 0.2", f"set xtics ({tics})",
             f"XMIN = {pts[0]['assumed_multiplier'] / 1.25:g}; XMAX = {pts[-1]['assumed_multiplier'] * 1.25:g}"]
    if miss:   # misses are contiguous on the optimistic side; shade from the left edge to halfway past the last
        lines.append(f"MISS_HI = {max(miss) * 1.18:g}")
    else:
        lines.append("MISS_HI = 0")
    w("params.gp", lines)
    print(f"{metric}, target {sla:g} ({'drawn' if show_target else 'not drawn: ' + target_metric}): {len(ok)} points, {len(miss)} below target, "
          f"{len(pts) - len(ok)} unreachable -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
