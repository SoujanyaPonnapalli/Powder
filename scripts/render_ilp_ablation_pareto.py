"""Pareto curves of the simplified fleet ILP (Gurobi, 500k exact runs; arm G500K of docs/plans/ilp-gap-ablation.md)
in the style of the paper's Pareto figure (scripts/figs/render.py:pareto).

    python scripts/render_ilp_ablation_pareto.py [--root outputs/ilp-ablation] [--arm G500K]

One ILP point per budget fraction: mean over seeds of the independently validated nines (500k runs per placement)
and of the cost; whiskers span the seeds. The step line is the non-dominated envelope of those points. Baselines
(RF 3/5/7, price-blind and cheapest-first) are the rows' own scores (500k exact runs; not independently validated
in this arm). The ablation ran budget fractions only, so there are no baseline-anchored ILP points or arrows.
Writes ``<root>/pareto-x1.png`` and ``.svg``.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/figs"))

import render as R  # noqa: E402  (style: rcParams, palette, save)
from render import BLUE, INK, INK2, MUTED, PARETO_BASELINES, PARETO_PRICES, pareto_envelope  # noqa: E402

plt = R.plt


def ilp_points(root: Path, arm: str, price: str):
    pts = defaultdict(list)
    for f in sorted((root / arm).glob(f"s*/rows/x1-{price}.json")):
        for key, v in json.loads(f.read_text())["new_ilp_raw"].items():
            if v.get("feasible") and "validated" in v:
                pts[float(key)].append((v["cost_per_hour"], v["validated"]["nines"]))
    return [(st.mean(c for c, _ in xs), st.mean(n for _, n in xs), min(n for _, n in xs), max(n for _, n in xs))
            for _, xs in sorted(pts.items())]


def baselines(root: Path, arm: str, price: str) -> dict:
    f = next(iter(sorted((root / arm).glob(f"s*/rows/x1-{price}.json"))))
    return {k: (b["cost_per_hour"], b.get("validated", b)["nines"]) for k, b in json.loads(f.read_text())["baselines"].items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "outputs/ilp-ablation"))
    ap.add_argument("--arm", default="G500K")
    ap.add_argument("--names", choices=["paper", "powder"], default="paper",
                    help="legend names: paper (ILP / price-blind / cheapest-first) or powder (Powder / random / min cost)")
    a = ap.parse_args()
    powder = a.names == "powder"
    base_names = ({"blind": ("Random placement", "o"), "cheap": ("Min cost placement", "s")} if powder
                  else PARETO_BASELINES)
    root = Path(a.root)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), squeeze=False)
    for ax, pm in zip(axes[0], ("rho0", "rho1")):
        ax.set_title(f"1x faults, {PARETO_PRICES[pm]}", fontsize=9, color=INK, loc="left")
        pts = ilp_points(root, a.arm, pm)
        env = pareto_envelope([(c, n) for c, n, _, _ in pts])
        xs, ys = [], []
        for (c, n), nxt in zip(env, env[1:] + [None]):
            xs += [c] if nxt is None else [c, nxt[0]]
            ys += [n] if nxt is None else [n, n]
        ax.plot(xs, ys, color=INK2, linewidth=1.4, zorder=2)
        for c, n, lo, hi in pts:
            ax.errorbar([c], [n], yerr=[[n - lo], [hi - n]], fmt="o", ms=5.5, color=BLUE, mec="white", mew=1.2,
                        ecolor=BLUE, elinewidth=0.8, zorder=5)
        for name, (bc, bn) in sorted(baselines(root, a.arm, pm).items()):
            ax.plot([bc], [bn], base_names[name.split("-")[1]][1], ms=7, mfc="white", mec=INK2, mew=1.3, zorder=4)
            ax.annotate(f"RF{name[2]}", (bc, bn), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_xlabel("Cluster cost, $/h (machines)")
        ax.set_ylabel("Availability (nines)")
    handles = [plt.Line2D([], [], color=INK2, lw=1.4, label="Powder Pareto frontier" if powder else "ILP Pareto frontier"),
               plt.Line2D([], [], ls="", marker="o", ms=6, color=BLUE, mec="white",
                          label="Powder placement" if powder else "ILP (Gurobi, 500k runs): max availability at budget"),
               *[plt.Line2D([], [], ls="", marker=mk, ms=7, mfc="white", mec=INK2, label=lb)
                 for lb, mk in base_names.values()]]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.01, ("Powder" if powder else "ILP") + ": budgets 10-100% of the unrestricted cost, mean of 3 seeds (whiskers: seed range), "
             "independent validation at 500k runs per placement. Baselines: 500k-run scores. 50 RSMs, 720 h, "
             "no network cost.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 0.9))
    R.save(fig, root / ("pareto-x1-powder" if powder else "pareto-x1"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
