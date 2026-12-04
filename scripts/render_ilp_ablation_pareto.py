"""Pareto curves of the fleet ILP ablation at 1x: validated nines vs $/h per pricing (docs/plans/ilp-gap-ablation.md).

    python scripts/render_ilp_ablation_pareto.py [--root outputs/ilp-ablation] [--arms G500K SIMPLE-TU-TB FULL]

One point per budget: mean over seeds of the independently validated nines and of the cost; whiskers span the
seeds' range. Baselines (RF 3/5/7, fault-blind and cheapest-first) are grey markers, validated where available.
Writes ``<root>/pareto-x1.png`` and ``.svg``.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# validated categorical slots 1-3 (dataviz reference palette, light); markers + direct labels carry identity too
STYLE = {0: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "D")}
LABEL = {"G500K": "simplified, 500k runs (Gurobi)", "SIMPLE-TU-TB": "simplified, 100k runs",
         "FULL": "full pipeline, 100k runs"}
SHORT = {"G500K": "simplified 500k", "SIMPLE-TU-TB": "simplified 100k", "FULL": "full 100k"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def curve(root: Path, arm: str, price: str):
    pts = defaultdict(list)
    for f in sorted((root / arm).glob(f"s*/rows/x1-{price}.json")):
        for key, v in json.loads(f.read_text())["new_ilp_raw"].items():
            if v.get("feasible") and "validated" in v:
                pts[float(key)].append((v["cost_per_hour"], v["validated"]["nines"]))
    return [(b, [c for c, _ in xs], [n for _, n in xs]) for b, xs in sorted(pts.items())]


def baselines(root: Path, price: str):
    for arm in ("FULL", "G500K"):
        for f in sorted((root / arm).glob(f"s*/rows/x1-{price}.json")):
            r = json.loads(f.read_text())
            return {k: (b["cost_per_hour"], b.get("validated", b)["nines"]) for k, b in r["baselines"].items()}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "outputs/ilp-ablation"))
    ap.add_argument("--arms", nargs="+", default=["G500K", "SIMPLE-TU-TB", "FULL"])
    a = ap.parse_args()
    root = Path(a.root)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, price, title in zip(axes, ("rho0", "rho1"), ("Independent pricing (rho0)", "Reliability-priced (rho1)")):
        for name, (cost, nin) in sorted(baselines(root, price).items()):
            ax.plot(cost, nin, marker="x", ms=6, color=MUTED, lw=0, zorder=2)
            ax.annotate(name, (cost, nin), xytext=(4, -9), textcoords="offset points", fontsize=7, color=MUTED)
        for i, arm in enumerate(a.arms):
            pts = curve(root, arm, price)
            if not pts:
                continue
            color, marker = STYLE[i % 3]
            xs = [st.mean(c) for _, c, _ in pts]
            ys = [st.mean(n) for _, _, n in pts]
            lo = [y - min(n) for y, (_, _, n) in zip(ys, pts)]
            hi = [max(n) - y for y, (_, _, n) in zip(ys, pts)]
            ax.errorbar(xs, ys, yerr=[lo, hi], color=color, marker=marker, ms=6, lw=2, elinewidth=1, capsize=0,
                        mec="white", mew=1.5, label=LABEL.get(arm, arm), zorder=3 + i)
            ax.annotate(SHORT.get(arm, arm), (xs[0], ys[0]), xytext=(8, -3), textcoords="offset points", va="center",
                        fontsize=7.5, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("deployment cost ($/h)")
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("validated availability (nines)")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Fleet ILP at 1x fault rates: 50 RSMs, mean of 3 seeds (whiskers: seed range)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(root / f"pareto-x1.{ext}", dpi=200)
    print(root / "pareto-x1.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
