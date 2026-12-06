"""Figure: optimizer wall seconds per component vs RSMs (rows of scripts/figs/scalability_joint.py).

    python scripts/figs/render_scalability_components.py [--rows outputs/figs/scalability/joint-matched/rows]
        [--out outputs/figs/scalability/joint-matched/components.png]

Lines (log-log), one panel per pricing: candidate generation + screening exact MC, ILP (Gurobi rounds plus the
re-scoring of picks), joint simulation, and re-ILP + re-joint (only where the joint check found a shortfall).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [  # categorical slots 1-4 of the dataviz reference palette, fixed order
    ("MC candidate generation", ("candidates_gen", "candidates_exact"), "#257de0", "o"),
    ("ILP (incl. pick re-scoring)", ("ilp",), "#f47230", "s"),
    ("Joint simulation", ("joint",), "#00b894", "^"),
    ("Re-ILP + re-joint", ("reilp", "rejoint"), "#f2a600", "D"),
]
TITLE = {"rho0": "Independent pricing", "rho1": "Reliability-correlated pricing"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="outputs/figs/scalability/joint-matched/rows")
    ap.add_argument("--out", default="outputs/figs/scalability/joint-matched/components.png")
    a = ap.parse_args()
    rows = {}
    for p in Path(a.rows).glob("*.json"):
        r = json.loads(p.read_text())
        rows.setdefault(r["price"], []).append(r)
    prices = [p for p in ("rho0", "rho1") if p in rows]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(prices), figsize=(3.4 * len(prices), 2.8), sharey=True, squeeze=False)
    for ax, pm in zip(axes[0], prices):
        rs = sorted(rows[pm], key=lambda r: r["num_rsms"])
        for label, keys, color, marker in SERIES:
            pts = [(r["num_rsms"], sum(r["times"].get(k, {}).get("wall_s", 0.0) for k in keys)) for r in rs]
            pts = [(n, s) for n, s in pts if s > 0]
            if pts:
                ax.plot(*zip(*pts), color=color, lw=2, marker=marker, ms=4, label=label)
        tot = [(r["num_rsms"], r["optimizer_wall_s"]) for r in rs]
        ax.plot(*zip(*tot), color=INK2, lw=1, ls="--", label="Total optimizer")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_title(TITLE.get(pm, pm), fontsize=9, color=INK)
        ax.set_xlabel("RSMs deployed")
    axes[0][0].set_ylabel("Wall seconds per solve (184 threads)")
    axes[0][0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    out = Path(a.out)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
