"""Render audited measured distributions, never assumed/example election data.

    python scripts/figs/render_election_calibration.py outputs/tidb/HANDLE/analysis

Static light paper figure; all values remain in elections.csv and summary.json.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Fixed entity identity and non-color line encodings. Palette validated all-pairs;
# direct labels + CSV supply relief for aqua's sub-3:1 mark contrast on white.
SERIES = {3: ("#2a78d6", "-"), 5: ("#eb6834", "--"), 7: ("#1baf7a", "-.")}
INK, SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def render(directory: Path):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("status") != "audited":
        raise ValueError("render only audited measurements")
    with (directory / "elections.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    data = {rf: np.sort([float(r["election_s"]) for r in records if int(r["rf"]) == rf]) for rf in SERIES}
    if any(len(v) != 3000 for v in data.values()):
        raise ValueError("require 3000 physical election trials per RF")
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": SECONDARY,
                         "ytick.color": SECONDARY, "svg.fonttype": "none"}):
        fig, (hist, cdf) = plt.subplots(1, 2, figsize=(8.0, 3.6), facecolor="white")
        fig.subplots_adjust(top=.8, bottom=.25, left=.085, right=.97, wspace=.3)
        lo = min(v[0] for v in data.values())
        hi = max(v[-1] for v in data.values())
        width = .02
        edges = np.arange(max(0, np.floor(lo / width) * width - width), hi + 2 * width, width)
        for (rf, (color, style)), label_p in zip(SERIES.items(), (.2, .5, .8)):
            values = data[rf]
            frequencies, _ = np.histogram(values, edges)
            hist.stairs(frequencies / len(values), edges, color=color, linestyle=style, linewidth=1.5,
                        label=f"RF{rf}")
            x = np.r_[max(0, values[0] - .001), values]
            y = np.r_[0, np.arange(1, len(values) + 1) / len(values)]
            cdf.step(x, y, where="post", color=color, linestyle=style, linewidth=1.5, label=f"RF{rf}")
            i = min(len(values) - 1, int(label_p * len(values)))
            cdf.plot(values[i], (i + 1) / len(values), marker="o", markersize=6,
                     color=color, markeredgecolor="white", markeredgewidth=1.2)
            cdf.annotate(f"RF{rf}", (values[i], (i + 1) / len(values)), xytext=(9, 0),
                         textcoords="offset points", fontsize=8, color=INK, va="center",
                         arrowprops={"arrowstyle": "-", "linewidth": .5, "color": SECONDARY})
        for ax in (hist, cdf):
            ax.set_facecolor("white")
            ax.grid(axis="y", color=GRID, linewidth=.6)
            ax.set_axisbelow(True)
            ax.set_xlabel("Disconnect → captured Leader transition (s)")
            ax.set_xlim(max(0, lo - .05), hi + .1)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, fontsize=8, frameon=False)
        hist.set_ylabel("Fraction per 20 ms bin")
        cdf.set_ylabel("Empirical cumulative probability")
        cdf.set_ylim(0, 1.02)
        fig.suptitle("Measured TiKV leader replacement after a network partition", fontsize=10,
                     x=.085, ha="left", y=.98)
        fig.text(.085, .085, "3,000 physical isolations/RF · nominal timeout 1 s · hibernation off · pre-vote enabled.\n"
                 "Virginia / Ohio / Oregon, fixed placements, low load; gRPC timeout 3 s. Source timing, ≤5 ms uncertainty.\n"
                 "Empirical distributions only—no fitted tail or claim of universal/IID deployment behavior.",
                 fontsize=6.8, color=SECONDARY, va="top", linespacing=1.4)
        for ext in ("png", "svg"):
            fig.savefig(directory / f"election-distributions.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(directory / "election-distributions.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    render(p.parse_args().directory)


if __name__ == "__main__":
    main()
