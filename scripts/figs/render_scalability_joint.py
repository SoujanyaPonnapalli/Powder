"""Figure: optimizer VM cost vs savings at matched (joint) availability, against the number of RSMs.

    python scripts/figs/render_scalability_joint.py [--rows outputs/figs/scalability/joint-matched/rows]
        [--vm-usd-per-h 1.428] [--out outputs/figs/scalability/joint-matched/scalability.png]

Rows come from scripts/figs/scalability_joint.py. Monthly reconfiguration: the optimizer runs once a month, so
its cost per month is one solve's wall time x the VM's $/h (the whole VM is occupied); savings per month are
(rf5-blind $/h - matched ILP $/h) x 730 h. One panel per pricing model; log-log. Also writes a CSV table.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HOURS_PER_MONTH = 730.0
BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1, 2 (dataviz reference palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TITLE = {"rho0": "Independent pricing", "rho1": "Reliability-correlated pricing"}


def load(rows_dir: Path, vm: float):
    out = {}
    for p in sorted(rows_dir.glob("*.json")):
        r = json.loads(p.read_text())
        if not r.get("ilp"):
            continue
        out.setdefault(r["price"], []).append({
            "n": r["num_rsms"], "matched": r["matched"],
            "optimizer_usd": r["optimizer_wall_s"] / 3600.0 * vm,
            "savings_usd_month": r["savings_per_hour"] * HOURS_PER_MONTH,
            "rf5_usd_h": r["rf5_blind"]["cost_per_hour"], "ilp_usd_h": r["ilp"]["cost_per_hour"],
            "target_nines": r["target_nines"], "ilp_joint_nines": r["ilp"]["joint"]["nines"],
            "reilps": len(r["iterations"]) - 1, "optimizer_wall_s": r["optimizer_wall_s"],
            **{f"{k}_s": v["wall_s"] for k, v in r["times"].items()}})
    return {k: sorted(v, key=lambda x: x["n"]) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="outputs/figs/scalability/joint-matched/rows")
    ap.add_argument("--vm-usd-per-h", type=float, required=True, help="on-demand $/h of the VM the rows ran on")
    ap.add_argument("--out", default="outputs/figs/scalability/joint-matched/scalability.png")
    ap.add_argument("--prices", nargs="+", default=["rho0", "rho1"])
    ap.add_argument("--rows2", default=None,
                    help="second rows dir (e.g. capped Markov screening), drawn dashed with hollow markers")
    ap.add_argument("--label2", default="capped Markov screening")
    a = ap.parse_args()
    data = load(Path(a.rows), a.vm_usd_per_h)
    data2 = load(Path(a.rows2), a.vm_usd_per_h) if a.rows2 else {}
    prices = [p for p in a.prices if p in data]
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(prices), figsize=(3.4 * len(prices) if len(prices) > 1 else 4.8, 3.0),
                             sharey=True, squeeze=False)
    for ax, pm in zip(axes[0], prices):
        d = data[pm]
        n = [x["n"] for x in d]
        sav = [max(x["savings_usd_month"], 1e-3) for x in d]
        opt = [x["optimizer_usd"] for x in d]
        ax.fill_between(n, opt, sav, where=[s > o for s, o in zip(sav, opt)], color=ORANGE, alpha=0.08, lw=0)
        ax.plot(n, sav, color=ORANGE, lw=2, marker="o", ms=4, label="Savings vs rf5-blind ($/month)")
        ax.plot(n, opt, color=BLUE, lw=2, marker="s", ms=4, label="Optimizer VM cost ($/solve)")
        for x, s in zip(d, sav):   # an unmatched point is hollow (target not reached within the re-ILP limit)
            if not x["matched"]:
                ax.plot([x["n"]], [s], marker="o", ms=7, mfc="white", mec=ORANGE)
        d2 = data2.get(pm, [])
        if d2:   # second method: dashed, hollow markers, same colors (same quantities)
            n2 = [x["n"] for x in d2]
            ax.plot(n2, [max(x["savings_usd_month"], 1e-3) for x in d2], color=ORANGE, lw=1.5, ls="--", marker="o",
                    ms=5, mfc="white", label=f"Savings, {a.label2}")
            ax.plot(n2, [x["optimizer_usd"] for x in d2], color=BLUE, lw=1.5, ls="--", marker="s", ms=5,
                    mfc="white", label=f"Optimizer, {a.label2}")
            n = n + n2
            sav, opt = sav + [max(x["savings_usd_month"], 1e-3) for x in d2], opt + [x["optimizer_usd"] for x in d2]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_title(TITLE.get(pm, pm), fontsize=9, color=INK)
        ax.set_xlabel("RSMs deployed")
        if not d2:   # with a second method the legend carries the names
            ax.text(n[-1], sav[-1] * 1.4, "savings", color=INK2, ha="right", va="bottom", fontsize=8)
            ax.text(n[-1], opt[-1] * 1.4, "optimizer", color=INK2, ha="right", va="bottom", fontsize=8)
    axes[0][0].set_ylabel("US $ per month")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.02, 0.5))
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        keys = sorted({k for dd in (data, data2) for v in dd.values() for x in v for k in x})
        w = csv.DictWriter(f, fieldnames=["price", "method", *keys])
        w.writeheader()
        for tag, dd in (("full", data), ("rows2", data2)):
            for pm, v in dd.items():
                for x in v:
                    w.writerow({"price": pm, "method": tag, **x})
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
