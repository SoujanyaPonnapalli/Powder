"""Render the paper figures from the JSON the figure scripts write (PNG + SVG next to the data).

    python scripts/figs/render.py whatif outputs/figs/whatif/x30-rho1-b0.5-h24.json
    python scripts/figs/render.py ladder            # outputs/figs/modeling/{markov,mc}
    python scripts/figs/render.py sensitivity       # outputs/figs/sensitivity/sensitivity.json
    python scripts/figs/render.py sensitivity-joint # outputs/figs/sensitivity-ondemand/sensitivity-joint.json
    python scripts/figs/render.py scalability       # outputs/figs/scalability/past_runs.json
    python scripts/figs/render.py reconfig DIR      # outputs/reconfig-cadence*/summary.json
    python scripts/figs/render.py pareto DIR        # outputs/figs/pareto/{machines,network} (rows/*.json)

Palette: the dataviz reference categorical order (blue, orange, aqua, yellow, ...); text in ink tokens.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
GB_PER_REPLICA = 100.0  # copied per replacement (same assumption as reconfig_cadence.py)
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "svg.fonttype": "none",
})


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):  # append (names like b0.5-h24 contain dots)
        fig.savefig(path.parent / f"{path.name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.parent / (path.name + '.png')}")


# ------------------------------------------------------------------------------------------------ Fig 4

def whatif(path: str) -> None:
    d = json.loads(Path(path).read_text())
    rs = d["results"]
    labels = [f"{r['timeout_min']:g} min" for r in rs]
    y = [r["nines"] for r in rs]
    lo = [r["nines"] - r["nines_ci95"][0] for r in rs]
    hi = [r["nines_ci95"][1] - r["nines"] for r in rs]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    x = range(len(rs))
    ax.bar(x, y, width=0.55, color="white", edgecolor=BLUE, hatch="////", linewidth=1.2, label="Expected (MC estimator)")
    ax.errorbar(x, y, yerr=[lo, hi], fmt="none", ecolor=INK, capsize=4, linewidth=1)
    for i, r in enumerate(rs):
        ax.text(i, r["nines_ci95"][1] + 0.01, f"{r['nines']:.2f}", ha="center", va="bottom", color=INK, fontsize=8)
    floor = min(r["nines_ci95"][0] for r in rs)
    ax.set_ylim(max(0, floor - 0.25), max(r["nines_ci95"][1] for r in rs) + 0.15)
    ax.set_ylabel("Availability (nines)\n-log10(1-A)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"What-if: node replacement timeout ({d['rate_scale']:g}x faults, {d['price']}, "
                 f"{float(d['budget']):.0%} budget, {d['horizon_h']:g} h, {d['runs'] // 1000}k runs/RSM)",
                 fontsize=9, color=INK, loc="left")
    ax2.bar(x, [r["replacements_per_day"] for r in rs], width=0.55, color=ORANGE)
    for i, r in enumerate(rs):
        ax2.text(i, r["replacements_per_day"], f"{r['replacements_per_day'] * GB_PER_REPLICA / 1000:.1f} TB/day",
                 ha="center", va="bottom", fontsize=7, color=INK2)
    ax2.set_ylabel("Replacements\nper day")
    ax2.set_ylim(0, max(r["replacements_per_day"] for r in rs) * 1.25)
    ax2.set_xticks(list(x), labels)
    ax2.set_xlabel("Node replacement timeout")
    save(fig, Path(path).parent / Path(path).name.removesuffix(".json"))


# ------------------------------------------------------------------------------------------------ Fig 13

RUNG_LABEL = {"indep_homog": "Homog.\nEC", "indep_hetero": "+Hetero-\ngeneous", "leaderless_no": "+Up /\nstale",
              "raft_no": "+Leader\nelection", "raft_full": "+Full\npipeline", "mc_nonet": "MC, no\noutages",
              "mc_net": "MC"}


def ladder() -> None:
    base = K.ROOT / "outputs/figs/modeling"
    rsms = json.loads((base / "rsms.json").read_text())
    scales = sorted({r["rate_scale"] for r in rsms})
    ns = sorted({r["n"] for r in rsms})
    fig, axes = plt.subplots(len(scales), len(ns), figsize=(3.2 * len(ns), 2.8 * len(scales)), squeeze=False,
                             sharey=True)
    summary = {}
    for r in rsms:
        ax = axes[scales.index(r["rate_scale"])][ns.index(r["n"])]
        mcs = {}
        for net in ("net", "nonet"):
            p = base / "mc" / f"{r['id']}-{net}.json"
            if p.exists():
                mcs[net] = json.loads(p.read_text())
        if "net" not in mcs:
            ax.set_title(f"{r['id']}: MC missing", fontsize=8)
            continue
        ref = K.nines(mcs["net"]["availability"])
        names, vals, colors, notes = [], [], [], []
        for rung in ("indep_homog", "indep_hetero", "leaderless_no", "raft_no", "raft_full"):
            p = base / "markov" / f"{r['id']}-{rung}.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())
            names.append(RUNG_LABEL[rung])
            if m["status"] != "ok":
                vals.append(0.0)
                colors.append("none")
                notes.append(m["status"])
                continue
            vals.append(K.nines(m["availability"]) - ref)
            colors.append(BLUE)
            notes.append("")
            summary.setdefault(rung, []).append(abs(vals[-1]))
        if "nonet" in mcs:
            names.append(RUNG_LABEL["mc_nonet"])
            vals.append(K.nines(mcs["nonet"]["availability"]) - ref)
            colors.append(AQUA)
            notes.append("")
        x = range(len(vals))
        ax.bar(x, vals, color=colors, edgecolor=[c if c != "none" else MUTED for c in colors], width=0.6)
        for i, (v, note) in enumerate(zip(vals, notes)):
            ax.text(i, v if not note else 0, note or f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=6.5, color=INK2, rotation=90 if note else 0)
        se = mcs["net"]["se"] / max(1e-300, (1 - mcs["net"]["availability"])) / math.log(10)
        ax.axhspan(-1.96 * se, 1.96 * se, color=GRID, zorder=0)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(list(x), names, fontsize=6.5, linespacing=0.95)
        ax.set_title(f"{r['rate_scale']:g}x faults, {r['n']}-node RSM (MC {ref:.2f} nines)", fontsize=8.5,
                     color=INK, loc="left")
    for row in axes:
        row[0].set_ylabel("Estimate - MC (nines)")
    fig.suptitle("Modeling stability: availability estimate error vs Monte Carlo (24 h, region/AZ outages)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, base / "ladder")
    (base / "ladder_summary.json").write_text(json.dumps(
        {k: {"mean_abs_error_nines": sum(v) / len(v), "rsms": len(v)} for k, v in summary.items()}, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------ Fig 11

def sensitivity() -> None:
    """Fig 11. With outputs/figs/sensitivity-new/sensitivity-validated.json (new scoring: re-selection batches +
    independent validation, chosen by validated availability) that curve is the main one and the old scoring is
    drawn faded for comparison; otherwise the old-scoring figure (with any 1x overlay) is drawn."""
    old_path = K.ROOT / "outputs/figs/sensitivity/sensitivity.json"
    new_path = K.ROOT / "outputs/figs/sensitivity-new/sensitivity-validated.json"
    if not new_path.exists():
        return _sensitivity_old(old_path)
    new = json.loads(new_path.read_text())
    old = json.loads(old_path.read_text())
    pts = sorted(new["points"], key=lambda p: p["assumed_multiplier"])
    opts = sorted(old["points"], key=lambda p: p["assumed_multiplier"])
    ms = [p["assumed_multiplier"] for p in pts]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.2), sharex=True)
    ax.plot([p["assumed_multiplier"] for p in opts], [p["true_nines"] for p in opts], color=MUTED, marker="o",
            markersize=3, linewidth=1, alpha=0.7, label="True availability, old scoring")
    ax.plot(ms, [p["validated_nines"] if p.get("validated_nines") is not None else p["believed_nines"] for p in pts],
            color=BLUE, linestyle=":", marker="o", markersize=3, linewidth=1, alpha=0.8,
            label="Believed: validated at the assumed rates (new scoring)")
    err = [[p["true_nines"] - p["true_nines_ci95"][0] for p in pts], [p["true_nines_ci95"][1] - p["true_nines"] for p in pts]]
    ax.errorbar(ms, [p["true_nines"] for p in pts], yerr=err, color=BLUE, marker="o", markersize=5, linewidth=2,
                capsize=3, label="True availability, new scoring")
    ax.axhline(new["sla_nines"], color=RED, linestyle="--", linewidth=1)
    ax.text(ms[0], new["sla_nines"], f" SLA {new['sla_nines']:g} nines", color=INK2, va="bottom", fontsize=8)
    bad = [m for m, p in zip(ms, pts) if not p["true_meets_sla"]]
    if bad:
        ax.axvspan(min(bad) / 1.1, max(bad) * 1.1, color=RED, alpha=0.08, linewidth=0)
    for a in (ax, ax2):
        a.axvline(1.0, color=INK, linestyle=":", linewidth=0.8)
    ax.set_ylabel("Availability (nines)")
    ax.set_title("Sensitivity to reliability input error (truth = 1x, rho1 prices)", fontsize=9, loc="left", color=INK)
    ax.legend(fontsize=7, loc="lower right")
    ax2.plot([p["assumed_multiplier"] for p in opts], [p["cost_per_hour"] for p in opts], color=MUTED, marker="o",
             markersize=3, linewidth=1, alpha=0.7, label="old scoring")
    ax2.plot(ms, [p["cost_per_hour"] for p in pts], color=ORANGE, marker="o", markersize=5, linewidth=2,
             label="new scoring")
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_ylabel("Cluster cost ($/h)")
    ax2.set_xscale("log")
    ax2.set_xticks(ms, [f"{m:g}x" for m in ms])
    ax2.minorticks_off()
    ax2.set_xlabel("Assumed failure rate / true failure rate   (<- optimistic | pessimistic ->)")
    fig.text(0.01, -0.02, "New scoring: 3 fresh 100k-run batches per re-selected placement; deployment chosen by its "
             "1M-run independent validation. Truth: 1M runs/placement on separate seeds.", fontsize=6.5, color=MUTED)
    save(fig, new_path.parent / "sensitivity")


def sensitivity_joint(path: str | None = None) -> None:
    """Fig 11, on-demand catalogue, current fleet ILP (product availability), joint-model check and joint truth
    (scripts/figs/sensitivity_joint.py; docs/plans/figs-06-sensitivity-ondemand-joint.md)."""
    path = Path(path) if path else K.ROOT / "outputs/figs/sensitivity-ondemand/sensitivity-joint.json"
    d = json.loads(path.read_text())
    sla = d["sla_nines"]
    pts = sorted([p for p in d["points"] if p.get("accepted")], key=lambda p: p["assumed_multiplier"])
    allm = sorted(p["assumed_multiplier"] for p in d["points"])
    ms = [p["assumed_multiplier"] for p in pts]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.2), sharex=True)
    old_path = K.ROOT / "outputs/figs/sensitivity-new/sensitivity-validated.json"
    if old_path.exists():
        opts = sorted(json.loads(old_path.read_text())["points"], key=lambda p: p["assumed_multiplier"])
        ax.plot([p["assumed_multiplier"] for p in opts], [p["true_nines"] for p in opts], color=MUTED, marker="o",
                markersize=3, linewidth=1, alpha=0.6, label="True, spot + on-demand catalogue, SLA 5 (2026-11-17)")
        ax2.plot([p["assumed_multiplier"] for p in opts], [p["cost_per_hour"] for p in opts], color=MUTED,
                 marker="o", markersize=3, linewidth=1, alpha=0.6, label="spot + on-demand (2026-11-17)")
    ax.plot(ms, [p["joint_at_m"]["nines"] for p in pts], color=BLUE, linestyle=":", marker="o", markersize=3,
            linewidth=1, alpha=0.8, label="Expected: joint at the assumed rates")
    rej = [(p["assumed_multiplier"], r["joint_nines"]) for p in d["points"] for r in p.get("rejected", ())]
    if rej:
        ax.scatter(*zip(*rej), facecolors="none", edgecolors=ORANGE, s=22, linewidths=1, zorder=3,
                   label="Rejected: joint at the assumed rates below SLA")
    err = [[p["true_joint_nines"] - p["true_joint_nines_ci95"][0] for p in pts],
           [p["true_joint_nines_ci95"][1] - p["true_joint_nines"] for p in pts]]
    ax.errorbar(ms, [p["true_joint_nines"] for p in pts], yerr=err, color=BLUE, marker="o", markersize=5,
                linewidth=2, capsize=3, label="True: joint at 1x (95% CI)")
    missing = [p["assumed_multiplier"] for p in d["points"] if not p.get("accepted")]
    if missing:   # no saved deployment meets the target at the assumed rates (or every one failed the joint check)
        lo, hi = min(missing) / 1.1, max(missing) * 1.1
        for a in (ax, ax2):
            a.axvspan(lo, hi, color=MUTED, alpha=0.12, linewidth=0)
        ax.text(math.sqrt(lo * hi), 0.5, "target unreachable\nwithin saved budgets", transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=7, color=INK2)
    ax.axhline(sla, color=RED, linestyle="--", linewidth=1)
    ax.text(allm[0], sla, f" SLA {sla:g} nines", color=INK2, va="bottom", fontsize=8)
    bad = [m for m, p in zip(ms, pts) if not p["true_meets_sla"]]
    if bad:
        ax.axvspan(min(bad) / 1.1, max(bad) * 1.1, color=RED, alpha=0.08, linewidth=0)
    for a in (ax, ax2):
        a.axvline(1.0, color=INK, linestyle=":", linewidth=0.8)
    ax.set_ylabel("Availability (nines)")
    ax.set_title("Sensitivity to reliability input error (truth = 1x, on-demand, rho1)", fontsize=9, loc="left",
                 color=INK)
    ax.legend(fontsize=6.5, loc="lower right")
    ax2.plot(ms, [p["cost_per_hour"] for p in pts], color=ORANGE, marker="o", markersize=5, linewidth=2,
             label="on-demand, joint-checked")
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_ylabel("Cluster cost ($/h)")
    ax2.set_xscale("log")
    ax2.set_xticks(allm, [f"{m:g}x" for m in allm])
    ax2.minorticks_off()
    ax2.set_xlabel("Assumed failure rate / true failure rate   (<- optimistic | pessimistic ->)")
    fig.text(0.01, -0.02, f"ILP maximizes product availability; cheapest deployment whose 1M-run validation and "
             f"{d['joint_runs'] / 1e6:g}M-run joint estimate at the assumed rates meet the SLA. Truth: joint MC at 1x "
             "on separate seeds.", fontsize=6.5, color=MUTED)
    save(fig, path.parent / path.stem)


def _sensitivity_old(path) -> None:
    d = json.loads(path.read_text())
    pts = sorted(d["points"], key=lambda p: p["assumed_multiplier"])
    ms = [p["assumed_multiplier"] for p in pts]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 5), sharex=True)
    y = [p["true_nines"] for p in pts]
    err = [[p["true_nines"] - p["true_nines_ci95"][0] for p in pts], [p["true_nines_ci95"][1] - p["true_nines"] for p in pts]]
    ax.errorbar(ms, y, yerr=err, color=BLUE, marker="o", markersize=5, linewidth=2, capsize=3,
                label="True availability (1x rates)")
    ax.plot(ms, [p["believed_nines"] for p in pts], color=MUTED, linestyle=":", marker="o", markersize=3,
            linewidth=1, label="Believed by the optimizer")
    ax.axhline(d["sla_nines"], color=RED, linestyle="--", linewidth=1)
    ax.text(ms[0], d["sla_nines"], f" SLA {d['sla_nines']:g} nines", color=INK2, va="bottom", fontsize=8)
    bad = [m for m, p in zip(ms, pts) if not p["true_meets_sla"]]
    if bad:
        ax.axvspan(min(bad) / 1.1, max(bad) * 1.1, color=RED, alpha=0.08, linewidth=0)
    for a in (ax, ax2):
        a.axvline(1.0, color=INK, linestyle=":", linewidth=0.8)
    ax.set_ylabel("Availability (nines)")
    ax.set_title("Sensitivity to reliability input error (truth = 1x, rho1 prices)", fontsize=9, loc="left", color=INK)
    ax2.plot(ms, [p["cost_per_hour"] for p in pts], color=ORANGE, marker="o", markersize=5, linewidth=2)
    # optional overlay: 1x re-run with the new scoring (re-selection batches + independent validation)
    for fname, marker, label in (("sensitivity-x1-new-believed.json", "D", "1x, new scoring, chosen by believed"),
                                 ("sensitivity-x1-new-validated.json", "*", "1x, new scoring, chosen by validated")):
        q = path.parent / fname
        if not q.exists():
            continue
        for p in json.loads(q.read_text())["points"]:
            off = 1.06 if marker == "*" else 0.94     # nudge so the two overlays and the original do not overlap
            ax.errorbar([p["assumed_multiplier"] * off], [p["true_nines"]],
                        yerr=[[p["true_nines"] - p["true_nines_ci95"][0]], [p["true_nines_ci95"][1] - p["true_nines"]]],
                        color=GREEN, marker=marker, markersize=8 if marker == "*" else 5, linestyle="none",
                        capsize=2, label=label)
            ax2.plot([p["assumed_multiplier"] * off], [p["cost_per_hour"]], color=GREEN, marker=marker,
                     markersize=8 if marker == "*" else 5, linestyle="none")
    ax.legend(fontsize=7, loc="lower right")
    ax2.set_ylabel("Cluster cost ($/h)")
    ax2.set_xscale("log")
    ax2.set_xticks(ms, [f"{m:g}x" for m in ms])
    ax2.minorticks_off()
    ax2.set_xlabel("Assumed failure rate / true failure rate   (<- optimistic | pessimistic ->)")
    save(fig, path.parent / path.name.removesuffix(".json"))


# ------------------------------------------------------------------------------------------------ Fig 10

def scalability() -> None:
    path = K.ROOT / "outputs/figs/scalability/past_runs.json"
    recs = json.loads(path.read_text())["records"]
    groups = {}
    for r in recs:
        if r["cluster_nodes"]:
            groups.setdefault(f"{r['pipeline']}, {r['num_rsms']} RSMs", []).append(r)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for color, (name, rs) in zip((BLUE, ORANGE, AQUA, VIOLET), sorted(groups.items())):
        ax.scatter([r["cluster_nodes"] for r in rs], [r["wall_s"] / 3600 for r in rs], s=22, color=color,
                   edgecolor="white", linewidth=0.8, label=name)
        ax2.scatter([r["cluster_nodes"] for r in rs], [r["optimizer_usd_per_month_daily"] for r in rs], s=22,
                    color=color, edgecolor="white", linewidth=0.8, label=f"optimizer: {name}")
        sv = [r for r in rs if r["savings_usd_per_month"] and r["savings_usd_per_month"] > 0]
        ax2.scatter([r["cluster_nodes"] for r in sv], [r["savings_usd_per_month"] for r in sv], s=22, marker="^",
                    facecolor="none", edgecolor=color, linewidth=1, label=f"savings: {name}")
    for a in (ax, ax2):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("Cluster size (machines used)")
    ax.set_ylabel("Optimizer wall time per solve (h)")
    ax2.set_ylabel("$ per month (daily reconfiguration)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    ax2.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.suptitle("Optimizer cost vs savings, past runs (wall time on one 8-vCPU VM)", fontsize=9.5, x=0.01,
                 ha="left", color=INK)
    fig.tight_layout()
    save(fig, path.with_name("scalability_past"))


# ------------------------------------------------------------------------------------------------ Fig 8

def reconfig(directory: str) -> None:
    rows = sorted(json.loads((Path(directory) / "summary.json").read_text()), key=lambda r: r["cadence_h"])
    x = [r["cadence_h"] for r in rows]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.8), sharex=True)
    ax.plot(x, [r["sla_violation_min_per_month"] for r in rows], color=BLUE, marker="o", markersize=6, linewidth=2,
            label="SLA violation")
    ax.plot(x, [r["downtime_min_per_month"] for r in rows], color=MUTED, marker="o", markersize=3, linewidth=1,
            linestyle=":", label="Expected downtime")
    ax.set_ylabel("Minutes / month / RSM")
    ax.legend(fontsize=8)
    ax.set_title("How often must we reconfigure?", fontsize=9, loc="left", color=INK)
    ax2.plot(x, [max(r["gb_moved_per_day"], 1e-3) for r in rows], color=ORANGE, marker="o", markersize=6, linewidth=2)
    ax2.set_yscale("log")
    ax2.set_ylabel("Reconfig overhead\n(GB moved / day)")
    ax2.set_xscale("log")
    ax2.set_xticks(x, [r["label"] for r in rows])
    ax2.minorticks_off()
    ax2.set_xlabel("Reconfiguration interval")
    save(fig, Path(directory) / "reconfig_cadence")


# ------------------------------------------------------------------------------------------------ election timeout

def _per(rate_per_h: float) -> str:
    return f"{rate_per_h * 24:g}/day" if rate_per_h < 1 else f"{rate_per_h:g}/h"


def election(path: str = str(K.ROOT / "outputs/figs/whatif/election_timeout-1x-measured-v3.json")) -> None:
    """1x faults: two combined-availability curves, not just election counters."""
    d = json.loads(Path(path).read_text())
    if d.get("schema_version") not in (2, 3):
        raise ValueError("rerun scripts/figs/election_timeout.py to produce the combined-availability schema")
    if d.get("no_pre_vote_model"):
        return _election_no_prevote(d, path)
    dep = d["deployments"]["1x"]
    rs = dep["results"]
    T = [r["timeout_s"] for r in rs]
    jitter = d.get("jitter_model")
    gaps = d.get("measured_gaps_model")
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.4, 7.4 if jitter else 7.0 if gaps else 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [1.3, 1]})
    fig.subplots_adjust(top=0.78 if jitter else 0.80 if gaps else 0.82, bottom=0.20 if gaps else 0.19,
                        hspace=0.30 if (jitter or gaps) else 0.23, right=0.95)

    def number(value):
        return math.nan if value is None else value

    def availability_curve(values, color, marker, linestyle, label, linewidth=1.6, band=True):
        ax.plot(T, [number(v["nines"]) for v in values], color=color, marker=marker, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, linewidth=linewidth, linestyle=linestyle, label=label)
        if band:
            ax.fill_between(T, [number(v["nines_ci95"][0]) for v in values],
                            [number(v["nines_ci95"][1]) for v in values], color=color, alpha=0.1, linewidth=0)

    baseline = [r["failure_only"] for r in rs]
    availability_curve(baseline, MUTED, ".", ":", "Failure-only baseline (MC)")
    ax2.plot(T, [r["failure_elections_per_rsm_day"] for r in rs], color=MUTED, linestyle=":", linewidth=1.6,
             label="Failure-driven elections (MC)")
    label_i = min(next((i for i, t in enumerate(T) if t > 2 * d["vote_round_s"]), len(T) - 1), len(T) // 2)
    if baseline[label_i]["nines"] is not None:
        ax.annotate("Failure only", (T[label_i], baseline[label_i]["nines"]), xytext=(6, 7),
                    textcoords="offset points", fontsize=7, color=INK2)
    fits = [] if not jitter else [f for f in ("body", "tail") if f in jitter["sigmas"]]
    for name, color, marker, linestyle in (("low", BLUE, "o", "-"), ("high", ORANGE, "s", "--")):
        scenario = d["scenarios"][name]
        values = [r["network"][name] for r in rs]
        label = f"1x + {name} stalls ({_per(scenario['rate_per_h'])} per leader)"
        if gaps:
            availability_curve(values, color, None, ":", f"{label}, v3 (no measured events)", linewidth=1.0,
                               band=False)
            availability_curve([r["network"][f"{name}+measured"] for r in rs], color, marker, "-",
                               f"{name.capitalize()} stalls + measured host stalls & link gaps")
        elif jitter:
            availability_curve(values, color, None, ":", f"{label}, no jitter", linewidth=1.0, band=False)
            for fit, style in zip(fits, ("-", "--")):
                availability_curve([r["network"][f"{name}+jitter-{fit}"] for r in rs], color, marker, style,
                                   f"{name.capitalize()} stalls + jitter \u03c3={jitter['sigmas'][fit]:.2f}")
        else:
            availability_curve(values, color, marker, linestyle, label)
        # Zero elections cannot be shown on a log axis: omit them, never invent a floor.
        positive = [(t, v["spurious_per_day"]) for t, v in zip(T, values) if v["spurious_per_day"] > 0]
        if positive:
            tx, rates = zip(*positive)
            ax2.plot(tx, rates, color=color, marker=marker, markersize=6, markeredgecolor="white",
                     markeredgewidth=1.2, linestyle=linestyle, linewidth=1.6,
                     label=f"Spurious elections, {name} stalls")
            i = min(label_i, len(positive) - 1)
            ax2.annotate(f"{name.capitalize()} stalls", positive[i], xytext=(6, 6), textcoords="offset points",
                         fontsize=7, color=INK2)
        if values[label_i]["nines"] is not None and not jitter and not gaps:
            ax.annotate(f"{name.capitalize()} stalls", (T[label_i], values[label_i]["nines"]), xytext=(6, 6),
                        textcoords="offset points", fontsize=7, color=INK2)
    if gaps:
        rates = [(t, r["network"]["low+measured"]["measured_stall_elections_per_day"]
                  + r["network"]["low+measured"]["measured_link_elections_per_day"]
                  + r["network"]["low+measured"]["measured_disruption_elections_per_day"]) for t, r in zip(T, rs)]
        rates = [(t, v) for t, v in rates if v > 1e-9]   # log axis: omit (near-)zero rates, never invent a floor
        if rates:
            tx, ry = zip(*rates)
            ax2.plot(tx, ry, color=AQUA, marker="D", markersize=5, markeredgecolor="white", markeredgewidth=1.2,
                     linestyle="-", linewidth=1.6, label="Elections from measured host stalls & link gaps")
    for fit, style in zip(fits, ("-", "--")):
        rates = [(t, r["network"][f"low+jitter-{fit}"]["jitter_spurious_per_day"]) for t, r in zip(T, rs)]
        rates = [(t, v) for t, v in rates if v > 1e-9]   # log axis: omit (near-)zero rates, never invent a floor
        if rates:
            tx, ry = zip(*rates)
            ax2.plot(tx, ry, color=AQUA, marker="D", markersize=5, markeredgecolor="white", markeredgewidth=1.2,
                     linestyle=style, linewidth=1.6,
                     label=f"Jitter elections, \u03c3={jitter['sigmas'][fit]:.2f}")
    vote_s = d["vote_round_s"]
    measured = isinstance(d.get("election_model"), dict)
    for a in (ax, ax2):
        if T[0] < vote_s:
            a.axvspan(T[0], min(vote_s, T[-1]), color=GRID, alpha=0.6, linewidth=0, zorder=0)
        if T[0] <= 10 <= T[-1]:
            a.axvline(10, color=INK2, linestyle=":", linewidth=0.8)
        a.set_xscale("log")
        a.tick_params(axis="x", which="minor", bottom=False)
    if T[0] < vote_s:
        ax.text(math.sqrt(T[0] * min(vote_s, T[-1])), 0.98, "Idealized:\nT <= 2RTT" if measured else "Idealized:\nT <= vote RTT",
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=INK2)
    if T[0] <= 10 <= T[-1]:
        ax.text(10, 0.98, " TiKV default: 10 s", transform=ax.get_xaxis_transform(),
                fontsize=7, color=INK2, va="top")
    ax.set_ylabel("Protocol availability (nines)")
    ax.margins(y=0.13)
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2 if (jitter or gaps) else 3, columnspacing=1)
    model_note = ("measured TiKV elections scaled to T" + (" + lognormal heartbeat jitter" if jitter else "")
                  + (" + measured heartbeat silences" if gaps else "") if measured else "Uniform(T,2T) + fixed vote round")
    ax.set_title(f"Raft election timeout: 1x faults, two additional stall rates\n({model_note})\n"
                 f"{dep['num_rsms']} RSMs, {float(dep['budget']):.0%} budget, {d['horizon_h']:g} h, "
                 f"{d['runs']:,} runs/placement", fontsize=9, loc="left", color=INK, pad=58 if (jitter or gaps) else 31)
    ax2.set_yscale("log")
    ticks = sorted({T[0], T[-1], *(t for t in (0.02, 0.1, 0.5, 2, 10) if T[0] < t < T[-1])})
    ax2.set_xticks(ticks, [f"{t * 1000:g} ms" if t < 1 else f"{t:g} s" for t in ticks])
    ax2.set_xlim(T[0] / 1.1, T[-1] * 1.1)
    ax2.set_ylabel("Leader elections\nper RSM per day")
    ax2.set_xlabel("Election timeout T (log scale)")
    ax2.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=3, columnspacing=1)
    first_scenario = d["scenarios"]["low"]
    cutoff = first_scenario.get("max_s")
    tail_note = "unbounded tail" if cutoff is None else f"conditioned below {cutoff:g} s"
    if measured:
        rtt = ", ".join(f"RF{k} {v * 1000:g} ms" for k, v in d["election_model"]["two_rtt_s"].items())
        vote_note = f"measured T = 1 s laws scaled as (x - 2RTT)·T + 2RTT; 2RTT {rtt}"
    else:
        vote_note = f"vote round {vote_s * 1000:g} ms"
    fig.text(0.125, 0.08,
             f"Assumed residual stalls: Pareto, min {first_scenario['x_m'] * 1000:g} ms, "
             f"alpha {first_scenario['alpha']:g}, {tail_note}" + (f".\nElections: {vote_note}.\n" if measured else f"; {vote_note}.\n") +
             "All downtime counts; shading/bands: idealized RTT regime / conditional 95% MC CI.\n"
             "Independent packet-loss contribution is included in availability, not plotted.\n"
             + (f"Jitter: per-heartbeat lognormal, median {jitter['median_s'] * 1e6:.0f} \u00b5s (Pingmesh RTT P50), "
                "independent per link, in-order delivery; election needs a silent quorum; 2RTT each.\n" if jitter else "")
             + (f"Measured (24 h Virginia-Ohio): {gaps['leader_stalls']['rate_per_host_day']:.0f} leader-host stalls/day "
                f"(<= {gaps['leader_stalls']['max_s'] * 1e3:.0f} ms), {gaps['link_silences']['rate_per_link_day']:.0f} "
                "independent link gaps/day, Region disruptions only if a quorum shares a Region.\n" if gaps else "") +
             "Stall rates and tail shape are assumptions; " + ("T-scaling extrapolates one 1 s measurement."
                                                              if measured else "not calibrated measurements."),
             fontsize=6.5, color=INK2, va="top", linespacing=1.5)
    save(fig, Path(path).with_suffix(""))

# ------------------------------------------------------------------------------------------------ Pareto

PARETO_BASELINES = {"blind": ("Price-blind baseline", "o"), "cheap": ("Cheapest-first baseline", "s")}
PARETO_PRICES = {"rho0": "independent prices", "rho1": "reliability-ranked prices"}


PARETO_METRIC = "validated"   # or "all-up" / "joint-mean": the joint estimator (pilot --joint-runs)
PARETO_METRIC_LABEL = {"validated": "Availability (nines)", "all-up": "All RSMs up (nines, joint MC)",
                       "joint-mean": "Mean RSM availability (nines, joint MC)"}


def _joint_nines(j: dict, key: str, se_key: str) -> tuple[float, float, float]:
    a, se = j[key], j[se_key]
    n = lambda x: -math.log10(max(1 - x, 1e-15))  # noqa: E731
    return n(a), n(a - 1.96 * se), min(n(min(a + 1.96 * se, 1 - 1e-15)), n(a) + 0.5)


def _vnines(r: dict) -> tuple[float, float, float]:
    """(nines, lower, upper) of a row's independent validation (believed nines if it was not validated)."""
    v = r.get("validated")
    if PARETO_METRIC != "validated":
        if not v or "joint" not in v:
            raise ValueError(f"metric {PARETO_METRIC}: row has no joint estimate (run pilot with --joint-runs)")
        return (_joint_nines(v["joint"], "all_up", "all_up_se") if PARETO_METRIC == "all-up"
                else _joint_nines(v["joint"], "mean_availability", "se"))
    if not v:
        return r["nines"], r["nines"], r["nines"]
    lo, hi = v.get("nines_ci95", [v["nines"], v["nines"]])
    return v["nines"], lo, min(hi, v["nines"] + 0.5)   # an upper bound at A = 1 is unbounded in nines: clip


def pareto_points(row: dict) -> list[dict]:
    """Per baseline: the baseline, the max-availability ILP at its cost and the min-cost ILP at its availability."""
    out = []
    for name, e in row["anchored"].items():
        base, mx, mc = row["baselines"][name], row["new_ilp"][e["budget_key"]], e["min_cost"]
        out.append({"name": name, "rf": int(name[2]), "policy": name.split("-")[1],
                    "base": (base["cost_per_hour"], *_vnines(base)),
                    "max": (mx["cost_per_hour"], *_vnines(mx)) if mx.get("feasible") else None,
                    "min": (mc["cost_per_hour"], *_vnines(mc)) if mc.get("feasible") else None,
                    "target_met": mc.get("target_met", True)})
    return out


def pareto_envelope(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-dominated (cost, nines) points, cheapest first: each costs more and is more available than the last."""
    env = []
    for c, n in sorted(points, key=lambda p: (p[0], -p[1])):
        if not env or n > env[-1][1]:
            env.append((c, n))
    return env


def pareto(directory: str, metric: str = "validated", names: str = "paper") -> None:
    """``metric``: validated (mean RSM availability, independent validation), all-up or joint-mean (joint MC);
    ``names``: paper (ILP / price-blind / cheapest-first) or powder (Powder / random / min cost placement)."""
    global PARETO_METRIC
    if metric not in PARETO_METRIC_LABEL or names not in ("paper", "powder"):
        raise ValueError("usage: pareto DIR [validated|all-up|joint-mean] [paper|powder]")
    PARETO_METRIC = metric
    powder = names == "powder"
    bnames = ({"blind": ("Random placement", "o"), "cheap": ("Min cost placement", "s")} if powder
              else PARETO_BASELINES)
    who = "Powder" if powder else "ILP"
    d = Path(directory)
    rows = {(r["rate_scale"], r["price"]): r for r in map(lambda f: json.loads(f.read_text()), sorted(d.glob("rows/*.json")))}
    scales, prices = sorted({k for k, _ in rows}), ["rho0", "rho1"]
    network = any(r.get("write_gb_per_s") for r in rows.values())
    fig, axes = plt.subplots(len(scales), 2, figsize=(9.2, 3.6 * len(scales)), squeeze=False)
    table = ["| faults | prices | baseline | $/h | nines | max-avail $/h | nines | min-cost $/h | nines | saving |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(scales):
        for j, pm in enumerate(prices):
            ax = axes[i][j]
            r = rows.get((k, pm))
            ax.set_title(f"{k:g}x faults, {PARETO_PRICES[pm]}", fontsize=9, color=INK, loc="left")
            if r is None:
                ax.text(0.5, 0.5, "not finished", transform=ax.transAxes, ha="center", color=MUTED)
                continue
            pts = pareto_points(r)
            ilp = [p[key] for p in pts for key in ("max", "min") if p[key]]
            env = pareto_envelope([(c, n) for c, n, _, _ in ilp])
            xs, ys = [], []
            for (c, n), nxt in zip(env, env[1:] + [None]):
                xs += [c] if nxt is None else [c, nxt[0]]
                ys += [n] if nxt is None else [n, n]
            ax.plot(xs, ys, color=INK2, linewidth=1.4, zorder=2, label="ILP Pareto frontier")
            for p in pts:
                bc, bn = p["base"][:2]
                for key, color in (("max", BLUE), ("min", ORANGE)):
                    if p[key]:
                        ax.annotate("", xy=p[key][:2], xytext=(bc, bn), zorder=1,
                                    arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 0.7, "shrinkA": 5,
                                                "shrinkB": 5, "mutation_scale": 7})
                label, marker = bnames[p["policy"]]
                ax.errorbar([bc], [bn], yerr=[[bn - p["base"][2]], [p["base"][3] - bn]], fmt=marker, ms=7,
                            mfc="white", mec=INK2, mew=1.3, ecolor=MUTED, elinewidth=0.8, zorder=4)
                ax.annotate(f"RF{p['rf']}", (bc, bn), xytext=(6, -3), textcoords="offset points", fontsize=7,
                            color=INK2)
                for key, color in (("max", BLUE), ("min", ORANGE)):
                    if p[key]:
                        c, n, lo, hi = p[key]
                        ax.errorbar([c], [n], yerr=[[n - lo], [hi - n]], fmt="o", ms=5.5, color=color, mec="white",
                                    mew=1.2, ecolor=color, elinewidth=0.8, zorder=5)
                m, x = p["max"], p["min"]
                table.append(f"| {k:g}x | {pm} | {p['name']} | {bc:.2f} | {bn:.2f} | "
                             + (f"{m[0]:.2f} | {m[1]:.2f} | " if m else "- | - | ")
                             + (f"{x[0]:.2f} | {x[1]:.2f}{'' if p['target_met'] else '*'} | {1 - x[0] / bc:.0%} |"
                                if x else "- | - | - |"))
            ax.set_xlabel("Cluster cost, $/h" + (" (machines + replication)" if network else " (machines)"))
            ax.set_ylabel(PARETO_METRIC_LABEL[metric])
    handles = [plt.Line2D([], [], color=INK2, lw=1.4, label=f"{who} Pareto frontier"),
               plt.Line2D([], [], ls="", marker="o", ms=6, color=BLUE, mec="white", label=f"{who}: max availability at baseline cost"),
               plt.Line2D([], [], ls="", marker="o", ms=6, color=ORANGE, mec="white", label=f"{who}: min cost at baseline availability"),
               *[plt.Line2D([], [], ls="", marker=mk, ms=7, mfc="white", mec=INK2, label=lb)
                 for lb, mk in bnames.values()]]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    rate = next((r["write_gb_per_s"] for r in rows.values() if r.get("write_gb_per_s")), 0)
    gates = next((r["gates"] for r in rows.values() if r.get("gates")), [])
    gate_note = ("Availability = mean RSM availability x " + " x ".join(
        f"{g['name']} (outages beyond {g['threshold_s']:g} s)" for g in gates) + "; gates placed by the ILP. "
        if gates else "")
    note = gate_note + (f"Cost includes Raft replication at {rate * 1e9 / 2**20 * 8:g} Mibit/s per RSM to each follower "
            "(AWS transfer prices; same AZ free). " if network else "No network cost. ")
    runs = ", ".join((f"{r['validate_runs'] / 1e6:g}M" if r['validate_runs'] >= 1e6 else f"{r['validate_runs'] / 1000:g}k") + f" at {k:g}x" for (k, pm), r in sorted(rows.items()) if pm == prices[0]
                     or (k, prices[0]) not in rows)
    n_rsms = len(next(iter(rows.values()))["baselines"]["rf3-blind"]["placements"])
    jr = next((b["validated"]["joint"]["runs"] for r in rows.values() for b in r["baselines"].values()
               if b.get("validated", {}).get("joint")), 0)
    how = ("Availability: independent validation" if metric == "validated" else
           f"Availability: joint MC of the whole deployment on shared fault timelines ({jr / 1e6:g}M runs), "
           + ("fraction of time every RSM is up; " if metric == "all-up" else "mean over RSMs; ")
           + "ILP solved on per-RSM scores")
    how += f" ({runs} runs per placement)" if metric == "validated" else ""
    fig.text(0.01, -0.01, note + f"{how}, 95% CI whiskers; "
             f"{n_rsms} RSMs, 720 h.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    name = f"pareto-{d.name}" + ("" if metric == "validated" else f"-{metric}") + ("-powder" if powder else "")
    save(fig, d.parent / name)
    (d.parent / f"{name}.md").write_text("\n".join(table) + "\n\n* target not met at or below the baseline's cost "
                                         "(max-availability deployment at that cost shown)\n")


def _election_no_prevote(d: dict, path: str) -> None:
    """v6: Raft without pre-vote; headline scenario only (loaded hosts + one leader interruption per RSM-day)."""
    dep = d["deployments"]["1x"]
    rs = dep["results"]
    T = [r["timeout_s"] for r in rs]
    gaps, cut = d["measured_gaps_model"], d["no_pre_vote_model"]["interruption"]
    head = [r["network"]["loaded+interruption"] for r in rs]
    jm = d.get("joint_model")
    ci = max(max(v["nines"] - v["nines_ci95"][0], (v["nines_ci95"][1] or v["nines"]) - v["nines"]) for v in head)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.4, 6.8), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    fig.subplots_adjust(top=0.86, bottom=0.20, hspace=0.22, right=0.95)

    lo = [v["nines_ci95"][0] for v in head]
    hi = [math.nan if v["nines_ci95"][1] is None else v["nines_ci95"][1] for v in head]
    ax.fill_between(T, lo, hi, color=BLUE, alpha=0.25, linewidth=0)
    ax.plot(T, [v["nines"] for v in head], color=BLUE, marker="o", markersize=6, markeredgecolor="white",
            markeredgewidth=1.2, linewidth=1.8, label="Availability")
    best = max(range(len(T)), key=lambda i: head[i]["nines"])
    ax.annotate(f"{head[best]['nines']:.2f} nines", (T[best], head[best]["nines"]), xytext=(6, 6),
                textcoords="offset points", ha="left", fontsize=7, color=INK2)

    total = [r["network"]["loaded+interruption"]["total_elections_per_rsm_day"] for r in rs]
    ax2.plot(T, total, color=BLUE, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.2,
             linewidth=1.8, label="Leader elections")
    required = sum(r["failure_elections_per_rsm_day"] for r in rs) / len(rs)
    ax2.axhline(required, color=INK2, linestyle="--", linewidth=1.0,
                label=f"Required: real leader failures ({required:.3f}/day)")

    # Shade timeouts no longer than the longest heartbeat gap seen under load (outside the chosen interruption):
    # a timeout there is not disruption-free, because ordinary network silences alone can trigger elections.
    summary = json.loads((K.ROOT / "outputs/pingpair" / gaps["source_run"] / "analysis/summary.json").read_text())
    gap_s = max(h["streams"]["tcp_in_gap"]["max_ms"] for h in summary["hosts"].values()) / 1e3
    # Longest network stall recorded in any ping-pair run (the 24 h run's Virginia -> Ohio disruption).
    idle = json.loads((K.ROOT / "outputs/pingpair/pingpair-va-oh-20261201-013343/analysis/summary.json").read_text())
    stall_s = max(h["streams"]["tcp_in_gap"]["max_ms"] for h in idle["hosts"].values()) / 1e3
    for a in (ax, ax2):
        a.axvline(stall_s, color=RED, linestyle="--", linewidth=1.0, zorder=1)
    ax.text(stall_s, 0.03, f"Longest recorded\nnetwork stall\n({stall_s:.2f} s) ", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=7, color=INK2)
    for a in (ax, ax2):
        if T[0] < gap_s:
            a.axvspan(T[0] / 1.1, min(gap_s, T[-1]), color=GRID, alpha=0.6, linewidth=0, zorder=0)
        if T[0] <= 10 <= T[-1]:
            a.axvline(10, color=INK2, linestyle=":", linewidth=0.8)
        a.set_xscale("log")
        a.tick_params(axis="x", which="minor", bottom=False)
    if T[0] < gap_s:
        ax.text(math.sqrt(T[0] / 1.1 * min(gap_s, T[-1])), 0.97,
                f"Timeout <=\nlongest loaded\nheartbeat gap\n({gap_s * 1e3:.0f} ms)",
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=INK2)
    if T[0] <= 10 <= T[-1]:
        ax.text(10, 0.97, " TiKV default: 10 s", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, va="top")
    ax.set_ylabel("Availability (nines)")
    ax.margins(y=0.15)
    ax.set_title("Raft election timeout without pre-vote: 1x faults, loaded hosts,\n"
                 f"{cut['duration_s']:g} s leader interruption once per day "
                 + (f"(joint MC, {dep['num_rsms']} RSMs, {jm['runs_per_timeout']:,} runs/timeout)"
                    if jm else f"({dep['num_rsms']} RSMs, {d['runs']:,} runs/placement)"),
                 fontsize=9, loc="left", color=INK)
    ax2.set_yscale("log")
    ticks = sorted({T[0], T[-1], *(t for t in (0.02, 0.1, 0.5, 2, 10) if T[0] < t < T[-1])})
    ax2.set_xticks(ticks, [f"{t * 1000:g} ms" if t < 1 else f"{t:g} s" for t in ticks])
    ax2.set_xlim(T[0] / 1.1, T[-1] * 1.1)
    ax2.set_ylabel("Leader elections\nper RSM per day")
    ax2.set_xlabel("Election timeout T (log scale)")
    ax2.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.8), frameon=False)
    st, ls = gaps["leader_stalls"], gaps["link_silences"]
    fig.text(0.125, 0.085,
             "Without pre-vote, any member silent past its timeout forces an election. Stalls cost availability only "
             "through elections.\n"
             f"Silences from a 1 h loaded Virginia-Ohio run: {st['rate_per_host_day']:,.0f} host stalls/day "
             f"(<= {st['max_s'] * 1e3:.0f} ms), {ls['rate_per_link_day']:,.0f} link silences/day "
             f"(<= {ls['max_s'] * 1e3:.0f} ms).\nThe 1.5 s interruption is chosen, not measured. "
             "Election durations: measured at T = 1 s, scaled to T.\n"
             f"Shaded: timeouts up to the longest heartbeat gap in the loaded run ({gap_s * 1e3:.1f} ms), where ordinary "
             "network silences alone trigger elections.\n"
             f"Red dashed: longest heartbeat gap recorded in any run ({stall_s:.3f} s, the 24 h run's Virginia-to-Ohio "
             "disruption).\n" + (f"Availability: joint Monte Carlo (all RSMs per run on shared machine, Region and "
             "AZ fault timelines); elections: per-placement MC.\n" if jm else "")
             + f"The 95% Monte Carlo interval (at most +/-{ci:.2f} nines) is narrower than the line; "
             "it excludes uncertainty in the measured event rates\nand the chosen interruption.",
             fontsize=6.5, color=INK2, va="top", linespacing=1.5)
    save(fig, Path(path).with_suffix(""))

def main() -> int:
    cmd, *rest = sys.argv[1:] or ["help"]
    fns = {"whatif": whatif, "ladder": ladder, "sensitivity": sensitivity, "sensitivity-joint": sensitivity_joint, "scalability": scalability,
           "reconfig": reconfig, "election": election, "pareto": pareto}
    if cmd not in fns:
        print(__doc__)
        return 2
    fns[cmd](*rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
