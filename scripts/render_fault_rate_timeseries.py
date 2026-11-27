"""Fault rate over time for 100 catalogue machine types, as far as each source's data reaches.

    ~/.cache/powder/venv/bin/python scripts/render_fault_rate_timeseries.py [--n 100] [--out outputs/figs/fault-rates]

Machine types = distinct catalogue recipes (instance type x disk model; spot twins add a spot pool); half
on-demand, half spot, sampled deterministically. Rates are the catalogue's own hazards (MachineRate.mean_rate):
- transient (hw_reboot + sw + spot_interrupt), daily averages over the longest calendar trace (spot, 396 days);
  the Ford hw/sw curves span 91 days and repeat (periodic), spot traces repeat after their own length.
- permanent (disk), 30-day averages over drive age as long as the age curve has data; constant-rate
  disk sources are flat by construction. Lines stop where the source's data ends (beyond, the model holds the
  last rate).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.faults import catalogue as C  # noqa: E402

CAT = ROOT / "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
TRANSIENT = ("hw_reboot", "sw", "spot_interrupt")
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
LINE, MEDIAN = "#9aa4ae", "#0b6bcb"
FLOOR = 1e-3  # display floor for 7-day averages that are zero


def pick(machines, n, seed=0):
    rng = random.Random(seed)
    out = []
    for tier in ("ondemand", "spot"):
        by = {}
        for m in machines:
            if m["tier"] == tier:
                by.setdefault(m["recipe_key"], m)
        keys = sorted(by)
        out += [by[k] for k in rng.sample(keys, min(n // 2, len(keys)))]
    return out


def transient_series(m, days):
    rates = C.machine_rates(m)
    return np.array([sum(rates[c].mean_rate(24.0, d * 24.0) for c in TRANSIENT if c in rates) for d in range(days)])


def disk_series(m, step_h=720.0):
    r = C.machine_rates(m)["disk"]
    if r.kind == "constant":
        return None
    h = r.hazard
    end = h.span - h.offset             # catalogue time at which the age curve's data ends
    t = np.arange(0.0, max(end, step_h), step_h)
    return t / 8766.0, np.array([r.mean_rate(step_h, x) for x in t]), (h.offset / 8766.0)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_yscale("log")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="outputs/figs/fault-rates")
    ap.add_argument("--deployment", help="plot the machines of a saved deployment instead (rows/x*-rho*.json)")
    ap.add_argument("--budget-key", default="0.5")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat = C.load(CAT)
    if a.deployment:
        used = {i for p in json.loads((ROOT / a.deployment).read_text())["new_ilp"][a.budget_key]["placements"] for i in p}
        ms = [m for m in cat["machines"] if m["id"] in used]
        name = f"fault_rates_{Path(a.deployment).stem}-b{a.budget_key}"
        unit = "machines"
    else:
        ms = pick(cat["machines"], a.n)
        name, unit = "fault_rates_100_types", "types"
    span_h = max(m["causes"][c]["hazard"]["edges_h"][-1] for m in ms for c in TRANSIENT
                 if c in m["causes"] and m["causes"][c].get("kind") == "curve")
    days = int(span_h // 24)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9.5))
    data = {"machines": [], "days": days}
    for ax, tier, title in ((axes[0], "ondemand", "On-demand: transient faults (hardware reboot + software)"),
                            (axes[1], "spot", "Spot: transient faults (hardware reboot + software + spot reclaim)")):
        ys = []
        for m in (m for m in ms if m["tier"] == tier):
            daily = transient_series(m, days) * 24 * 365      # events per machine-year
            y = np.convolve(np.pad(daily, 3, mode="wrap"), np.ones(7) / 7, mode="valid")  # 7-day average (many days have zero events)
            ys.append(y)
            ax.plot(np.arange(days), np.maximum(y, FLOOR), color=LINE, lw=0.6, alpha=0.45)
            data["machines"].append({"id": m["id"], "recipe": m["recipe_key"], "tier": tier,
                                     "transient_per_year_daily": daily.round(6).tolist()})
        med = np.median(ys, axis=0)
        ax.plot(np.arange(days), med, color=MEDIAN, lw=2, label=f"median of {len(ys)} {unit}")
        style(ax)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_ylabel("events / machine-year (7-day avg)", fontsize=8, color=MUTED)
        ax.set_xlim(0, days)
        ax.set_ylim(FLOOR if tier == "ondemand" else 0.1, None)
        for k in range(1, days // 91 + 1):
            ax.axvline(91 * k, color=GRID, lw=0.8, ls=":")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    axes[0].text(91, axes[0].get_ylim()[1], " Ford hw/sw curve repeats every 91 days (dotted)", fontsize=7,
                 color=MUTED, va="top")
    axes[1].set_xlabel("day", fontsize=8, color=MUTED)

    ax = axes[2]
    n_curve = n_const = 0
    for m in ms:
        s = disk_series(m)
        if s is None:
            n_const += 1
            continue
        n_curve += 1
        t, y, age0 = s
        ax.plot(t, y * 8766 * 100, color=LINE, lw=0.8, alpha=0.6)
        data["machines"].append({"id": m["id"], "recipe": m["recipe_key"], "tier": m["tier"],
                                 "disk_age_at_t0_y": age0, "disk_afr_pct_30d": (y * 8766 * 100).round(4).tolist()})
    style(ax)
    ax.set_title(f"Permanent faults (disk), age-curve sources only: {n_curve} of {len(ms)} {unit} "
                 f"({n_const} use a constant-rate disk source)", loc="left", fontsize=10, color=INK)
    ax.set_ylabel("annualized failure rate (%)", fontsize=8, color=MUTED)
    ax.set_xlabel("years from t = 0 (each line ends where its age curve's data ends)", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=150)
    (out / f"{name}.json").write_text(json.dumps(data) + "\n")
    print(out / f"{name}.png", f"{days} days, disk curves {n_curve}, constant {n_const}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
