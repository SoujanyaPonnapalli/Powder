"""Summary of the fleet-ILP ablation (docs/plans/ilp-ablation.md): paired validated-nines deltas vs FULL.

    python scripts/summarize_ilp_ablation.py [--root outputs/ilp-ablation]

Reads ``<root>/<arm>/s<seed>/rows/x<k>-<price>.json`` (per-budget results before carry-forward). FULL rows also
give the derived arms NO-TB (pre-tie-break), NO-LAT-TB (main ILP, before lattice and tie-break) and OLD (random-menu
ILP). Writes ``<root>/points.csv`` (one row per arm, scale, price, seed, budget) and ``<root>/summary.md``.

Decision rule (fixed before the runs): an arm's removed stage is instrumental if, versus FULL, validated nines drop
by >= 0.03 at some (scale, price, budget) in >= 2 of 3 seeds, or the per-(scale, price) mean over budgets and
seeds drops by >= 0.01, or cost rises by >= 3% at points where nines agree within 0.01.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DROP, MEAN_DROP, COST_UP, EQUAL = 0.03, 0.01, 0.03, 0.01


def point(r: dict | None) -> dict | None:
    if not r or not r.get("feasible") or "validated" not in r:
        return None
    return {"believed": r["nines"], "validated": r["validated"]["nines"], "se_nines": _se_nines(r["validated"]),
            "cost": r["cost_per_hour"], "machines": r.get("machines_used"), "rf": r.get("rf_counts")}


def _se_nines(v: dict) -> float:
    u = 1 - v["mean_availability"]
    return v.get("se", 0.0) / (u * math.log(10)) if u > 0 else 0.0


def load(root: Path, scales=None) -> tuple[list[dict], list[dict]]:
    pts, runs = [], []
    for f in sorted(root.glob("*/s*/rows/*.json")):
        arm, seed = f.parts[-4], int(f.parts[-3][1:])
        r = json.loads(f.read_text())
        k, price = r["rate_scale"], r["price"]
        if scales and float(k) not in scales:
            continue
        raw = r.get("new_ilp_raw", r["new_ilp"])
        runs.append({"arm": arm, "seed": seed, "scale": k, "price": price, "total_cpu_s": r.get("total_cpu_s"),
                     "setup_cpu_s": r.get("setup_cpu_s"), "old_ilp_cpu_s": r.get("old_ilp_cpu_s"),
                     "budget_cpu_s": sum(v.get("times", {}).get("budget_cpu_s", 0) for v in raw.values()),
                     "gurobi_s": sum(v.get("times", {}).get(x, 0) for v in raw.values()
                                     for x in ("main_ilp_s", "ascent_ilp_s", "tiebreak_ilp_s")),
                     "exact_placements": r.get("exact_touched_new"), "table_entries": r.get("table_touched"),
                     "candidates": st.mean([v.get("candidates") or 0 for v in raw.values()])})
        variants = {arm: lambda v: v}
        if arm == "FULL":
            variants["NO-TB"] = lambda v: v.get("max_availability", v)
            variants["NO-LAT-TB"] = lambda v: v.get("main_ilp") if v.get("main_ilp", {}).get("validated") else v
        for f_key, v in raw.items():
            for name, get in variants.items():
                p = point(get(v))
                if p:
                    pts.append({"arm": name, "seed": seed, "scale": k, "price": price, "budget": float(f_key), **p})
            if arm == "FULL":
                p = point(r["old_ilp"].get(f_key))
                if p:
                    pts.append({"arm": "OLD", "seed": seed, "scale": k, "price": price, "budget": float(f_key), **p})
    return pts, runs


def summarize(pts: list[dict], runs: list[dict], reference: str = "FULL") -> str:
    by = {(p["arm"], p["scale"], p["price"], p["seed"], p["budget"]): p for p in pts}
    full = {k[1:]: v for k, v in by.items() if k[0] == reference}
    arms = sorted({p["arm"] for p in pts if p["arm"] != reference})
    lines = ["# Fleet ILP ablation summary", "",
             f"Delta = arm - {reference}, validated nines, paired by (scale, price, seed, budget). Rule: drop >= {DROP} at "
             f"a point in >= 2 seeds, or mean drop >= {MEAN_DROP}, or cost +{COST_UP:.0%} at equal nines.", "",
             "| arm | pairs | mean d | min d | points d<=-0.03 (>=2 seeds) | worst mean d per (scale, price) | "
             "cost ratio @ equal nines | infeasible where FULL feasible | optimism (believed - validated) | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        d, cr, miss = [], [], 0
        drops = defaultdict(int)
        per_cs = defaultdict(list)
        for key, fp in full.items():
            p = by.get((arm, *key))
            if p is None:
                miss += 1
                continue
            delta = p["validated"] - fp["validated"]
            d.append(delta)
            per_cs[key[:2]].append(delta)
            if delta <= -DROP:
                drops[(key[0], key[1], key[3])] += 1
            if abs(delta) < EQUAL:
                cr.append(p["cost"] / fp["cost"])
        if not d:
            continue
        opt = [p["believed"] - p["validated"] for p in pts if p["arm"] == arm]
        n_drop = sum(1 for c in drops.values() if c >= 2)
        worst_cs = min(st.mean(v) for v in per_cs.values())
        cost_ratio = st.mean(cr) if cr else float("nan")
        instrumental = n_drop > 0 or worst_cs <= -MEAN_DROP or (cr and cost_ratio >= 1 + COST_UP) or miss > 0
        lines.append(f"| {arm} | {len(d)} | {st.mean(d):+.3f} | {min(d):+.3f} | {n_drop} | {worst_cs:+.3f} | "
                     f"{cost_ratio:.3f} | {miss} | {st.mean(opt):+.3f} | "
                     f"{'instrumental' if instrumental else 'droppable'} |")
    fo = [p["believed"] - p["validated"] for p in pts if p["arm"] == "FULL"]
    if fo:
        lines += ["", f"FULL optimism (believed - validated): {st.mean(fo):+.3f} nines over {len(fo)} points."]
    lines += ["", "## Compute per (scale, price, seed) run", "",
              "| arm | scale | runs | new-pipeline CPU-s (mean) | Gurobi s | exact-MC placements | table entries | "
              "candidates per budget |", "|---|---|---|---|---|---|---|---|"]
    grp = defaultdict(list)
    for r in runs:
        grp[(r["arm"], r["scale"])].append(r)
    for (arm, k), rs in sorted(grp.items(), key=lambda x: (x[0][1], x[0][0])):
        m = lambda key: st.mean([r[key] or 0 for r in rs])  # noqa: E731
        lines.append(f"| {arm} | {k:g} | {len(rs)} | {m('budget_cpu_s'):.0f} | {m('gurobi_s'):.0f} | "
                     f"{m('exact_placements'):.0f} | {m('table_entries'):.0f} | {m('candidates'):.0f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "outputs/ilp-ablation"))
    ap.add_argument("--scales", type=float, nargs="*", default=None, help="only these fault scales")
    ap.add_argument("--reference", default="FULL", help="arm the deltas are taken against")
    ap.add_argument("--tag", default="", help="suffix for points<tag>.csv / summary<tag>.md")
    a = ap.parse_args()
    root = Path(a.root)
    pts, runs = load(root, a.scales)
    with open(root / f"points{a.tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pts[0]))
        w.writeheader()
        w.writerows(pts)
    text = summarize(pts, runs, a.reference)
    (root / f"summary{a.tag}.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
