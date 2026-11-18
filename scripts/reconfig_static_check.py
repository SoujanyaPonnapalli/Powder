"""Does a never-reconfigured placement degrade over 6 months? (docs/plans/figs-05-reconfig-cadence-1x-check.md)

    python scripts/reconfig_static_check.py --stage A --scale 1
    python scripts/reconfig_static_check.py --stage B --scale 1 \
        --deployment outputs/figs/deployments/rows/x1-rho1.json --budget-key 0.5 --eval-runs 20000

Stage A: block-average fault rates of every catalogue machine over [t, t + block) for the whole horizon.
Stage B: the deployment chosen at t = 0, scored in every block with the cadence runner's ground-truth model
(Study.machines(t0, block) + the same Rust MC, protocol, replacement and network; long-run availability under
block-average hazards), plus a 95% CI from the per-run sample std. Cached per block, resumable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.faults.mc_scoring import node_config_batch_sampler  # noqa: E402
from scripts.reconfig_cadence import MONTH_H, Study  # noqa: E402


def study(a) -> Study:
    ns = argparse.Namespace(scale=a.scale, price="rho1", capacity=5, timeout_s=600.0, max_machines=0,
                            output=a.output, workload_json=None, write_gb_per_s=None, max_replica_moves=None,
                            num_rsms=50, gb_per_replica=100.0, eval_runs=a.eval_runs, threads=a.threads)
    return Study(ns)


def blocks(a):
    n = int(round(a.horizon_h / a.block_h))
    return [(i * a.block_h, (i + 1) * a.block_h) for i in range(n)]


def rate(d) -> float:
    return float(getattr(d, "rate", 0.0) or 0.0)


def stage_a(a, s: Study, used: set[str]) -> None:
    rows = {}
    for b0, b1 in blocks(a):
        ms = s.machines(b0, b1 - b0)
        rows[b0] = {m.machine_id: (rate(m.node_config.failure_dist), rate(m.node_config.data_loss_dist)) for m in ms}
    ids = sorted(rows[0.0])
    fail = np.array([[rows[t][i][0] for i in ids] for t in sorted(rows)])   # blocks x machines
    loss = np.array([[rows[t][i][1] for i in ids] for t in sorted(rows)])
    mask = np.array([i in used for i in ids])

    def ratio(x, sel):
        x = x[:, sel]
        lo = np.maximum(x.min(axis=0), 1e-300)
        r = x.max(axis=0) / lo
        return {"median": float(np.median(r)), "p90": float(np.percentile(r, 90)), "max": float(r.max())}

    out = {"blocks": len(rows), "block_h": a.block_h, "scale": a.scale,
           "transient_max_over_min": {"catalogue": ratio(fail, slice(None)), "deployment": ratio(fail, mask)},
           "permanent_max_over_min": {"catalogue": ratio(loss, slice(None)), "deployment": ratio(loss, mask)},
           "deployment_transient_per_h_by_block": {"mean": fail[:, mask].mean(axis=1).tolist(),
                                                   "max": fail[:, mask].max(axis=1).tolist()}}
    (s.out / f"stageA-x{a.scale:g}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("deployment_transient")}, indent=1))


def stage_b(a, s: Study, placements: list[tuple[str, ...]]) -> None:
    uniq = sorted(set(placements))
    bdir = s.out / f"blocks-x{a.scale:g}"
    bdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    bl = blocks(a)
    for n, (b0, b1) in enumerate(bl):
        path = bdir / f"t{b0:g}.json"
        if path.exists():
            continue
        by_id = {m.machine_id: m for m in s.machines(b0, b1 - b0)}
        chunks = max(1, -(-a.threads // len(uniq)))
        size = -(-a.eval_runs // chunks)

        def job(arg):
            ids, j = arg
            cfgs = [by_id[m].node_config for m in ids]
            smp = node_config_batch_sampler(cfgs, s.protocol, s.strategy, horizon_s=s.score_horizon_s,
                                            network=s.network)
            r = smp(size, 1_000_003 * j + int(b0) * 7919 + zlib.crc32('|'.join(ids).encode()) % 100_000)
            return ids, r.count, r.mean, r.sample_std

        with ThreadPoolExecutor(a.threads) as pool:
            parts = list(pool.map(job, [(p, j) for p in uniq for j in range(chunks)]))
        memo = {}
        for p in uniq:
            got = [(c, m, sd) for i, c, m, sd in parts if i == p]
            N = sum(c for c, _, _ in got)
            mean = sum(c * m for c, m, _ in got) / N
            # pooled variance (within + between chunks)
            var = sum((c - 1) * sd ** 2 + c * (m - mean) ** 2 for c, m, sd in got) / (N - 1)
            memo["|".join(p)] = {"mean": mean, "se": math.sqrt(var / N), "n": N}
        path.write_text(json.dumps(memo) + "\n")
        el = time.time() - t_start
        print(f"[{el:6.0f}s] block {n + 1}/{len(bl)}", flush=True)
        if n == 19 and el / 20 * len(bl) > a.cap_h * 3600:
            print(f"projected {el / 20 * len(bl) / 3600:.1f} h > cap {a.cap_h} h; stopping", flush=True)
            return
        if el > a.cap_h * 3600:
            print("cap reached; stopping (resumable)", flush=True)
            return
    summarize(a, s, placements, bdir)


def summarize(a, s, placements, bdir) -> None:
    bl = blocks(a)
    budget = 10 ** -a.sla_nines
    rows, worst = [], []
    for b0, b1 in bl:
        memo = json.loads((bdir / f"t{b0:g}.json").read_text())
        u = np.array([1 - memo["|".join(p)]["mean"] for p in placements])
        hi = np.array([1 - memo["|".join(p)]["mean"] + 1.96 * memo["|".join(p)]["se"] for p in placements])
        lo = np.maximum(u - (hi - u), 0)
        rows.append({"t0_h": b0, "mean_unavail": float(u.mean()), "max_unavail": float(u.max()),
                     "max_unavail_hi95": float(hi.max()),
                     "rsms_hi95_over_budget": int((hi > budget).sum()),
                     "rsms_lo95_over_budget": int((lo > budget).sum())})
        worst.append(u.max())
    months = []
    for mi in range(int(math.ceil(a.horizon_h / MONTH_H - 1e-9))):
        m0, m1 = mi * MONTH_H, min((mi + 1) * MONTH_H, a.horizon_h)
        sel = [r for r in rows if m0 <= r["t0_h"] < m1]
        # per-RSM monthly downtime (block-average unavailability x block minutes)
        down = np.zeros(len(placements))
        for r in sel:
            memo = json.loads((bdir / f"t{r['t0_h']:g}.json").read_text())
            down += np.array([(1 - memo["|".join(p)]["mean"]) * a.block_h * 60 for p in placements])
        allowed = budget * (m1 - m0) * 60
        months.append({"month": mi, "mean_downtime_min": float(down.mean()), "max_downtime_min": float(down.max()),
                       "budget_min": allowed, "rsms_violating": int((down > allowed).sum()),
                       "mean_sla_violation_min": float(np.maximum(down - allowed, 0).mean())})
    nines = lambda x: -math.log10(x) if x > 0 else float("inf")  # noqa: E731
    out = {"scale": a.scale, "deployment": a.deployment, "budget_key": a.budget_key, "eval_runs": a.eval_runs,
           "sla_nines": a.sla_nines, "block_h": a.block_h, "horizon_h": a.horizon_h,
           "blocks_any_rsm_point_over_budget": int(sum(w > budget for w in worst)),
           "blocks_any_rsm_hi95_over_budget": int(sum(r["rsms_hi95_over_budget"] > 0 for r in rows)),
           "blocks_any_rsm_lo95_over_budget": int(sum(r["rsms_lo95_over_budget"] > 0 for r in rows)),
           "worst_block_worst_rsm_nines": nines(max(worst)),
           "best_block_mean_nines": nines(min(r["mean_unavail"] for r in rows)),
           "worst_block_mean_nines": nines(max(r["mean_unavail"] for r in rows)),
           "months": months, "blocks": rows}
    (s.out / f"stageB-x{a.scale:g}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "blocks"}, indent=1))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = np.array([r["t0_h"] for r in rows]) / 24
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.plot(t, [r["mean_unavail"] * a.block_h * 60 for r in rows], lw=1, label="mean RSM")
        ax.plot(t, [r["max_unavail"] * a.block_h * 60 for r in rows], lw=1, label="worst RSM")
        ax.axhline(budget * a.block_h * 60, color="k", ls="--", lw=1, label=f"{a.sla_nines:g}-nines budget")
        ax.set_yscale("log"); ax.set_xlabel("day"); ax.set_ylabel(f"downtime per {a.block_h:g} h block (min)")
        ax.set_title(f"Static t=0 deployment, {a.scale:g}x fault rates"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(s.out / f"stageB-x{a.scale:g}.png", dpi=150)
    except ImportError:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B"], required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--deployment", default="outputs/figs/deployments/rows/x1-rho1.json")
    ap.add_argument("--budget-key", default="0.5")
    ap.add_argument("--eval-runs", type=int, default=20_000)
    ap.add_argument("--horizon-h", type=float, default=4380.0)
    ap.add_argument("--block-h", type=float, default=6.0)
    ap.add_argument("--sla-nines", type=float, default=5.0)
    ap.add_argument("--cap-h", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--output", default="outputs/reconfig-cadence-1x-check")
    a = ap.parse_args()
    s = study(a)
    dep = json.loads((ROOT / a.deployment).read_text())["new_ilp"][a.budget_key]
    placements = [tuple(sorted(p)) for p in dep["placements"]]
    if a.stage == "A":
        stage_a(a, s, {m for p in placements for m in p})
    else:
        stage_b(a, s, placements)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
