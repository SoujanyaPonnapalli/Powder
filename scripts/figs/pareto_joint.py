"""Pareto points at matched joint availability, with the scalability study's solver (docs/plans/pareto-ondemand-joint.md).

    python scripts/figs/pareto_joint.py --prices rho0 rho1 --tier ondemand --mc-threads 184 --gurobi-threads 32

Per price model, for each baseline (RF 3/5/7 x random / min-cost placement, scripts/experiment_sizing.baseline):
1. baseline: product availability (exact MC per placement) and joint availability (whole deployment on shared fault
   timelines: mean over RSMs and the fraction of time all RSMs are up).
2. candidates (once per price, shared by all baselines): the scalability pipeline -- k-means clusters + centroid-table
   machine score, Gurobi knapsack fleets at fractions of the most expensive baseline's cost and at every baseline's
   cost, covering + randomized packing, every baseline's placements as columns, capped (``--candidate-cap``) and
   screened by a Markov steady-state solve for RF3/RF5 and exact MC for RF7 (scripts/figs/scalability_joint.py).
3. max availability at the baseline's cost: Gurobi max-availability ILP with budget = baseline's $/h; every pick is
   re-scored to ``--min-batches`` fresh 500k-run batches before it counts (winner's-curse guard), re-solved until all
   picks are re-scored; then the joint MC.
4. min cost at the baseline's availability: the guarded min-cost ILP (scalability_joint.guarded_min_cost) with the
   product bound at max(baseline product availability, baseline joint mean), budget = baseline's $/h; joint MC of the result; while it misses the baseline on either
   joint metric (mean, all-up; no tolerance), tighten the product cap by the worse observed joint/product ratio and
   re-solve (at most ``--max-reilp``; an infeasible cap backs off halfway to the last feasible one). The baseline
   itself is always a column, so a matched answer at <= the baseline's cost exists.
Joint MC: ``--joint-runs`` per deployment (distinct placements once, unsharded at N=50, so all-up is reported), the
same seed for every deployment (common random numbers). Writes ``<output>/rows/x1-<price>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scripts.figs.scalability_joint as S  # noqa: E402
import scripts.pilot_fleet_frontier as P  # noqa: E402
from powder.faults import FaultLibrary  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402
from powder.faults import fleets as F  # noqa: E402
from powder.faults.centroid_table import CentroidTable  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.ilp import catalogue_machines  # noqa: E402
from powder.placement_optimizer import PlacementCandidate  # noqa: E402
from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol  # noqa: E402
from scripts.experiment_sizing import baseline  # noqa: E402

nines = P.nines
METRICS = ("mean_availability", "all_users_up")


def joint_metrics(j: dict) -> dict:
    return {"mean": j["mean_availability"], "all_up": j["all_users_up"],
            "mean_nines": nines(j["mean_availability"]), "all_up_nines": nines(j["all_users_up"])}


def meets(j: dict, target: dict) -> bool:
    """At least as available as the baseline on both joint metrics (no tolerance; common random numbers)."""
    return all(j[m] >= target[m] for m in METRICS)


def guarded_max_avail(pool, warm, price, exact, estimate, num_rsms, capacity, budget, *, pessimism, rounds, threads,
                      time_limit):
    """Max summed availability at ``budget``; picks not yet at min_batches are re-scored (exact.full) and the ILP
    re-solved on the new means until a round's picks are all re-scored. Returns (solution, rounds, Gurobi s, MC s)."""
    pool = list(dict.fromkeys([*pool, *(tuple(sorted(p)) for p in warm)]))
    warm = [tuple(sorted(p)) for p in warm]
    t_ilp = t_mc = 0.0
    sol = None

    def score(ids):
        return exact.memo[ids] if ids in exact.memo else 1.0 - pessimism * (1.0 - estimate(ids))

    for r in range(rounds):
        cands = [PlacementCandidate(f"c{i}", ids, score(ids), sum(price[m] for m in ids)) for i, ids in enumerate(pool)]
        sol = P.solve_unique_cost_gurobi(cands, price, capacity=capacity, num_rsms=num_rsms, budget=budget,
                                         warm_start=warm, time_limit=time_limit, threads=threads, mip_gap=P.MIP_GAP)
        P._log_solve("max_avail", sol)
        t_ilp += sol.solver_runtime_seconds
        if not sol.selected:
            return None, r + 1, t_ilp, t_mc
        picks = [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)]
        missing = [p for p in dict.fromkeys(picks) if exact.needs(p)]
        if not missing:
            return sol, r + 1, t_ilp, t_mc
        t = time.time()
        exact.batch(missing)
        t_mc += time.time() - t
        warm = picks
    return sol, rounds, t_ilp, t_mc


def run_price(a, price_model: str) -> dict:
    t0 = time.time()
    clock = S.Clock()
    log = lambda msg: print(f"[{price_model} {time.time() - t0:7.1f}s] {msg}", flush=True)  # noqa: E731
    cache = Path(tempfile.mkdtemp(prefix=f"pareto-{price_model}-"))
    P.MIP_GAP = float(a.mip_gap)
    N = a.num_rsms
    try:
        with clock("setup"):
            lib = FaultLibrary.load()
            cat = P.filter_tier(C.load(ROOT / P.CATALOGUE), a.tier)
            protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
            strategy = NodeReplacementStrategy(failure_timeout=600.0, default_node_config=None)
            network = scenario_network_config(lib, P.SCENARIO).as_network_config(engine=True)
            horizon_s = cat["horizon_h"] * 3600.0
            machines = catalogue_machines(lib, cat, scenario_id=P.SCENARIO, price=price_model, capacity=a.capacity)
            by_id = {m.machine_id: m for m in machines}
            price = {m.machine_id: m.node_config.cost_per_hour for m in machines}
            n_exact = a.exact_runs or P.simple_exact_runs(1.0)
            exact = S.TrackedExact(by_id, protocol, strategy, horizon_s, network, n_exact, a.mc_threads,
                                   min_batches=a.min_batches, cache_path=cache / "exact.json")

        def joint(pls):
            j = S.joint_weighted(pls, by_id, protocol, strategy, horizon_s, network, runs=a.joint_runs,
                                 threads=a.mc_threads, seed=a.joint_seed)
            return {**j, **joint_metrics(j)}

        # 1. baselines
        bases = {}
        dummy = lambda ms: type("S", (), {"availability": 0.0})()  # noqa: E731
        for rf in a.rfs:
            for pol in a.policies:
                name = f"rf{rf}-{pol}"
                with clock("baselines"):
                    b = baseline(machines, N, rf, a.capacity, cheap=(pol == "cheap"), seed=0, scorer=dummy)
                    pl = [tuple(sorted(p)) for p in b["placements"]]
                    exact.batch(pl)
                    row = S.deployment_row(pl, price, exact)
                    row["joint"] = joint(pl)
                bases[name] = row
                log(f"{name}: ${row['cost_per_hour']:.2f}/h, product {row['product_nines']:.3f}, joint mean "
                    f"{row['joint']['mean_nines']:.3f}, all-up {row['joint']['all_up_nines']:.3f}")
        base_pls = list(dict.fromkeys(tuple(p) for b in bases.values() for p, _ in b["placements"]))

        # 2. candidates (scalability pipeline), shared by every baseline of this price
        with clock("candidates_gen"):
            feats = F.features(machines)
            labels, cent = F.kmeans_log(feats, k=a.clusters, seed=0)
            med = F.medoids(feats, labels, cent)
            table = CentroidTable([machines[i].node_config for i in med],
                                  {f.machine_id: int(l) for f, l in zip(feats, labels)}, P.REGIONS,
                                  {f.machine_id: f.region for f in feats}, protocol, strategy, horizon_s=horizon_s,
                                  network=network, runs=max(2_000, P.exact_runs(1.0) // 5),
                                  cache_path=cache / "table.json")
            with ThreadPoolExecutor(a.mc_threads) as tp:
                u_c = [1 - x for x in tp.map(lambda j: table.availability([j, j, j], (1, 1, 1)), range(len(cent)))]
            lam = np.array([f.lam_t + f.lam_p for f in feats])
            u = np.array([u_c[l] * lam[i] / lam[med[l]] for i, l in enumerate(labels)])
            u_of = {f.machine_id: float(x) for f, x in zip(feats, u)}
            feat_of = {f.machine_id: f for f in feats}
            top = max(b["cost_per_hour"] for b in bases.values())
            budgets = sorted({*(fr * top for fr in a.budget_fractions), *(b["cost_per_hour"] for b in bases.values())})
            placements = set()
            for bi, bud in enumerate(budgets):
                fleets = F.fleets_for_budget(feats, u, bud, num_rsms=N, capacity=a.capacity, sizes=a.fleet_sizes,
                                             repeats=a.fleet_repeats, alpha=a.alpha, solver="gurobi")
                for i, fl in enumerate(fleets):
                    rng = random.Random(1000 * bi + i)
                    ff = [feat_of[m] for m in sorted(fl)]
                    rfs = [r for r in (3, 5, 7) if F.pack_pass(ff, r, 1, a.capacity, u_of, rng)]
                    if not rfs:
                        continue
                    mix = F.balanced_mix(N, a.capacity * len(ff), rfs)
                    for r, n_pass in F.split_passes(mix, a.passes).items():
                        placements.update(F.pack_pass(ff, r, N, a.capacity, u_of, rng))
                        for _ in range(n_pass):
                            placements.update(F.pack_pass(ff, r, N, a.capacity, u_of, rng, noise=0.5, near=0.1))
                log(f"budget ${bud:.2f}/h: {len(fleets)} fleets, {len(placements)} placements so far")
            raw = len(placements)
        with clock("candidates_cap"):
            pool = S.cap_candidates(list(dict.fromkeys(placements)), a.candidate_cap, price, u_of, keep=base_pls)
            pool = list(dict.fromkeys([*pool, *base_pls]))
        markov = {}
        mk_rfs = set(a.markov_rfs) if a.screen == "markov" else set()
        with clock("candidates_markov"):
            todo = [p for p in pool if len(p) in mk_rfs and p not in exact.counts]
            if todo:
                import multiprocessing as mp
                with mp.get_context("spawn").Pool(a.mc_threads, initializer=S._markov_worker_init) as mpool:
                    vals = mpool.map(S.markov_availability,
                                     [([by_id[m].node_config for m in p], protocol, strategy, a.markov_quality)
                                      for p in todo], chunksize=max(1, len(todo) // (4 * a.mc_threads)))
                markov = dict(zip(todo, vals))
        with clock("candidates_exact"):
            exact.batch([p for p in pool if p not in exact.counts and p not in markov])
        exact.full = True
        log(f"{raw} raw candidates -> {len(pool)} after cap {a.candidate_cap}: {len(markov)} Markov, "
            f"{len(pool) - len(markov)} exact MC")

        def estimate(ids):
            ids = tuple(sorted(ids))
            return markov[ids] if ids in markov else exact(ids)

        def picks_of(sol):
            return [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)]

        anchors = {}
        for name, base in bases.items():
            budget = base["cost_per_hour"] * (1 + 1e-9)
            bpl = [tuple(p) for p, k in base["placements"] for _ in range(k)]
            target = base["joint"]
            entry = {"baseline": name}
            # 3. max availability at the baseline's cost
            with clock("max_avail"):
                sol, rounds, g_s, mc_s = guarded_max_avail(pool, bpl, price, exact, estimate, N, a.capacity, budget,
                                                           pessimism=a.markov_pessimism, rounds=a.ilp_rounds,
                                                           threads=a.gurobi_threads, time_limit=a.ilp_time_limit)
                dep = S.deployment_row(picks_of(sol), price, exact)
                dep["joint"] = joint(picks_of(sol))
            dep.update(rounds=rounds, gurobi_s=g_s, rescore_mc_s=mc_s, beats_baseline=meets(dep["joint"], target))
            entry["max"] = dep
            log(f"{name} max-avail: ${dep['cost_per_hour']:.2f}/h, joint mean {dep['joint']['mean_nines']:.3f} "
                f"(base {target['mean_nines']:.3f}), all-up {dep['joint']['all_up_nines']:.3f} "
                f"(base {target['all_up_nines']:.3f}), {rounds} rounds")
            # 4. min cost at the baseline's availability, re-ILP while it misses either joint metric
            # initial bound: the stricter of the baseline's product and joint-mean availability (user, 2026-12-07)
            start_avail = max(base["product_availability"], target["mean"])
            cap_ppm = N * (1.0 - start_avail) * 1e6
            entry["min_start_availability"] = start_avail
            iters, chosen, last_ok = [], None, None
            with clock("min_cost"):
                for it in range(1 + a.max_reilp):
                    sol, rounds, g_s, mc_s, _, reason = S.guarded_min_cost(
                        pool, bpl, price, exact, estimate, N, a.capacity, budget, cap_ppm,
                        pessimism=a.markov_pessimism, rounds=a.ilp_rounds, threads=a.gurobi_threads,
                        time_limit=a.ilp_time_limit, joint_ok=None)
                    rec = {"iteration": it, "cap_ppm": cap_ppm, "rounds": rounds, "gurobi_s": g_s,
                           "rescore_mc_s": mc_s, "stop_reason": reason}
                    if sol is None:
                        rec["feasible"] = False
                        iters.append(rec)
                        log(f"{name} min-cost {it}: infeasible at cap {cap_ppm:.1f} ppm")
                        if last_ok is None:
                            break
                        cap_ppm = math.sqrt(cap_ppm * last_ok)
                        continue
                    pls = picks_of(sol)
                    dep = S.deployment_row(pls, price, exact)
                    dep["joint"] = joint(pls)
                    ok = meets(dep["joint"], target)
                    rec.update(feasible=True, deployment=dep, matched=ok)
                    iters.append(rec)
                    last_ok = cap_ppm
                    log(f"{name} min-cost {it}: ${dep['cost_per_hour']:.2f}/h, joint mean "
                        f"{dep['joint']['mean_nines']:.3f} vs {target['mean_nines']:.3f}, all-up "
                        f"{dep['joint']['all_up_nines']:.3f} vs {target['all_up_nines']:.3f} -> "
                        f"{'matched' if ok else 'miss'} ({rounds} rounds)")
                    if ok:
                        chosen = dep
                        break
                    used_ppm = sum(1.0 - exact.memo[tuple(sorted(p))] for p in pls) * 1e6
                    ratio = min((1.0 - target[m]) / max(1.0 - dep["joint"][m], 1e-300) for m in METRICS)
                    cap_ppm = used_ppm * ratio * a.reilp_margin
            if chosen is None:   # never matched: the baseline itself is the cheapest deployment known to match
                chosen = {**base, "fallback": "baseline (no matched ILP deployment)"}
            # max point guard: the ILP maximizes the product score, which can still lose to the baseline on the
            # joint metrics; report the best joint mean among every deployment evaluated at <= the baseline's cost
            if not entry["max"]["beats_baseline"]:
                pool_eval = [("max-avail ILP", entry["max"]), ("baseline", base),
                             *((f"min-cost ILP {r['iteration']}", r["deployment"]) for r in iters
                               if r.get("matched"))]
                src, best = max(pool_eval, key=lambda kv: (kv[1]["joint"]["mean"], kv[1]["joint"]["all_up"]))
                if src != "max-avail ILP":
                    entry["max_ilp"] = entry["max"]
                    entry["max"] = {**best, "fallback": src, "beats_baseline": meets(best["joint"], target)}
                    log(f"{name} max point: ILP pick lost to the baseline on joint; using {src}")
            entry["min"] = chosen
            entry["min_iterations"] = iters
            entry["min_matched_by_ilp"] = "fallback" not in chosen
            anchors[name] = entry
        row = {"price": price_model, "tier": a.tier, "num_rsms": N, "capacity": a.capacity, "rate_scale": 1.0,
               "exact_runs": n_exact, "min_batches": a.min_batches, "joint_runs": a.joint_runs,
               "joint_seed": a.joint_seed, "raw_candidates": raw, "candidates": len(pool),
               "markov_scored": len(markov), "baselines": bases, "anchors": anchors, "times": clock.t,
               "seconds": time.time() - t0, "args": {k: v for k, v in vars(a).items() if k != "prices"},
               "cpus": os.cpu_count()}
        log(f"done: {sum(e['min_matched_by_ilp'] for e in anchors.values())}/{len(anchors)} min-cost points matched "
            f"by the ILP, {time.time() - t0:.0f}s")
        return row
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prices", nargs="+", default=["rho0", "rho1"])
    ap.add_argument("--tier", choices=["all", "ondemand", "spot"], default="ondemand")
    ap.add_argument("--num-rsms", type=int, default=50)
    ap.add_argument("--capacity", type=int, default=5)
    ap.add_argument("--rfs", type=int, nargs="+", default=[3, 5, 7])
    ap.add_argument("--policies", nargs="+", default=["blind", "cheap"])
    ap.add_argument("--budget-fractions", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0],
                    help="extra fleet budgets, as fractions of the most expensive baseline's $/h")
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--fleet-sizes", type=int, default=4)
    ap.add_argument("--fleet-repeats", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--exact-runs", type=int, default=None, help="default: pilot's 500k at 1x")
    ap.add_argument("--min-batches", type=int, default=10, help="picks re-scored to this many batches (5M runs)")
    ap.add_argument("--candidate-cap", type=int, default=5000)
    ap.add_argument("--screen", choices=["mc", "markov"], default="markov")
    ap.add_argument("--markov-rfs", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--markov-quality", default="NO_ORPHANS")
    ap.add_argument("--markov-pessimism", type=float, default=1.5)
    ap.add_argument("--ilp-rounds", type=int, default=200)
    ap.add_argument("--joint-runs", type=int, default=5_000_000)
    ap.add_argument("--joint-seed", type=int, default=2 * 10**9)
    ap.add_argument("--max-reilp", type=int, default=5)
    ap.add_argument("--reilp-margin", type=float, default=0.95)
    ap.add_argument("--mip-gap", type=float, default=1e-5)
    ap.add_argument("--ilp-time-limit", type=float, default=600.0)
    ap.add_argument("--mc-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--gurobi-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", default="outputs/figs/pareto-ondemand-joint")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.output / "rows"
    out.mkdir(parents=True, exist_ok=True)
    for pm in a.prices:
        path = out / f"x1-{pm}.json"
        if a.resume and path.exists():
            continue
        row = run_price(a, pm)
        path.write_text(json.dumps(row, indent=1) + "\n")
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
