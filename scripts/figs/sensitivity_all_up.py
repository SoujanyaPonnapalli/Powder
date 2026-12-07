"""Fig 11 on joint availability (all RSMs up): min-cost deployment per assumed fault-rate multiplier m.

    python scripts/figs/sensitivity_all_up.py --scales 0.25 0.35 0.5 0.7 1 1.4 2 2.8 4 --target-nines 4.4

Plan: docs/plans/figs-07-sensitivity-all-up.md. Strategy of the scalability study (scripts/figs/scalability_joint.py on
branch scalability-joint), per m, machines' fault rates x m:

1. candidates: the default (simplified) generation of scripts/pilot_fleet_frontier.py at absolute budgets
   (``--budgets-usd``), plus the rf5-blind and RF 3/5/7 cheapest-first baseline placements as columns. Screening: RF3/RF5
   by the NO_ORPHANS Raft CTMC (``MarkovScreen``; steady state, machine faults only), the rest by exact MC.
2. ilp: min-cost Gurobi ILP (``cost_tiebreak``) with the **product** bound prod a_j >= B (``--product-bound-nines``,
   default T), i.e. summed per-RSM unavailability <= -ln B; Markov-scored columns enter with unavailability x ``--markov-pessimism``. Winner's-curse
   guard: every pick is re-scored to ``--min-batches`` fresh-seed exact batches before the selection counts.
3. joint check at m: the fraction of time **all** RSMs are up (joint MC, every RSM slot on shared fault timelines).
4. re-ILP while below T: cap x (product unavailability / all-up unavailability) x ``--reilp-margin``, at most
   ``--max-reilp`` times; an infeasible re-solve backs off halfway (geometrically) to the last feasible cap.
5. truth: all-up of the reported deployment at the true (1x) rates, on its own seed.

Rows: ``<output>/rows/x<m>-<price>.json`` with every component's wall and CPU seconds.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scripts.pilot_fleet_frontier as P  # noqa: E402
from powder.faults import FaultLibrary  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402
from powder.faults import fleets as F  # noqa: E402
from powder.faults.centroid_table import CentroidTable  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.ilp import catalogue_machines  # noqa: E402
from powder.faults.joint_mc import joint_availability  # noqa: E402
from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol  # noqa: E402
from scripts.experiment_sizing import baseline  # noqa: E402

nines = P.nines
JOINT_SEED_M, JOINT_SEED_TRUTH = 3 * 10**9, 4 * 10**9


class Clock:
    """Wall and CPU seconds per named component (CPU includes threads and reaped children: Rust MC)."""

    def __init__(self):
        self.t: dict[str, dict[str, float]] = {}

    def __call__(self, name: str):
        clock = self

        class _C:
            def __enter__(self):
                self.w, self.c = time.time(), P.cpu_s()

            def __exit__(self, *exc):
                d = clock.t.setdefault(name, {"wall_s": 0.0, "cpu_s": 0.0})
                d["wall_s"] += time.time() - self.w
                d["cpu_s"] += P.cpu_s() - self.c
        return _C()


class GuardedExact(P.Exact):
    """Exact MC whose ``batch`` brings every listed placement to ``min_batches`` once ``full`` is set (the
    winner's-curse guard: a pick is fully re-scored in the round it is picked); keeps every batch mean."""

    full = False

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.hist: dict[tuple[str, ...], list[float]] = {}
        self.rescored: set = set()

    def _record(self, ids, mean: float) -> None:
        self.hist.setdefault(ids, []).append(mean)
        super()._record(ids, mean)

    def batch(self, placements) -> None:
        todo = [tuple(sorted(p)) for p in placements]
        if self.full:
            self.rescored |= {p for p in todo if self.needs(p)}
        super().batch(todo)
        while self.full and any(self.needs(p) for p in todo):
            super().batch([p for p in todo if self.needs(p)])


def product_cap_ppm(target: float) -> float:
    """Summed per-RSM unavailability cap (ppm) for prod a_j >= target: -ln(target) (= sum u_j to O(u^2))."""
    return -math.log(target) * 1e6


def reilp_cap(target: float, product_unavail: float, joint_unavail: float, margin: float) -> float:
    """Tighter cap after a joint miss: the target's unavailability scaled by this deployment's product/joint ratio."""
    return (1.0 - target) * 1e6 * product_unavail / max(joint_unavail, 1e-300) * margin


def all_up(placements, by_id, protocol, strategy, horizon_s, network, *, runs: int, threads: int, seed: int) -> dict:
    """Joint MC of every RSM slot; returns the all-up fraction (+ s.e., nines, CI) and the per-RSM mean."""
    j = joint_availability([list(p) for p in placements], [], by_id, protocol, strategy, horizon_s, network,
                           runs=runs, threads=threads, seed=seed, chunk_runs=max(2_000, runs // (4 * threads)))
    a, se = j["all_users_up"], j["all_users_up_se"]
    return {"all_up": a, "all_up_se": se, "nines": nines(a),
            "nines_ci95": [nines(a - 1.96 * se), nines(min(a + 1.96 * se, 1 - 1e-15))],
            "mean_availability": j["mean_availability"], "mean_nines": j["nines"], "runs": j["runs"], "seed": seed}


def deployment(placements, price, exact) -> dict:
    used = {m for p in placements for m in p}
    us = [1.0 - exact(p) for p in placements]
    prod = math.exp(sum(math.log1p(-u) for u in us))
    return {"cost_per_hour": sum(price[m] for m in used), "product_availability": prod,
            "product_nines": nines(prod), "mean_availability": 1 - sum(us) / len(us), "machines_used": len(used),
            "rf_counts": {str(k): v for k, v in sorted(Counter(len(p) for p in placements).items())},
            "placements": [list(p) for p in placements]}


def setup(a, k: float, price_model: str):
    lib = FaultLibrary.load()
    cat = P.filter_tier(C.load(ROOT / P.CATALOGUE), a.tier)
    protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    strategy = NodeReplacementStrategy(failure_timeout=600.0, default_node_config=None)
    network = scenario_network_config(lib, P.SCENARIO).as_network_config(engine=True)
    machines = catalogue_machines(lib, cat, scenario_id=P.SCENARIO, price=price_model, capacity=a.capacity,
                                  rate_scale=k)
    return machines, protocol, strategy, cat["horizon_h"] * 3600.0, network


def run_one(a, k: float, price_model: str) -> dict:
    t0, clock = time.time(), Clock()
    log = lambda msg: print(f"[x{k:g} {price_model} {time.time() - t0:7.1f}s] {msg}", flush=True)  # noqa: E731
    P.MIP_GAP = float(a.mip_gap)
    cache = Path(a.output) / "cache"
    with clock("setup"):
        machines, protocol, strategy, horizon_s, network = setup(a, k, price_model)
        by_id = {m.machine_id: m for m in machines}
        price = {m.machine_id: m.node_config.cost_per_hour for m in machines}
        n_exact = a.exact_runs or P.simple_exact_runs(k)
        exact = GuardedExact(by_id, protocol, strategy, horizon_s, network, n_exact, a.mc_threads,
                             min_batches=a.min_batches, cache_path=cache / f"exact-x{k:g}-r{n_exact}.json")
        screen = P.MarkovScreen(by_id, protocol, strategy, a.markov_rfs, a.markov_quality, a.mc_threads,
                                cache / f"markov-x{k:g}-{a.markov_quality}.json") if a.screen == "markov" else None
    target = 1.0 - 10.0 ** (-a.target_nines)
    joint_m = lambda pls, seed: all_up(pls, by_id, protocol, strategy, horizon_s, network,  # noqa: E731
                                       runs=a.joint_runs, threads=a.mc_threads, seed=seed)

    # baselines: rf5-blind (columns + warm start) and the cheapest-first RF 3/5/7 (cheap columns)
    with clock("baselines"):
        dummy = lambda ms: type("S", (), {"availability": 0.0})()  # noqa: E731
        bases = {f"rf{rf}-{'cheap' if cheap else 'blind'}":
                 [tuple(sorted(p)) for p in baseline(machines, a.num_rsms, rf, a.capacity, cheap=cheap, seed=0,
                                                     scorer=dummy)["placements"]]
                 for rf in (3, 5, 7) for cheap in (False, True)}
        base_cols = list(dict.fromkeys(p for pls in bases.values() for p in pls))
        exact.batch(base_cols)
    base = {n: {kk: v for kk, v in deployment(pls, price, exact).items() if kk != "placements"} for n, pls in bases.items()}
    log("baselines: " + ", ".join(f"{n} ${b['cost_per_hour']:.2f} product {b['product_nines']:.2f}"
                                  for n, b in base.items()))

    # candidates: clusters + table score, knapsack fleets at each budget, covering + randomized passes
    with clock("candidates_gen"):
        feats = F.features(machines)
        labels, cent = F.kmeans_log(feats, k=a.clusters, seed=0)
        med = F.medoids(feats, labels, cent)
        table = CentroidTable([machines[i].node_config for i in med],
                              {f.machine_id: int(l) for f, l in zip(feats, labels)}, P.REGIONS,
                              {f.machine_id: f.region for f in feats}, protocol, strategy, horizon_s=horizon_s,
                              network=network, runs=max(2_000, P.exact_runs(k) // 5),
                              cache_path=cache / f"table-x{k:g}.json")
        with ThreadPoolExecutor(a.mc_threads) as tp:
            u_c = [1 - x for x in tp.map(lambda j: table.availability([j, j, j], (1, 1, 1)), range(len(cent)))]
        lam = np.array([f.lam_t + f.lam_p for f in feats])
        u = np.array([u_c[l] * lam[i] / lam[med[l]] for i, l in enumerate(labels)])
        u_of = {f.machine_id: float(x) for f, x in zip(feats, u)}
        feat_of = {f.machine_id: f for f in feats}
        placements, fleets_per_budget = set(), []
        for bi, bud in enumerate(a.budgets_usd):
            fleets = F.fleets_for_budget(feats, u, bud, num_rsms=a.num_rsms, capacity=a.capacity,
                                         sizes=a.fleet_sizes, repeats=a.fleet_repeats, alpha=a.alpha, solver="gurobi")
            fleets_per_budget.append(len(fleets))
            for i, fl in enumerate(fleets):
                rng = random.Random(1000 * bi + i)
                ff = [feat_of[m] for m in sorted(fl)]
                rfs = [r for r in (3, 5, 7) if F.pack_pass(ff, r, 1, a.capacity, u_of, rng)]
                if not rfs:
                    continue
                mix = F.balanced_mix(a.num_rsms, a.capacity * len(ff), rfs)
                for r, n_pass in F.split_passes(mix, a.passes).items():
                    placements.update(F.pack_pass(ff, r, a.num_rsms, a.capacity, u_of, rng))
                    for _ in range(n_pass):
                        placements.update(F.pack_pass(ff, r, a.num_rsms, a.capacity, u_of, rng, noise=0.5, near=0.1))
            log(f"budget ${bud:.2f}/h: {len(fleets)} fleets, {len(placements)} placements so far")
        pool = list(dict.fromkeys([*(tuple(sorted(p)) for p in placements), *base_cols]))
    with clock("candidates_markov"):
        mk = [p for p in pool if screen is not None and screen.wants(p) and p not in exact.memo]
        if screen is not None:
            screen.batch(mk)
    with clock("candidates_exact"):
        exact.batch([p for p in pool if p not in exact.memo and not (screen and p in screen.memo)])
    exact.full = True
    log(f"{len(pool)} candidates: {len(mk)} Markov ({a.markov_quality}, RF {a.markov_rfs}), "
        f"{len(pool) - len(mk)} exact MC ({n_exact} runs)")

    def estimate(ids):   # unscored: Markov value (cost_tiebreak multiplies its unavailability by the pessimism)
        ids = tuple(sorted(ids))
        return exact(ids) if (ids in exact.memo or screen is None or ids not in screen.memo) else screen.memo[ids]

    pb = a.product_bound_nines if a.product_bound_nines is not None else a.target_nines
    cap, last_ok, iters, chosen = product_cap_ppm(1.0 - 10.0 ** (-pb)), None, [], None
    warm = bases["rf5-blind"]
    for it in range(1 + a.max_reilp):
        name = "ilp" if it == 0 else "reilp"
        tw, n_res0 = time.time(), len(exact.rescored)
        with clock(name):
            sol, rounds, ilp_s, mc_s = P.cost_tiebreak(
                pool, warm, price, exact, estimate, a.num_rsms, a.capacity, a.budget_cap * (1 + 1e-9),
                tolerance_nines=0.0, cap_ppm=cap, threads=a.gurobi_threads, time_limit=a.ilp_time_limit,
                rounds=a.ilp_rounds, pessimism=a.markov_pessimism)
        e = {"iteration": it, "cap_ppm": cap, "product_bound_nines": nines(math.exp(-cap / 1e6)), "rounds": rounds,
             "gurobi_s": ilp_s, "rescore_mc_s": mc_s, "wall_s": time.time() - tw,
             "placements_rescored": len(exact.rescored) - n_res0}
        if sol is None:
            e.update(feasible=False, reason="round limit" if rounds >= a.ilp_rounds else "infeasible")
            iters.append(e)
            log(f"{name} {it}: {e['reason']} at product bound {e['product_bound_nines']:.3f}")
            if last_ok is None and it == 0 and a.loosen:
                # product >= T unattainable: loosen by the product/all-up ratio of the highest-product baseline at m
                ref = max(base, key=lambda n: base[n]["product_availability"])
                with clock("joint_m"):
                    rj = joint_m(bases[ref], JOINT_SEED_M + 1)
                cap = reilp_cap(target, 1 - base[ref]["product_availability"], 1 - rj["all_up"], a.reilp_margin)
                e["loosen"] = {"reference": ref, "product_nines": base[ref]["product_nines"], "all_up_at_m": rj,
                               "new_cap_ppm": cap, "new_product_bound_nines": nines(math.exp(-cap / 1e6))}
                log(f"loosen: {ref} product {base[ref]['product_nines']:.3f}, all-up at m {rj['nines']:.3f} -> "
                    f"product bound {e['loosen']['new_product_bound_nines']:.3f}")
                continue
            if last_ok is None:
                break
            cap = math.sqrt(cap * last_ok)
            continue
        pls = [x.candidate.machine_ids for x in sol.selected for _ in range(x.count)]
        dep = deployment(pls, price, exact)
        with clock("joint_m"):
            dep["joint_at_m"] = joint_m(pls, JOINT_SEED_M)
        e.update(feasible=True, deployment={kk: v for kk, v in dep.items() if kk != "placements"})
        iters.append(e)
        ja = dep["joint_at_m"]["all_up"]
        if chosen is None or ja >= target or ja > chosen["joint_at_m"]["all_up"]:
            chosen = dep
        last_ok = cap
        log(f"{name} {it}: ${dep['cost_per_hour']:.2f}/h, product {dep['product_nines']:.3f}, all-up at m "
            f"{dep['joint_at_m']['nines']:.3f} vs target {a.target_nines:g} ({rounds} rounds, Gurobi {ilp_s:.0f}s, "
            f"re-scoring {mc_s:.0f}s)")
        if ja >= target:
            break
        cap = reilp_cap(target, 1 - dep["product_availability"], 1 - ja, a.reilp_margin)
    matched = chosen is not None and chosen["joint_at_m"]["all_up"] >= target
    if chosen is not None:   # truth: the reported deployment at the true (1x) rates
        with clock("truth"):
            tm, tp_, ts, th, tn = setup(a, 1.0, price_model)
            chosen["true_joint"] = all_up(chosen["placements"], {m.machine_id: m for m in tm}, tp_, ts, th, tn,
                                          runs=a.joint_runs, threads=a.mc_threads, seed=JOINT_SEED_TRUTH)
        log(f"truth at 1x: all-up {chosen['true_joint']['nines']:.3f} {chosen['true_joint']['nines_ci95']}")
    if exact.cache_path:
        exact.save()
    row = {"rate_scale": k, "price": price_model, "tier": a.tier, "num_rsms": a.num_rsms, "capacity": a.capacity,
           "target_nines": a.target_nines, "product_bound_nines": pb, "matched": matched, "deployment": chosen, "iterations": iters,
           "baselines": base, "candidates": len(pool), "markov_scored": len(mk), "exact_runs": n_exact,
           "joint_runs": a.joint_runs, "fleets_per_budget": fleets_per_budget, "times": clock.t,
           "seconds": time.time() - t0, "args": vars(a), "cpus": os.cpu_count()}
    out = Path(a.output) / "rows" / f"x{k:g}-{price_model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=1, default=str) + "\n")
    log(f"done: matched={matched}, {time.time() - t0:.0f}s")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4])
    ap.add_argument("--prices", nargs="+", default=["rho1"])
    ap.add_argument("--target-nines", type=float, default=4.4, help="all-RSMs-up joint availability target")
    ap.add_argument("--product-bound-nines", type=float, default=None,
                    help="first ILP's product bound (default: the target); tightened on a joint miss")
    ap.add_argument("--num-rsms", type=int, default=50)
    ap.add_argument("--capacity", type=int, default=5)
    ap.add_argument("--tier", choices=["all", "ondemand", "spot"], default="ondemand")
    ap.add_argument("--budgets-usd", type=float, nargs="+",
                    default=[10.1, 10.4, 10.8, 11.3, 12.25, 13.5, 16, 20, 31, 36, 42])
    ap.add_argument("--budget-cap", type=float, default=60.0, help="$/h cap of the min-cost ILP")
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--fleet-sizes", type=int, default=4)
    ap.add_argument("--fleet-repeats", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--exact-runs", type=int, default=None, help="default: the pilot's max(100k, 500k/sqrt(m))")
    ap.add_argument("--min-batches", type=int, default=10, help="winner's-curse guard: batches per pick")
    ap.add_argument("--screen", choices=["mc", "markov"], default="markov")
    ap.add_argument("--markov-rfs", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--markov-quality", default="NO_ORPHANS")
    ap.add_argument("--markov-pessimism", type=float, default=1.5)
    ap.add_argument("--ilp-rounds", type=int, default=200)
    ap.add_argument("--ilp-time-limit", type=float, default=600.0)
    ap.add_argument("--mip-gap", type=float, default=1e-5)
    ap.add_argument("--joint-runs", type=int, default=5_000_000)
    ap.add_argument("--max-reilp", type=int, default=3)
    ap.add_argument("--reilp-margin", type=float, default=0.95)
    ap.add_argument("--no-loosen", dest="loosen", action="store_false",
                    help="don't loosen an infeasible product bound by the best baseline's product/all-up ratio")
    ap.add_argument("--mc-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--gurobi-threads", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--output", default=str(ROOT / "outputs/figs/sensitivity-all-up"))
    ap.add_argument("--resume", action="store_true", help="skip multipliers whose row exists")
    a = ap.parse_args()
    for price_model in a.prices:   # sequential: one Gurobi session (the WLS licence is shared)
        for k in a.scales:
            if a.resume and (Path(a.output) / "rows" / f"x{k:g}-{price_model}.json").exists():
                continue
            run_one(a, k, price_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
