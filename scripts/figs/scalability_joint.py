"""Scalability of the fleet ILP at matched availability: cheapest deployment as available as ``rf5-blind`` (joint MC).

    python scripts/figs/scalability_joint.py --num-rsms 1 10 100 1000 10000 --prices rho0 rho1 --capacity 500

Plan: docs/plans/figs-06-scalability-joint.md. Per (N RSMs, price model), each in its own process, timing every
component (wall and CPU seconds):

1. ``baseline``: ``rf5-blind`` (scripts/experiment_sizing.baseline: region-balanced, blind to faults and prices);
   its per-placement exact MC (the product bound) and its **joint** availability. The joint value is the target.
2. ``candidates``: the default (simplified) candidate generation of scripts/pilot_fleet_frontier.py -- clusters +
   centroid-table machine score, Gurobi knapsack fleets at fractions of ``rf5-blind``'s cost, a covering plus
   randomized packing passes per fleet -- and exact MC (500k runs) on every candidate.
3. ``ilp``: min-cost Gurobi ILP (pilot_fleet_frontier.cost_tiebreak) with summed per-RSM unavailability capped at
   N x (1 - A0), where A0 is rf5-blind's product availability (``--initial-bound product``, default) or the joint
   target (``joint``, rows before 2026-12-06); budget = ``rf5-blind``'s cost. Winner's-curse guard
   (``--min-batches``, default 3): every placement the ILP picks gets fresh-seed exact batches until it has
   ``min_batches`` and the ILP re-solves on the updated means until all picks are fully scored, so the cost of
   the guard scales with the picks, not with the candidates. Timed inside ``ilp`` (``rescore_mc_s``).
4. ``joint``: the chosen deployment's joint availability (powder.faults.joint_mc deployment jobs).
5. ``reilp`` (only if the joint availability is below the target): the cap is tightened by the observed
   joint/product unavailability ratio (x ``--reilp-margin``) and the ILP re-solved, then re-scored jointly; at most
   ``--max-reilp`` times.

No caching: every run uses a fresh, empty cache directory (deleted afterwards), so all MC work is inside the timed
run. Joint MC: the deployment job gets every *distinct* placement once and the user-RSM mean is weighted by
multiplicity (with no gate RSMs the mean over users is linear in per-user availability and RSMs with the same
machines have the same law, so this is the same estimand; the engine cost no longer grows with N for repeated
placements). Rows: ``<output>/rows/<price>-n<N>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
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
from powder.faults.joint_mc import deployment_job  # noqa: E402
from powder.mc_jobs import ensure_binary  # noqa: E402
from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol  # noqa: E402
from scripts.experiment_sizing import baseline  # noqa: E402

nines = P.nines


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


def joint_weighted(placements, by_id, protocol, strategy, horizon_s, network, *, runs: int, threads: int,
                   seed: int, chunk_runs: int | None = None, max_users_per_job: int = 250) -> dict:
    """Joint availability of a deployment (no gates): distinct placements once, mean weighted by multiplicity.
    The s.e. is from the spread of the per-run-block weighted means (blocks are independent run ranges).

    Each job is built and serialized once; each run block only substitutes its run count and base seed (the
    engine seeds run i with base_seed + i, so blocking does not change any run). Rebuilding the JSON per block
    (joint_mc.joint_availability) holds the GIL and starved the engines at N=3000.

    Sharding (2026-12-07): more than ``max_users_per_job`` distinct placements are split into shards, one job per
    (shard, run block). With no gate RSMs a user's availability does not depend on which other users share its
    job, so the deployment mean is the weighted sum of the shards' means for the same run block. At N=10k
    rf5-blind has 7,216 distinct placements: one 1.08 GB job JSON per block x 184 concurrent blocks ran the VM
    out of memory. ``all_users_up`` is only reported for an unsharded job (it is not a per-user quantity).
    Default block size: about 3 jobs per thread, at least 2,000 runs."""
    counts = Counter(tuple(sorted(p)) for p in placements)
    users = list(counts)
    w = np.array([counts[u] for u in users], dtype=float)
    w /= w.sum()
    shards = [list(range(i, min(len(users), i + max_users_per_job))) for i in range(0, len(users), max_users_per_job)]
    if chunk_runs is None:
        chunk_runs = max(2_000, -(-runs * len(shards) // (3 * max(1, threads))))
    chunks = max(1, -(-runs // chunk_runs))
    size = -(-runs // chunks)
    spans = [(lo, min(runs, lo + size)) for lo in range(0, runs, size)]
    binary = str(ensure_binary())
    templates = []
    for sh in shards:
        job = deployment_job([users[i] for i in sh], [], by_id, protocol, strategy, horizon_s, network, runs=1, seed=0)
        job["num_runs"], job["base_seed"] = "@RUNS@", "@SEED@"
        templates.append(json.dumps(job))

    def one(task):
        k, (lo, hi) = task
        payload = templates[k].replace('"@RUNS@"', str(hi - lo), 1).replace('"@SEED@"', str(seed + lo), 1)
        done = subprocess.run([binary, "--config", "-"], input=payload, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"the Monte Carlo engine exited {done.returncode}:\n{done.stderr.strip()}")
        out = json.loads(done.stdout)
        out = out[0] if isinstance(out, list) else out
        if out.get("error"):
            raise RuntimeError(f"deployment job failed: {out['error']}")
        rec = out["deployment"]
        return (rec["num_runs"], float(np.dot(w[shards[k]], rec["per_user_availability"])),
                rec["all_users_up"]["mean"])

    tasks = [(k, sp) for sp in spans for k in range(len(shards))]
    with ThreadPoolExecutor(max(1, threads)) as tp:
        res = dict(zip(tasks, tp.map(one, tasks)))
    n = np.array([res[(0, sp)][0] for sp in spans], dtype=float)
    m = np.array([sum(res[(k, sp)][1] for k in range(len(shards))) for sp in spans])   # deployment mean per block
    mean = float(np.dot(n, m) / n.sum())
    nb = len(spans)
    se = float(math.sqrt(np.dot(n, (m - mean) ** 2) / n.sum() / max(1, nb - 1))) if nb > 1 else float("nan")
    return {"mean_availability": mean, "se": se, "nines": nines(mean),
            "nines_ci95": [nines(mean - 1.96 * se), nines(min(mean + 1.96 * se, 1 - 1e-15))],
            "all_users_up": (float(np.dot(n, [res[(0, sp)][2] for sp in spans]) / n.sum()) if len(shards) == 1
                             else None),
            "runs": int(n.sum()), "chunks": nb, "shards": len(shards), "distinct_placements": len(users),
            "seed": seed}


class TrackedExact(P.Exact):
    """pilot_fleet_frontier.Exact that also keeps every batch's mean, so the picks' batch-to-batch spread
    (relative noise) and first-batch optimism (winner's curse) can be measured."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.hist: dict[tuple[str, ...], list[float]] = {}

    def _record(self, ids, mean: float) -> None:
        self.hist.setdefault(ids, []).append(mean)
        super()._record(ids, mean)

    #: after screening: each batch() call brings every listed placement to ``min_batches`` (Exact.batch adds one
    #: per call, so a pick would otherwise have to be picked ``min_batches`` ILP rounds running before it counts)
    full = False

    rescored: set = frozenset()

    def batch(self, placements) -> None:
        todo = [tuple(sorted(p)) for p in placements]
        if self.full:   # count the placements the guard re-scores (picks not yet at min_batches)
            self.rescored = self.rescored | {p for p in todo if self.needs(p)}
        super().batch(todo)
        while self.full and any(self.needs(p) for p in todo):
            super().batch([p for p in todo if self.needs(p)])


def curse_stats(placements, exact: TrackedExact) -> dict:
    """Over the deployment's distinct placements with >= 2 batches: unavailability of batch 0 (the screening
    score the ILP selected on) vs the mean of the later, fresh-seed batches, and the batches' relative spread."""
    first = later = 0.0
    rel = []
    n = 0
    for ids, k in Counter(tuple(sorted(p)) for p in placements).items():
        h = exact.hist.get(ids, [])
        if len(h) < 2:
            continue
        u = [1 - x for x in h]
        first += k * u[0]
        later += k * float(np.mean(u[1:]))
        if np.mean(u) > 0:
            rel.append(float(np.std(u, ddof=1) / np.mean(u)))
        n += 1
    return {"placements_rescored": n, "batch0_unavailability_sum": first, "later_unavailability_sum": later,
            "later_over_batch0": later / first if first > 0 else None,
            "median_rel_sd_per_batch": float(np.median(rel)) if rel else None}


def _markov_worker_init() -> None:
    os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"   # one solve per process


def markov_availability(job) -> float:
    """Steady-state availability of one placement's Raft CTMC (NO_ORPHANS by default), solved sparse with the
    pinned normalization (powder.markov_solver.steady_state; the dense default row is ~100x slower here). The
    chain models the machines' own faults only, not region/AZ outages."""
    from powder.markov_solver import steady_state
    from powder.scenario import QualityLevel, build_markov_model
    cfgs, protocol, strategy, quality = job
    mdl = build_markov_model(list(cfgs), protocol, strategy, QualityLevel[quality])
    pi = steady_state(mdl, backend="scipy" if len(cfgs) <= 3 else "pardiso", normalization="pin")
    return float(pi[mdl.live_mask].sum())


def cap_candidates(pool, cap: int, price, u_of, keep=()) -> list:
    """At most ``cap`` candidates (plus ``keep``): per RF a quota proportional to its share of the pool, filled by
    alternating the cheapest and the lowest summed machine downtime score (the same alternation as the hybrid
    menu cap of docs/plans/exec-02-hybrid-markov-mc.md). No MC or Markov work is needed to rank."""
    if cap <= 0 or len(pool) <= cap:
        return list(pool)
    by_rf: dict[int, list] = {}
    for p in pool:
        by_rf.setdefault(len(p), []).append(p)
    out = dict.fromkeys(keep)
    for r, ps in sorted(by_rf.items()):
        quota = max(1, round(cap * len(ps) / len(pool)))
        cheap = sorted(ps, key=lambda q: (sum(price[m] for m in q), sum(u_of[m] for m in q), q))
        good = sorted(ps, key=lambda q: (sum(u_of[m] for m in q), sum(price[m] for m in q), q))
        got, i = {}, 0
        while len(got) < min(quota, len(ps)):
            for lst in (cheap, good):
                if i < len(lst) and len(got) < quota:
                    got.setdefault(lst[i], None)
            i += 1
        out.update(got)
    return list(out)


def guarded_min_cost(pool, warm, price, exact, estimate, num_rsms, capacity, budget, cap_ppm, *, pessimism,
                     rounds, threads, time_limit, joint_ok=None):
    """pilot_fleet_frontier.cost_tiebreak's min-cost loop (no gates, machine-only), with an early stop.

    Each round: Gurobi min $/h subject to summed unavailability <= ``cap_ppm`` on the current scores (exact MC
    where known, else ``1 - pessimism x (1 - estimate)``); picks not yet at min_batches are re-scored (exact.full);
    a round whose picks were all already re-scored and meet the cap is verified and ends the loop. Early stop
    (user decision 2026-12-07): after a round that re-scored picks, ``joint_ok(picks)`` (joint MC of the
    selection) may accept the selection -- e.g. within 0.05 nines of rf5-blind's joint availability -- and end
    the re-scoring. Returns (solution or None, rounds, Gurobi s, re-scoring s, joint checks, stop reason)."""
    from powder.placement_optimizer import PlacementCandidate
    pool = list(dict.fromkeys([*pool, *(tuple(sorted(p)) for p in warm)]))
    warm = [tuple(sorted(p)) for p in warm]
    t_ilp = t_mc = 0.0
    best, checks = None, []

    def score(ids):
        return exact.memo[ids] if ids in exact.memo else 1.0 - pessimism * (1.0 - estimate(ids))

    for r in range(rounds):
        cands = [PlacementCandidate(f"c{i}", ids, score(ids), sum(price[m] for m in ids)) for i, ids in enumerate(pool)]
        sol = P.solve_unique_cost_gurobi(cands, price, capacity=capacity, num_rsms=num_rsms, budget=budget,
                                         warm_start=warm, time_limit=time_limit, threads=threads, minimize_cost=True,
                                         max_unavailability_ppm=cap_ppm, mip_gap=P.MIP_GAP)
        P._log_solve("min_cost", sol)
        t_ilp += sol.solver_runtime_seconds
        if not sol.selected:
            return best, r + 1, t_ilp, t_mc, checks, ("infeasible" if best is None else "verified")
        picks = [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)]
        missing = [p for p in dict.fromkeys(picks) if exact.needs(p)]
        if not missing:
            u = sum(1.0 - exact.memo[p] for p in picks) * 1e6
            if u <= cap_ppm * (1 + 1e-9):
                return sol, r + 1, t_ilp, t_mc, checks, "verified"
        t = time.time()
        exact.batch(missing)
        t_mc += time.time() - t
        if joint_ok is not None and missing:
            ok, rec = joint_ok(picks)
            checks.append({"round": r + 1, "cost_per_hour": sol.total_cost_per_hour, **rec})
            if ok:
                return sol, r + 1, t_ilp, t_mc, checks, "joint within tolerance"
        warm = picks
    return best, rounds, t_ilp, t_mc, checks, "round limit"


def deployment_row(placements, price, exact) -> dict:
    used = {m for p in placements for m in p}
    mean = sum(exact(p) for p in placements) / len(placements)
    return {"cost_per_hour": sum(price[m] for m in used), "product_availability": mean,
            "product_nines": nines(mean), "machines_used": len(used),
            "spot": sum(int(m[1:]) >= 1000 for m in used),
            "rf_counts": dict(sorted(Counter(len(p) for p in placements).items())),
            "distinct_placements": len(set(tuple(sorted(p)) for p in placements)),
            "placements": [list(p) for p in sorted(Counter(tuple(sorted(p)) for p in placements).items())]}


def run_one(a, n_rsms: int, price_model: str) -> dict:
    t0 = time.time()
    clock = Clock()
    log = lambda msg: print(f"[n{n_rsms} {price_model} {time.time() - t0:7.1f}s] {msg}", flush=True)  # noqa: E731
    cache = Path(tempfile.mkdtemp(prefix=f"scal-{price_model}-n{n_rsms}-"))
    P.MIP_GAP = float(a.mip_gap)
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
            exact = TrackedExact(by_id, protocol, strategy, horizon_s, network, n_exact, a.mc_threads,
                                 min_batches=a.min_batches,
                            cache_path=cache / "exact.json")
        joint = lambda pls, seed: joint_weighted(pls, by_id, protocol, strategy, horizon_s, network,  # noqa: E731
                                                 runs=a.joint_runs, threads=a.mc_threads, seed=seed)

        # 1. rf5-blind: product (exact per placement) and joint availability; the joint value is the target
        with clock("baseline_build"):
            dummy = lambda ms: type("S", (), {"availability": 0.0})()  # noqa: E731
            b = baseline(machines, n_rsms, 5, a.capacity, cheap=False, seed=0, scorer=dummy)
            base_pl = [tuple(sorted(p)) for p in b["placements"]]
        with clock("baseline_exact"):
            exact.batch(base_pl)
        base = deployment_row(base_pl, price, exact)
        with clock("baseline_joint"):
            base["joint"] = joint(base_pl, a.joint_seed)
        target = base["joint"]["mean_availability"]
        log(f"rf5-blind ${base['cost_per_hour']:.2f}/h, {base['machines_used']} machines, "
            f"{base['distinct_placements']} distinct placements: product {base['product_nines']:.3f}, "
            f"joint {base['joint']['nines']:.3f} nines")

        # 2. candidates: clusters + table score, fleets at fractions of rf5-blind's cost, packing, exact MC on all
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
            budgets = [fr * base["cost_per_hour"] for fr in a.budget_fractions]
            placements, fleets_per_budget = set(), []
            for bi, bud in enumerate(budgets):
                fleets = F.fleets_for_budget(feats, u, bud, num_rsms=n_rsms, capacity=a.capacity,
                                             sizes=a.fleet_sizes, repeats=a.fleet_repeats, alpha=a.alpha,
                                             solver="gurobi")
                fleets_per_budget.append(len(fleets))
                for i, fl in enumerate(fleets):
                    rng = random.Random(1000 * bi + i)
                    ff = [feat_of[m] for m in sorted(fl)]
                    rfs = [r for r in (3, 5, 7) if F.pack_pass(ff, r, 1, a.capacity, u_of, rng)]
                    if not rfs:
                        continue
                    mix = F.balanced_mix(n_rsms, a.capacity * len(ff), rfs)
                    for r, n_pass in F.split_passes(mix, a.passes).items():
                        placements.update(F.pack_pass(ff, r, n_rsms, a.capacity, u_of, rng))
                        for _ in range(n_pass):
                            placements.update(F.pack_pass(ff, r, n_rsms, a.capacity, u_of, rng, noise=0.5, near=0.1))
                log(f"budget {a.budget_fractions[bi]:g} x rf5 (${bud:.2f}/h): {len(fleets)} fleets, "
                    f"{len(placements)} placements so far")
            raw_candidates = len(placements)
        with clock("candidates_cap"):
            pool = cap_candidates(list(dict.fromkeys(placements)), a.candidate_cap, price, u_of, keep=base_pl)
            pool = list(dict.fromkeys([*pool, *base_pl]))
        markov = {}
        mk_rfs = set(a.markov_rfs) if a.screen == "markov" else set()
        with clock("candidates_markov"):
            todo = [p for p in pool if len(p) in mk_rfs and p not in exact.counts]
            if todo:
                import multiprocessing as mp
                with mp.get_context("spawn").Pool(a.mc_threads, initializer=_markov_worker_init) as mpool:
                    vals = mpool.map(markov_availability,
                                     [([by_id[m].node_config for m in p], protocol, strategy, a.markov_quality)
                                      for p in todo], chunksize=max(1, len(todo) // (4 * a.mc_threads)))
                markov = dict(zip(todo, vals))
        with clock("candidates_exact"):
            exact.batch([p for p in pool if p not in exact.counts and p not in markov])   # one screening batch each
        exact.full = True   # from here on, a pick is re-scored to min_batches in the round it is picked
        log(f"{raw_candidates} raw candidates -> {len(pool)} after cap {a.candidate_cap}: {len(markov)} Markov "
            f"({a.markov_quality}, RF {sorted(mk_rfs)}), {len(pool) - len(markov)} exact MC ({n_exact} runs)")

        def estimate(ids):   # unscored placements: Markov value (cost_tiebreak applies its pessimism to these)
            ids = tuple(sorted(ids))
            return markov[ids] if ids in markov else exact(ids)

        # 3-5. min-cost ILP at the product bound, joint check, re-ILP with a tighter bound while below target
        # first ILP: product bound at rf5-blind's own product availability (user decision 2026-12-06); the match is
        # still judged on the joint simulator against rf5-blind's joint availability (``target``)
        bound0 = base["product_availability"] if a.initial_bound == "product" else target
        cap_ppm = n_rsms * (1.0 - bound0) * 1e6
        iters = []
        warm = base_pl
        chosen, last_ok_cap = None, None
        for it in range(1 + a.max_reilp):
            name = "ilp" if it == 0 else "reilp"
            t_ilp = time.time()
            n_rescored0 = len(exact.rescored)
            early = {}

            def joint_ok(picks):   # early stop of the re-scoring rounds: joint MC of the current selection
                t_j = time.time()
                j = joint(picks, a.joint_seed)
                early["last"] = (tuple(tuple(sorted(p)) for p in picks), j)
                ok = j["nines"] >= nines(target) - max(0.0, a.match_tolerance_nines)
                return ok, {"joint_nines": j["nines"], "joint_s": time.time() - t_j, "accepted": ok}

            with clock(name):
                sol, rounds, ilp_s, mc_s, checks, reason = guarded_min_cost(
                    pool, warm, price, exact, estimate, n_rsms, a.capacity, base["cost_per_hour"] * (1 + 1e-9),
                    cap_ppm, pessimism=a.markov_pessimism, rounds=a.ilp_rounds, threads=a.gurobi_threads,
                    time_limit=a.ilp_time_limit, joint_ok=joint_ok if a.match_tolerance_nines >= 0 else None)
            entry = {"iteration": it, "cap_ppm": cap_ppm, "product_bound_availability": 1 - cap_ppm / n_rsms / 1e6,
                     "rounds": rounds, "gurobi_s": ilp_s, "mc_s": mc_s, "wall_s": time.time() - t_ilp,
                     "rescore_mc_s": mc_s, "placements_rescored": len(exact.rescored) - n_rescored0,
                     "stop_reason": reason, "joint_checks": checks,
                     "joint_check_s": sum(c["joint_s"] for c in checks),
                     "gurobi_solves": list(P.SOLVE_LOG[-rounds:])}
            if sol is None:
                entry["feasible"] = False
                entry["reason"] = ("no fully re-scored selection within the round limit" if reason == "round limit"
                                   else "infeasible")
                iters.append(entry)
                log(f"{name} {it}: {entry['reason']} at product bound {nines(entry['product_bound_availability']):.3f} "
                    f"({rounds} rounds, Gurobi {ilp_s:.1f}s, re-scoring {mc_s:.1f}s)")
                if last_ok_cap is None:
                    break
                cap_ppm = math.sqrt(cap_ppm * last_ok_cap)   # back off halfway (geometrically) to the last cap
                continue
            pls = [it_.candidate.machine_ids for it_ in sol.selected for _ in range(it_.count)]
            dep = deployment_row(pls, price, exact)
            key = tuple(tuple(sorted(p)) for p in pls)
            with clock("joint" if it == 0 else "rejoint"):
                t_j = time.time()
                if "last" in early and early["last"][0] == key:   # already scored by the early-stop check
                    dep["joint"] = early["last"][1]
                else:
                    dep["joint"] = joint(pls, a.joint_seed)
                entry["joint_s"] = time.time() - t_j
            dep["winners_curse"] = curse_stats(pls, exact)
            entry.update(feasible=True, deployment=dep)
            iters.append(entry)
            ja = dep["joint"]["mean_availability"]
            met = dep["joint"]["nines"] >= nines(target) - max(0.0, a.match_tolerance_nines)
            if chosen is None or met or ja > chosen["joint"]["mean_availability"]:
                chosen = dep   # the reported deployment: the first match, else the most available so far
            last_ok_cap = cap_ppm
            log(f"{name} {it}: ${dep['cost_per_hour']:.2f}/h ({dep['cost_per_hour'] / base['cost_per_hour']:.0%} "
                f"of rf5-blind), product {dep['product_nines']:.3f}, joint {dep['joint']['nines']:.3f} vs target "
                f"{nines(target):.3f} (Gurobi {ilp_s:.1f}s, {rounds} rounds, pick re-scoring {mc_s:.1f}s, joint "
                f"{entry['joint_s']:.1f}s; picks' later/first-batch unavailability "
                f"{dep['winners_curse']['later_over_batch0']})")
            if met:
                break
            # tighten the product cap by the observed joint/product unavailability gap
            # assume the joint/product unavailability ratio of this deployment carries over to the next one
            cap_ppm = (n_rsms * (1.0 - target) * 1e6 * (1.0 - dep["product_availability"]) / max(1.0 - ja, 1e-300)
                       * a.reilp_margin)
            warm = base_pl
        matched = chosen is not None and chosen["joint"]["nines"] >= nines(target) - max(0.0, a.match_tolerance_nines)
        row = {"num_rsms": n_rsms, "price": price_model, "capacity": a.capacity, "tier": a.tier,
               "exact_runs": n_exact, "joint_runs": a.joint_runs, "joint_seed": a.joint_seed,
               "budget_fractions": a.budget_fractions, "fleets_per_budget": fleets_per_budget,
               "candidates": len(pool), "raw_candidates": raw_candidates, "markov_scored": len(markov),
               "table_entries": len(table.memo),
               "rf5_blind": base, "target_joint_availability": target, "target_nines": nines(target),
               "iterations": iters, "matched": matched, "ilp": chosen,
               "match_tolerance_nines": a.match_tolerance_nines,
               "savings_per_hour": (base["cost_per_hour"] - chosen["cost_per_hour"]) if chosen else None,
               "times": clock.t, "seconds": time.time() - t0,
               "optimizer_wall_s": sum(clock.t.get(k, {}).get("wall_s", 0.0) for k in
                                       ("candidates_gen", "candidates_cap", "candidates_markov", "candidates_exact", "ilp", "joint", "reilp",
                                        "rejoint")),
               "optimizer_cpu_s": sum(clock.t.get(k, {}).get("cpu_s", 0.0) for k in
                                      ("candidates_gen", "candidates_cap", "candidates_markov", "candidates_exact", "ilp", "joint", "reilp",
                                        "rejoint")),
               "args": {k: v for k, v in vars(a).items() if k not in ("num_rsms", "prices")},
               "cpus": os.cpu_count()}
        import gurobipy
        row["gurobi_version"] = ".".join(map(str, gurobipy.gurobi.version()))
        log(f"done: matched={matched}, optimizer {row['optimizer_wall_s']:.0f}s wall / {row['optimizer_cpu_s']:.0f}s CPU")
        return row
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-rsms", type=int, nargs="+", default=[1, 10, 100, 1000, 10000])
    ap.add_argument("--prices", nargs="+", default=["rho0", "rho1"])
    ap.add_argument("--capacity", type=int, default=500, help="RSM replicas per machine")
    ap.add_argument("--tier", choices=["all", "ondemand", "spot"], default="all")
    ap.add_argument("--budget-fractions", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0],
                    help="candidate fleets are built at these fractions of rf5-blind's $/h")
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--fleet-sizes", type=int, default=4)
    ap.add_argument("--fleet-repeats", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--exact-runs", type=int, default=None, help="default: pilot's 500k at 1x")
    ap.add_argument("--min-batches", type=int, default=10,
                    help="exact-MC batches (fresh seeds, --exact-runs each) a placement needs before the ILP may "
                         "keep it: candidates get 1 when screened, the ILP's picks are re-scored until they have "
                         "this many (pilot_fleet_frontier.Exact); 1 = screening scores only (the first sweep)")
    ap.add_argument("--candidate-cap", type=int, default=0,
                    help="keep at most this many candidates (plus rf5-blind's) before screening; 0 = all")
    ap.add_argument("--screen", choices=["mc", "markov"], default="mc",
                    help="screening score: exact MC for all, or a Markov chain for --markov-rfs (MC for the rest)")
    ap.add_argument("--markov-rfs", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--markov-quality", default="NO_ORPHANS")
    ap.add_argument("--markov-pessimism", type=float, default=1.5,
                    help="unscored (Markov) unavailability is multiplied by this in the min-cost ILP (main's default)")
    ap.add_argument("--ilp-rounds", type=int, default=200, help="ILP <-> pick re-scoring rounds per solve")
    ap.add_argument("--joint-runs", type=int, default=5_000_000,
                    help="joint MC runs (rare long outages dominate: ~100 events needed for ~10%% s.e.)")
    ap.add_argument("--joint-seed", type=int, default=2 * 10**9)
    ap.add_argument("--max-reilp", type=int, default=3)
    ap.add_argument("--match-tolerance-nines", type=float, default=0.05,
                    help="a deployment matches when its joint nines >= rf5-blind's joint nines - this; also stops the "
                         "pick re-scoring rounds early once the current selection meets it (joint MC per round). "
                         "Negative: exact match, no early stop (rows before 2026-12-07 used 0 and no early stop)")
    ap.add_argument("--initial-bound", choices=["product", "joint"], default="product",
                    help="first ILP's per-RSM product bound: rf5-blind's product availability (default) or its "
                         "joint availability (the target; rows before 2026-12-06)")
    ap.add_argument("--reilp-margin", type=float, default=0.95,
                    help="extra tightening factor on the unavailability cap per re-ILP")
    ap.add_argument("--mip-gap", type=float, default=1e-5)
    ap.add_argument("--ilp-time-limit", type=float, default=600.0)
    ap.add_argument("--mc-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--gurobi-threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", default="outputs/figs/scalability/joint-matched")
    ap.add_argument("--resume", action="store_true", help="skip configurations whose row exists")
    a = ap.parse_args()
    rows = ROOT / a.output / "rows"
    rows.mkdir(parents=True, exist_ok=True)
    for n in a.num_rsms:          # sequential: timings never contend for CPU
        for pm in a.prices:
            out = rows / f"{pm}-n{n}.json"
            if a.resume and out.exists():
                continue
            row = run_one(a, n, pm)
            out.write_text(json.dumps(row, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
