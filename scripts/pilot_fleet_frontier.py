"""Budget-targeted ILP frontier (docs/plans/ilp-fleet-sampling.md) vs the random-menu ILP and baselines.

    python scripts/pilot_fleet_frontier.py [--scales 1 10 20 30] [--prices rho0 rho1] [--workers 8]

Default pipeline (since 2026-12-04; docs/plans/ilp-ablation.md, docs/plans/ilp-gap-ablation.md): per budget,
Gurobi knapsack fleets -> a deterministic covering + randomized packing passes per fleet (machines ranked by the
centroid-table downtime score) -> exact MC on every candidate (500k runs at 1x, max(100k, 500k / sqrt(scale))) ->
one Gurobi ILP -> the 0.01-nines cost tie-break. ``--full-pipeline`` restores the earlier pipeline described below
(table-estimated candidates, swap ascent, ILP <-> MC loop, consolidation, lattice ascent; 100k runs at 1x); pass
``--lp-solver highs`` too to reproduce results from before 2026-12-03. In the ablation at 1x the default pipeline
was +0.047 validated nines and 5% cheaper than the full one.

Full pipeline, per (fault scale, price model), each in its own process:

1. Scaled catalogue machines; 16 k-means clusters on (log transient, log permanent rate); a lazy centroid
   MC table (medoid machines, region/AZ outages on, common random numbers).
2. Budgets = fractions of the random-menu ILP's unrestricted cost (as in pilot_ilp_rate_scale.py).
3. Per budget: knapsack fleets (fixed size, min downtime score, sizes swept fewest..most machines, 2 per
   size); per fleet a deterministic covering per RF plus randomized packing passes split by the balanced
   3/5/7 mix, scored by the table, then dominance swaps inside the fleet.
4. ILP per budget over placements from fleets of budgets <= B plus the fixed-RF baselines, on table
   scores; selected placements get exact MC on their real machines and the ILP re-solves until every
   selected placement is exact. Reported availability is exact MC only.
5. The old random-menu ILP (Markov-scored candidates) at the same budgets and the RF 3/5/7 price-blind /
   cheapest-first baselines are rescored with the same exact MC, so all points are comparable.

Exact MC uses the scaled horizon-average (constant-rate) machine configs and region/AZ outages of the
scenario; region/AZ outage rates are not scaled.

Total cost (``--write-gb-per-s R`` > 0): every RSM's leader sends R decimal GB/s to each follower; each
placement's replication $/h (transition_costs.replication_per_hour: uniform leader, AWS transfer prices, same AZ
free, inter-AZ and inter-region billed) is added to the bill everywhere a cost appears -- the budget grid
(fractions of the random-menu ILP's unrestricted *total* cost), the fleet knapsacks (machine budgets net of the
least traffic each RF can incur), every ILP's budget (fleet, lattice, random-menu), the cost tie-break's
objective, and the baselines' reported cost. R = 0 (default) is the machine-only pipeline, unchanged.

Baseline-anchored frontier (docs/plans/figs-05-pareto-frontiers.md): ``--baseline-budgets`` adds a budget at every
RF 3/5/7 baseline's cost (the max-availability point per baseline); ``--min-cost-anchors`` then finds, per baseline,
the cheapest deployment whose believed availability meets the baseline's (validated) availability, searching the
pools of the solved budgets that bracket it (never above the baseline's cost). With anchors, independent validation
covers the baselines (``--validate-baselines``) and the anchored points only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from collections import Counter
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.faults import FaultLibrary  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402
from powder.faults import fleets as F  # noqa: E402
from powder.faults.centroid_table import CentroidTable, load_cache, save_cache  # noqa: E402
from powder.faults.composed_availability import CandidateTimeline  # noqa: E402
import powder.faults.gurobi_ilp as GI  # noqa: E402
from powder.faults.gurobi_ilp import TransitionProblem, solve_transition_gurobi, solve_unique_cost_gurobi  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.ilp import solve_catalogue_placement  # noqa: E402
from powder.faults.joint_mc import joint_availability  # noqa: E402
from powder.faults.mc_scoring import node_config_batch_sampler  # noqa: E402
from powder.faults.prices import traffic_pricer  # noqa: E402
from powder.faults.transition_costs import edge_average_per_gb, replication_per_hour  # noqa: E402
from powder.faults.is_scoring import is_stats  # noqa: E402
from powder.placement_optimizer import PlacementCandidate, PlacementSolverConfig, solve_candidate_ilp  # noqa: E402
from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol  # noqa: E402
from scripts.experiment_sizing import baseline  # noqa: E402

# Every new_ilp / main_ilp row carries ``placements``: one sorted machine-id list per RSM, so later studies
# (scripts/figs/) can re-score the chosen deployment under other strategies or horizons.

CATALOGUE = "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
SCENARIO = "scenario/canonical-central-az-aware@v3"
REGIONS = ("us-east-1", "us-east-2", "us-west-1", "us-west-2")
TRANSFER = "price-transfer/aws-us@2026-10-21"


#: Gurobi relative MIP gap for the fleet ILP solves (main, lattice, tie-break); set per run by --mip-gap
MIP_GAP = 1e-5
SOLVE_LOG: list[dict] = []   # one entry per fleet-ILP Gurobi solve (reset per budget)


def _log_solve(kind: str, sol) -> None:
    SOLVE_LOG.append({"kind": kind, "status": str(sol.status), "s": round(sol.solver_runtime_seconds, 3),
                      "gap": sol.mip_gap})


def nines(a: float) -> float:
    return -math.log10(1 - a) if a < 1 else math.inf


def _markov_worker_init() -> None:
    os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"   # one solve per process


def markov_availability(job) -> float:
    """Steady-state availability of one placement's Raft CTMC (``quality``, e.g. NO_ORPHANS), sparse with the pinned
    normalization; Pardiso when installed (RF5 ~20 s vs ~290 s with SuperLU). Machine faults only: the chain has no
    region/AZ outages and no horizon (steady state), so it only screens candidates; picks get exact MC."""
    from powder.markov_solver import steady_state
    from powder.scenario import QualityLevel, build_markov_model
    cfgs, protocol, strategy, quality = job
    mdl = build_markov_model(list(cfgs), protocol, strategy, QualityLevel[quality])
    try:
        import pypardiso  # noqa: F401
        backend = "scipy" if len(cfgs) <= 3 else "pardiso"
    except ImportError:
        backend = "scipy"
    pi = steady_state(mdl, backend=backend, normalization="pin")
    return float(pi[mdl.live_mask].sum())


class MarkovScreen:
    """Markov screening scores (``--screen markov``) for placements of the given RFs, cached per scale/quality."""

    def __init__(self, by_id, protocol, strategy, rfs, quality: str, procs: int, cache_path: Path | None):
        self.by_id, self.protocol, self.strategy = by_id, protocol, strategy
        self.rfs, self.quality, self.procs, self.cache_path = set(rfs), quality, procs, cache_path
        self.memo: dict[tuple[str, ...], float] = {}
        if cache_path and cache_path.exists():
            self.memo = {tuple(k.split("|")): float(v) for k, v in json.loads(cache_path.read_text()).items()}
        self.seconds = 0.0

    def wants(self, ids) -> bool:
        return len(ids) in self.rfs

    def batch(self, placements) -> None:
        todo = [p for p in dict.fromkeys(tuple(sorted(p)) for p in placements) if self.wants(p) and p not in self.memo]
        if not todo:
            return
        import multiprocessing as mp
        t = time.time()
        with mp.get_context("spawn").Pool(self.procs, initializer=_markov_worker_init) as pool:
            vals = pool.map(markov_availability, [([self.by_id[m].node_config for m in p], self.protocol,
                                                   self.strategy, self.quality) for p in todo],
                            chunksize=max(1, len(todo) // (4 * self.procs)))
        self.memo.update(zip(todo, vals))
        self.seconds += time.time() - t
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps({"|".join(k): v for k, v in self.memo.items()}))


def exact_runs(scale: float) -> int:
    """~3% relative s.e. per placement: more fault events per run need fewer runs."""
    return max(20_000, int(100_000 / math.sqrt(scale)))


def simple_exact_runs(scale: float) -> int:
    """Exact-MC runs per candidate of the default pipeline: 5x :func:`exact_runs` (500k at 1x)."""
    return max(100_000, int(500_000 / math.sqrt(scale)))


def replication_cost(lib, cat, write_gb_per_s: float):
    """``ids -> replication $/h`` of one RSM at ``write_gb_per_s`` per follower (memoized), or None for 0."""
    if write_gb_per_s < 0 or not math.isfinite(write_gb_per_s):
        raise ValueError("--write-gb-per-s must be finite and nonnegative")
    if write_gb_per_s == 0:
        return None
    loc = {m["id"]: (m["region"], m.get("az") or m["region"]) for m in cat["machines"]}
    pricer, memo = traffic_pricer(lib, TRANSFER), {}

    def cost(ids) -> float:
        ids = tuple(sorted(ids))
        if ids not in memo:
            memo[ids] = replication_per_hour(ids, write_gb_per_s, loc, pricer)
        return memo[ids]
    cost.write_gb_per_s, cost.pricer = write_gb_per_s, pricer
    return cost


def min_replication_per_rsm(rsm_cost, rf: int, regions=REGIONS) -> float:
    """Least replication $/h any valid RF-``rf`` placement can incur: over every no-majority region pattern
    and region assignment, members in distinct AZs (same-region pairs pay the inter-AZ price)."""
    best = math.inf
    for pat in F.region_patterns(rf, len(regions)):
        for regs in permutations(regions, len(pat)):
            loc = {f"{g}/{i}": (g, f"{g}-az{i}") for g, n in zip(regs, pat) for i in range(n)}
            q = edge_average_per_gb(tuple(loc), loc, rsm_cost.pricer)
            best = min(best, 3600.0 * rsm_cost.write_gb_per_s * (rf - 1) * q)
    return best


def placements_cost(placements, price: dict, rsm_cost=None, extra=()) -> tuple[float, float]:
    """(machine $/h of the unique machines, summed replication $/h) of one placement per RSM. ``extra``: more
    placements (gate RSMs) whose machines are billed but whose traffic is not (metadata writes are negligible)."""
    machine = sum(price[m] for m in {m for p in [*placements, *extra] for m in p})
    return machine, (sum(rsm_cost(p) for p in placements) if rsm_cost is not None else 0.0)


def _rsm_costs(rsm_cost, pool):
    return None if rsm_cost is None else [rsm_cost(ids) for ids in pool]


@dataclass(frozen=True)
class Gate:
    """A shared RSM every user RSM depends on (TiDB schema metadata, system tables): its outages count only beyond
    ``threshold_s`` (post-threshold tail; TiDB's 45 s schema lease), and the ILP may give it any RF in ``rfs``."""
    name: str
    threshold_s: float
    rfs: tuple[int, ...] = (3, 5, 7)


def parse_gate(spec: str) -> Gate:
    """``NAME:THRESHOLD_S[:RF,RF,...]``, e.g. ``meta:45`` or ``system:45:3,5``."""
    parts = spec.split(":")
    if len(parts) not in (2, 3) or not parts[0]:
        raise ValueError(f"gate spec {spec!r}: expected NAME:THRESHOLD_S[:RF,RF,...]")
    t = float(parts[1])
    rfs = tuple(int(r) for r in parts[2].split(",")) if len(parts) == 3 else (3, 5, 7)
    if not math.isfinite(t) or t < 0 or not rfs or any(r not in (3, 5, 7) for r in rfs):
        raise ValueError(f"gate spec {spec!r}: threshold >= 0 and RFs among 3, 5, 7")
    return Gate(parts[0], t, rfs)


@dataclass
class GateMenu:
    """One gate's candidate placements for a solve, scored by its thresholded exact MC (estimate if unscored)."""
    gate: Gate
    exact: "Exact"
    menu: list
    estimate: object

    def score(self, ids, pessimism: float = 1.0) -> float:
        if ids in self.exact.memo:
            return self.exact.memo[ids]
        return 1.0 - pessimism * (1.0 - self.estimate(ids))

    def candidates(self, price, pessimism: float = 1.0):
        return [PlacementCandidate(f"{self.gate.name}{k}", ids, self.score(ids, pessimism), sum(price[m] for m in ids))
                for k, ids in enumerate(self.menu)]


def gate_menus(gates, pool, extra=(), size: int = 300):
    """Per gate: the ``size`` best placements of an allowed RF in ``pool`` by score, plus ``extra`` (always kept)."""
    out = []
    for g in gates:
        cands = list(dict.fromkeys(p for p in pool if len(p) in g.gate.rfs))
        best = sorted(cands, key=lambda p: -g.score(p))[:size]
        out.append(GateMenu(g.gate, g.exact, list(dict.fromkeys([*best, *(tuple(sorted(p)) for p in extra
                                                                          if len(p) in g.gate.rfs)])), g.estimate))
    return out


def _gate_kwargs(gates, price, warm_gates=(), pessimism: float = 1.0) -> dict:
    if not gates:
        return {}
    return {"gates": [g.candidates(price, pessimism) for g in gates], "gate_warm_start": list(warm_gates)}


def _gate_picks(sol) -> list:
    return [c.machine_ids for c in getattr(sol, "gate_selected", ())]


class Exact:
    """Exact MC of real (scaled) machines, memoized by sorted machine ids. Each call is its own Rust process,
    so :meth:`batch` scores many placements at once on ``threads`` threads (the GIL is released while waiting).

    ``min_batches`` > 1: a placement counts as exactly scored only after that many independent batches of
    ``runs`` (batch b uses seed + b x runs; batch 0 is the original single score). Each time the ILP selects an
    under-sampled placement it gets one more batch, so a lucky first draw regresses toward its mean instead of
    being kept (selection on noise). ``is_beta`` > 1: importance-sampled batches (powder.faults.is_scoring).
    Defaults (1, 1.0) reproduce the original single fixed-seed score exactly.

    ``private`` (ablations sharing one cache): disk entries only save compute. A placement counts as exactly
    scored only once this run asks for it; its disk value is then used instead of re-running the identical
    seeded batch. ``touched`` holds every placement this run scored (its cold-start exact-MC work)."""

    def __init__(self, by_id, protocol, strategy, horizon_s, network, runs, threads, cache_path: Path | None = None,
                 min_batches: int = 1, is_beta: float = 1.0, threshold_s: float | None = None, private: bool = False):
        if threshold_s is not None and is_beta != 1.0:
            raise ValueError("thresholded (gate) scoring is plain MC only")
        self.threshold_s = threshold_s   # gate scoring: 1 - post-threshold tail / horizon
        self.by_id, self.protocol, self.strategy = by_id, protocol, strategy
        self.horizon_s, self.network, self.runs, self.threads = horizon_s, network, runs, threads
        self.cache_path = cache_path
        self.min_batches, self.is_beta = int(min_batches), float(is_beta)
        self.seconds = 0.0
        self.sums: dict[tuple[str, ...], float] = {}
        self.counts: dict[tuple[str, ...], int] = {}
        self.memo: dict[tuple[str, ...], float] = {}
        self.touched: set[tuple[str, ...]] = set()
        self.disk: dict[tuple[str, ...], float] = {}
        if private and (min_batches != 1 or is_beta != 1.0):
            raise ValueError("private caches support plain single-batch scoring only")
        for k, v in (load_cache(cache_path).items() if cache_path else ()):
            ids = tuple(k.split("|"))
            if private:
                self.disk[ids] = float(v)
            elif isinstance(v, dict):
                self.sums[ids], self.counts[ids] = float(v["sum"]), int(v["n"])
                self.memo[ids] = self.sums[ids] / self.counts[ids]
            else:
                self.memo[ids], self.sums[ids], self.counts[ids] = float(v), float(v), 1

    def save(self) -> None:
        if self.cache_path:
            plain = self.min_batches == 1 and self.is_beta == 1.0
            save_cache(self.cache_path, {"|".join(k): (v if plain else {"sum": self.sums[k], "n": self.counts[k]})
                                         for k, v in self.memo.items()})

    def needs(self, ids) -> bool:
        """Not yet exactly scored (fewer than ``min_batches`` batches)."""
        return self.counts.get(tuple(sorted(ids)), 0) < self.min_batches

    def batch(self, placements) -> None:
        """One more batch for every listed placement that still needs one (at least one batch for new ones).

        Each batch is split into run chunks so there are at least ``threads`` Rust jobs even when only a few
        placements need scoring (the engine seeds run i with base_seed + i, so chunking is bit-identical)."""
        t = time.time()
        todo = list(dict.fromkeys(tuple(sorted(p)) for p in placements if self.needs(p)))
        self.touched.update(todo)
        for ids in [i for i in todo if i in self.disk]:
            self._record(ids, self.disk[ids])
        todo = [i for i in todo if i not in self.disk]
        if todo:
            chunks = max(1, min(32, -(-self.threads // len(todo)), self.runs // 5_000))
            jobs = [(ids, j, chunks) for ids in todo for j in range(chunks)]
            with ThreadPoolExecutor(self.threads) as pool:
                parts = list(pool.map(lambda job: (job[0], self._chunk(*job)), jobs))
            for ids in todo:
                got = [x for i, x in parts if i == ids]
                self._record(ids, sum(n * m for n, m in got) / sum(n for n, _ in got))
        self.seconds += time.time() - t

    def _seed(self, ids, batch: int) -> int:
        return int.from_bytes(hashlib.blake2b("|".join(ids).encode(), digest_size=6).digest(), "big") + batch * self.runs

    def _chunk(self, ids, j: int, chunks: int) -> tuple[int, float]:
        """(runs, mean availability) of chunk j of the placement's next batch."""
        size = -(-self.runs // chunks)
        lo, hi = j * size, min(self.runs, (j + 1) * size)
        if hi <= lo:
            return 0, 0.0
        seed = self._seed(ids, self.counts.get(ids, 0)) + lo
        configs = [self.by_id[m].node_config for m in ids]
        if self.is_beta == 1.0:
            s = node_config_batch_sampler(configs, self.protocol, self.strategy, horizon_s=self.horizon_s,
                                          network=self.network, episode_threshold_seconds=self.threshold_s)
            return hi - lo, s(hi - lo, seed).mean
        return hi - lo, is_stats(configs, self.protocol, self.strategy, horizon_s=self.horizon_s, runs=hi - lo,
                                 seed=seed, beta=self.is_beta, network=self.network).availability

    def _record(self, ids, mean: float) -> None:
        self.sums[ids] = self.sums.get(ids, 0.0) + mean
        self.counts[ids] = self.counts.get(ids, 0) + 1
        self.memo[ids] = self.sums[ids] / self.counts[ids]

    def _add_batch(self, ids) -> None:
        self._record(ids, self._chunk(ids, 0, 1)[1])

    def __call__(self, ids) -> float:
        ids = tuple(sorted(ids))
        if ids not in self.memo:
            self.touched.add(ids)
            if ids in self.disk:
                self._record(ids, self.disk[ids])
            else:
                self._add_batch(ids)
        return self.memo[ids]


def validate(placements, by_id, protocol, strategy, horizon_s, network, runs: int, threads: int,
             seed_offset: int = 10**9) -> dict:
    """Independent re-score of a chosen deployment: plain MC on seeds disjoint from every optimizer batch."""
    t = time.time()
    counts = Counter(tuple(sorted(p)) for p in placements)
    chunks = max(1, min(64, -(-threads // len(counts)), runs // 10_000))
    size = -(-runs // chunks)

    def one(job):
        ids, j = job
        lo, hi = j * size, min(runs, (j + 1) * size)
        seed = int.from_bytes(hashlib.blake2b("|".join(ids).encode(), digest_size=6).digest(), "big") + seed_offset + lo
        s = node_config_batch_sampler([by_id[m].node_config for m in ids], protocol, strategy, horizon_s=horizon_s,
                                      network=network)
        b = s(hi - lo, seed)
        return ids, hi - lo, b.mean, b.sample_std

    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(one, [(ids, j) for ids in counts for j in range(chunks)]))
    got, var = {}, 0.0
    total = sum(counts.values())
    for ids, c in counts.items():
        mine = [(n, m, sd) for i, n, m, sd in parts if i == ids]
        n = sum(x[0] for x in mine)
        got[ids] = sum(n_ * m for n_, m, _ in mine) / n
        second = sum(n_ * (sd * sd + m * m) for n_, m, sd in mine) / n      # pooled over chunks
        var += (c / total) ** 2 * max(0.0, second - got[ids] ** 2) / n        # s.e.^2 of the deployment mean
    mean = sum(c * got[p] for p, c in counts.items()) / total
    se = math.sqrt(var)
    return {"mean_availability": mean, "nines": nines(mean), "se": se,
            "nines_ci95": [nines(mean - 1.96 * se), nines(min(mean + 1.96 * se, 1 - 1e-15))],
            "runs_per_placement": runs, "seconds": time.time() - t}


def validate_gate(placement, by_id, protocol, strategy, horizon_s, network, runs: int, threads: int, threshold_s: float,
                  seed_offset: int = 10**9) -> dict:
    """Independent thresholded re-score of one gate placement (1 - post-threshold tail / horizon). The engine
    reports no per-run spread of the tail, so the s.e. comes from >= 16 independent chunks."""
    t = time.time()
    ids = tuple(sorted(placement))
    chunks = max(16, min(64, runs // 10_000))
    size = -(-runs // chunks)
    base = int.from_bytes(hashlib.blake2b("|".join(ids).encode(), digest_size=6).digest(), "big") + seed_offset
    s = node_config_batch_sampler([by_id[m].node_config for m in ids], protocol, strategy, horizon_s=horizon_s,
                                  network=network, episode_threshold_seconds=threshold_s)

    def one(j):
        lo, hi = j * size, min(runs, (j + 1) * size)
        return (hi - lo, s(hi - lo, base + lo).mean) if hi > lo else (0, 0.0)
    with ThreadPoolExecutor(threads) as pool:
        parts = [p for p in pool.map(one, range(chunks)) if p[0]]
    n = sum(c for c, _ in parts)
    mean = sum(c * m for c, m in parts) / n
    var = sum(c * (m - mean) ** 2 for c, m in parts) / n                 # spread of chunk means (equal-ish sizes)
    se = math.sqrt(var / max(1, len(parts) - 1))
    return {"mean_availability": mean, "nines": nines(mean), "se": se, "threshold_s": threshold_s,
            "runs": n, "seconds": time.time() - t}


def compose(user: float, gates) -> float:
    """Availability of a deployment whose every RSM also needs every gate up (independence: a product)."""
    out = user
    for g in gates:
        out *= g
    return out


def compose_validated(user_v: dict, gate_vs: list) -> dict:
    """Validated composite: product of means; s.e. by the delta method over independent estimates."""
    vals = [user_v["mean_availability"], *(g["mean_availability"] for g in gate_vs)]
    ses = [user_v.get("se", 0.0), *(g.get("se", 0.0) for g in gate_vs)]
    mean = compose(vals[0], vals[1:])
    se = math.sqrt(sum((se_i * mean / v) ** 2 for v, se_i in zip(vals, ses) if v > 0))
    return {"mean_availability": mean, "nines": nines(mean), "se": se,
            "nines_ci95": [nines(mean - 1.96 * se), nines(min(mean + 1.96 * se, 1 - 1e-15))],
            "user": user_v, "gates": gate_vs, "runs_per_placement": user_v.get("runs_per_placement")}


def gate_fields(gate_specs, gate_placements, user_mean: float, gate_exacts) -> dict:
    """Row fields of a deployment with gates: per-gate placement and believed availability, and the composite
    as ``mean_availability`` / ``nines`` (the user-RSM mean is kept as ``user_mean_availability``)."""
    gates = [{"name": g.name, "threshold_s": g.threshold_s, "placement": list(p), "availability": ex(p)}
             for g, p, ex in zip(gate_specs, gate_placements, gate_exacts)]
    mean = compose(user_mean, [x["availability"] for x in gates])
    return {"user_mean_availability": user_mean, "user_nines": nines(user_mean), "gates": gates,
            "mean_availability": mean, "nines": nines(mean)}


def summarize(sol, price: dict, exact: Exact, num_rsms: int, rsm_cost=None, gates=None) -> dict:
    """Row of a solution; ``cost_per_hour`` is the total (machines + replication with ``rsm_cost``)."""
    if not sol.selected:
        return {"feasible": False, "status": str(sol.status)}
    used, rf, total = set(), Counter(), 0.0
    for item in sol.selected:
        ids = item.candidate.machine_ids
        if sol.composed_objective is None:
            total += exact(ids) * item.count
        rf[len(ids)] += item.count
        used |= set(ids)
    mean = (sol.single_access_availability if sol.composed_objective is not None else total / num_rsms)
    row = {"feasible": True, "cost_per_hour": sol.total_cost_per_hour if sol.shard_placements else sum(price[m] for m in used),
           "mean_availability": mean, "nines": nines(mean), "rf_counts": dict(sorted(rf.items())),
           "machines_used": len(used), "spot": sum(int(m[1:]) >= 1000 for m in used),
           "placements": ([list(ids) for _, ids in sol.shard_placements] if sol.shard_placements else
                          [list(item.candidate.machine_ids) for item in sol.selected for _ in range(item.count)])}
    gate_pl = _gate_picks(sol)
    if gate_pl:
        if not gates or len(gates) != len(gate_pl):
            raise ValueError("a solution with gate picks needs the gate menus to summarize it")
        row.update(gate_fields([g.gate for g in gates], gate_pl, mean, [g.exact for g in gates]))
        allm = used | {m for p in gate_pl for m in p}
        row.update(cost_per_hour=sum(price[m] for m in allm), machines_used=len(allm),
                   spot=sum(int(m[1:]) >= 1000 for m in allm))
    if rsm_cost is not None and not sol.shard_placements:
        machine, traffic = placements_cost(row["placements"], price, rsm_cost, extra=gate_pl)
        row.update(cost_per_hour=machine + traffic, machine_cost_per_hour=machine, replication_cost_per_hour=traffic)
    if sol.composed_objective is not None:
        row.update(composed_objective=sol.composed_objective,
                   full_availability=sol.full_access_availability,
                   full_nines=nines(sol.full_access_availability),
                   global_availability=sol.global_access_availability,
                   per_shard_access=sol.per_shard_access)
    if sol.shard_placements:
        row.update(shard_ids=[sid for sid, _ in sol.shard_placements],
                   machine_cost_per_hour=sol.machine_cost_per_hour,
                   replication_cost_per_hour=sol.replication_cost_per_hour,
                   migration_usd=sol.migration_usd, gb_moved=sol.gb_moved,
                   replica_moves=sol.replica_moves, replica_removals=sol.replica_removals,
                   horizon_h=sol.horizon_h)
    return row


def summarize_placements(placements, price: dict, exact: Exact, rsm_cost=None) -> dict:
    """A deployment given as one placement per RSM (e.g. a fleet covering)."""
    used = {m for p in placements for m in p}
    mean = sum(exact(p) for p in placements) / len(placements)
    machine, traffic = placements_cost(placements, price, rsm_cost)
    extra = {"machine_cost_per_hour": machine, "replication_cost_per_hour": traffic} if rsm_cost is not None else {}
    return {"feasible": True, "cost_per_hour": machine + traffic, **extra, "mean_availability": mean,
            "nines": nines(mean), "rf_counts": dict(sorted(Counter(len(p) for p in placements).items())),
            "machines_used": len(used), "spot": sum(int(m[1:]) >= 1000 for m in used),
            "placements": [sorted(p) for p in placements]}


def solve_exact(pool, price, exact: Exact, estimate, num_rsms, capacity, budget, *, warm=(), rounds=10,
                time_limit=120.0, threads=1, feat_of=None, seed=0, u_of=None, prefetch=None, max_added=400,
                transition: TransitionProblem | None = None, composed: CandidateTimeline | None = None,
                composed_objective: str = "single", shard_weights=None,
                min_single_access=None, min_full_access=None, rsm_cost=None, gates=None, warm_gates=()):
    """Gurobi ILP on estimated scores (exact where known); selected placements get exact MC; re-solve until
    the selection is all exact. ``gates`` (GateMenu list): shared gate RSMs chosen in the same ILP (one each;
    their picks also need exact, thresholded MC before the selection counts as exact). With ``feat_of``, each solve also adds *consolidation columns*: valid
    placements built only from chosen machines with free slots (fleets.spare_placements), which cost nothing
    extra and let the next solve regroup RSMs onto under-used machines and drop others. At most ``max_added``
    per round (lowest summed downtime score ``u_of``); ``prefetch`` batch-computes their estimates.
    ``rsm_cost`` (ids -> $/h per RSM) puts each placement's running cost in the budget (total $/h).
    Returns (solution, rounds, ILP seconds, MC seconds, consolidation columns added)."""
    if rsm_cost is not None and transition is not None:
        raise ValueError("rsm_cost is the homogeneous-RSM running cost; transition solves price their own traffic")
    if gates and (transition is not None or composed is not None):
        raise ValueError("gate RSMs are supported by the count-based fleet ILP only")
    if composed is not None:
        if transition is None:
            raise ValueError("composed placement scoring needs named shards in transition")
        # The shared-trace masks are already scored. Legacy per-RSM exact MC and
        # its lattice estimator are not valid rescores of the composed objective.
        feat_of = None
    t_ilp = t_mc = 0.0
    pool = list(dict.fromkeys(pool))
    seen = set(pool)
    rng = random.Random(seed)
    added_total = 0
    last_added: set = set()
    sol = None
    for r in range(rounds):
        cands = [PlacementCandidate(f"c{i}", ids,
                                    0.0 if composed is not None else exact.memo.get(ids, estimate(ids)),
                                    sum(price[m] for m in ids))
                 for i, ids in enumerate(pool)]
        if transition is None:
            sol = solve_unique_cost_gurobi(cands, price, capacity=capacity, num_rsms=num_rsms, budget=budget,
                                           warm_start=warm, time_limit=time_limit, threads=threads,
                                           rsm_cost=_rsm_costs(rsm_cost, pool), mip_gap=MIP_GAP,
                                           **_gate_kwargs(gates, price, warm_gates))
            _log_solve("max_availability", sol)
        else:
            if len(transition.shards) != num_rsms:
                raise ValueError("transition shard count must equal num_rsms")
            sol = solve_transition_gurobi(cands, price, capacity=capacity, budget=budget,
                                          transition=transition, warm_start=warm,
                                          time_limit=time_limit, threads=threads,
                                          composed=composed, composed_objective=composed_objective,
                                          shard_weights=shard_weights, min_single_access=min_single_access,
                                          min_full_access=min_full_access)
        t_ilp += sol.solver_runtime_seconds
        missing = ([] if composed is not None else
                   [it.candidate.machine_ids for it in sol.selected if exact.needs(it.candidate.machine_ids)])
        gate_missing = [(g, p) for g, p in zip(gates or (), _gate_picks(sol)) if g.exact.needs(p)]
        added = []
        chosen = {it.candidate.machine_ids for it in sol.selected}
        if last_added and not (last_added & chosen):
            feat_of = None  # the last consolidation columns were not used: stop generating more
        if feat_of is not None and sol.selected:
            used = Counter(m for it in sol.selected for m in it.candidate.machine_ids for _ in range(it.count))
            added = [p for p in F.spare_placements({m: capacity - n for m, n in used.items()}, feat_of, rng)
                     if p not in seen]
            if u_of is not None and len(added) > max_added:
                added = sorted(added, key=lambda p: sum(u_of[m] for m in p))[:max_added]
            if prefetch is not None and added:
                prefetch(added)
            pool += added
            seen.update(added)
            added_total += len(added)
            last_added = set(added)
        if not missing and not added and not gate_missing:
            return sol, r + 1, t_ilp, t_mc, added_total
        if missing or gate_missing:
            t = time.time()
            if missing:
                exact.batch(missing)
            for g, p in gate_missing:
                g.exact.batch([p])
            t_mc += time.time() - t
        warm_gates = _gate_picks(sol) or warm_gates
        warm = ([ids for _, ids in sol.shard_placements] if transition is not None else
                [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)])
    return sol, rounds, t_ilp, t_mc, added_total


def cost_tiebreak(pool, final_placements, price, exact: Exact, estimate, num_rsms, capacity, budget, *,
                  tolerance_nines: float, rounds=15, time_limit=120.0, threads=1, pessimism=1.5,
                  transition: TransitionProblem | None = None, composed: CandidateTimeline | None = None,
                  composed_objective: str = "single", shard_weights=None, rsm_cost=None, cap_ppm=None,
                  gates=None, final_gates=()):
    """Cheapest deployment within ``tolerance_nines`` of the best one found (``final_placements``, all exact):
    minimize the price of the active machines subject to summed unavailability <= 10**tolerance x the best
    deployment's (with ``rsm_cost``, the total of machines + running cost). Unscored placements enter with ``pessimism`` x their estimated unavailability (table
    estimates of cheap placements run optimistic); picks get exact MC and the model re-solves. Only a round
    whose picks are all exact *and* within the cap counts; the cheapest such round is returned, or None.
    ``cap_ppm`` (summed unavailability x 1e6) replaces the relative cap by an absolute one (min cost at a target
    availability); ``final_placements`` is then only the warm start and should meet it. With ``gates`` (and the
    best deployment's ``final_gates``), gate unavailability counts ``num_rsms`` times in the cap, as in the ILP.
    Returns (solution or None, rounds, ILP seconds, MC seconds)."""
    final = [tuple(sorted(p)) for p in final_placements]
    if composed is not None:
        if transition is None or len(final) != len(transition.shards):
            raise ValueError("composed cost tie-break needs one named placement per shard")
        dep = {shard.shard_id: p for shard, p in zip(transition.shards, final)}
        base = composed.compose(dep, shard_weights)
        target = base.single_access if composed_objective == "single" else base.full_access
        floor = max(0.0, 1 - (1 - target) * 10 ** tolerance_nines)
        menu = list(dict.fromkeys([*pool, *final]))
        cands = [PlacementCandidate(f"c{i}", ids, 0.0, sum(price[m] for m in ids))
                 for i, ids in enumerate(menu)]
        sol = solve_transition_gurobi(
            cands, price, capacity=capacity, budget=budget, transition=transition,
            warm_start=final, time_limit=time_limit, threads=threads, minimize_cost=True,
            composed=composed, composed_objective=composed_objective, shard_weights=shard_weights,
            **({"min_single_access": floor} if composed_objective == "single" else
               {"min_full_access": floor}))
        return (sol if sol.selected else None), 1, sol.solver_runtime_seconds, 0.0
    final_gates = [tuple(sorted(p)) for p in final_gates]
    if gates and len(final_gates) != len(gates):
        raise ValueError("cost tie-break with gates needs one final placement per gate")
    gate_u = sum(num_rsms * GI.loss(g.exact(p)) for g, p in zip(gates or (), final_gates))
    cap = ((sum(GI.loss(exact(p)) for p in final) + gate_u) * 1e6 * 10 ** tolerance_nines if cap_ppm is None
           else float(cap_ppm))
    pool = list(dict.fromkeys([*pool, *final]))
    if gates:   # the best deployment's gate placements must be columns for the warm start
        gates = [GateMenu(g.gate, g.exact, list(dict.fromkeys([*g.menu, p])), g.estimate)
                 for g, p in zip(gates, final_gates)]
    warm, t_ilp, t_mc = final, 0.0, 0.0
    warm_g = final_gates
    best = None

    def score(ids):
        if ids in exact.memo:
            return exact.memo[ids]
        return 1.0 - pessimism * (1.0 - estimate(ids))

    def verified(sol):
        picks = [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)]
        gp_ = list(zip(gates or (), _gate_picks(sol)))
        if not all(not exact.needs(p) for p in picks) or any(g.exact.needs(p) for g, p in gp_):
            return False
        u = sum(GI.loss(exact.memo[p]) for p in picks) + sum(num_rsms * GI.loss(g.exact.memo[p]) for g, p in gp_)
        return u * 1e6 <= cap * (1 + 1e-9)

    r = 0
    for r in range(rounds):
        cands = [PlacementCandidate(f"c{i}", ids, score(ids), sum(price[m] for m in ids))
                 for i, ids in enumerate(pool)]
        if transition is None:
            sol = solve_unique_cost_gurobi(cands, price, capacity=capacity, num_rsms=num_rsms, budget=budget,
                                           warm_start=warm, time_limit=time_limit, threads=threads,
                                           minimize_cost=True, max_unavailability_ppm=cap,
                                           rsm_cost=_rsm_costs(rsm_cost, pool), mip_gap=MIP_GAP,
                                           **_gate_kwargs(gates, price, warm_g, pessimism))
            _log_solve("min_cost", sol)
        else:
            if len(transition.shards) != num_rsms:
                raise ValueError("transition shard count must equal num_rsms")
            sol = solve_transition_gurobi(cands, price, capacity=capacity, budget=budget, transition=transition,
                                          warm_start=warm, time_limit=time_limit, threads=threads,
                                          minimize_cost=True, max_unavailability_ppm=cap)
        t_ilp += sol.solver_runtime_seconds
        if not sol.selected:
            break
        missing = [it.candidate.machine_ids for it in sol.selected if exact.needs(it.candidate.machine_ids)]
        gate_missing = [(g, p) for g, p in zip(gates or (), _gate_picks(sol)) if g.exact.needs(p)]
        if missing or gate_missing:
            t = time.time()
            if missing:
                exact.batch(missing)
            for g, p in gate_missing:
                g.exact.batch([p])
            t_mc += time.time() - t
        if verified(sol) and (best is None or sol.total_cost_per_hour < best.total_cost_per_hour):
            best = sol
        if not missing and not gate_missing:
            break
        warm_g = _gate_picks(sol) or warm_g
        warm = ([ids for _, ids in sol.shard_placements] if transition is not None else
                [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)])
    return best, r + 1, t_ilp, t_mc


def lattice_ascent(sol, pool_feats, u_of, exact: Exact, price, num_rsms, capacity, budget, *, threads, seed,
                   transition: TransitionProblem | None = None, composed: CandidateTimeline | None = None,
                   rounds: int = 10, rsm_cost=None, gates=None):
    """Move the chosen deployment up its dominance lattices: each selected placement's lattice slice
    (fleets.lattice_slice) is estimated from its exact base and exact top (fleets.lattice_estimate), a small
    Gurobi ILP over these columns picks one deployment under capacity and budget, and every pick gets exact MC
    until the picks are all exact."""
    if composed is not None:
        # An unscored lattice neighbor has no shared-trajectory success mask.
        # Leave the exact candidate-menu solution intact until those masks exist.
        return sol, 0, 0.0, 0.0, 0
    rng = random.Random(seed)
    feat = {f.machine_id: f for f in pool_feats}
    lattices = {}
    for it in sol.selected:
        base = it.candidate.machine_ids
        if base not in lattices:
            lattices[base] = F.lattice_slice(base, pool_feats, u_of, rng)
    exact.batch([*lattices, *(tuple(sorted(top)) for _, top in lattices.values())])
    owner = {}
    for base, (elems, top) in lattices.items():
        for pl in elems:
            owner.setdefault(pl, base)

    def estimate(pl):
        best = 0.0
        for base, (elems, top) in lattices.items():
            if pl in elems:
                known = [(sl, exact.memo[p]) for p, sl in elems.items() if p in exact.memo]
                best = max(best, F.lattice_estimate(elems[pl], base, top, exact.memo[base],
                                                    exact.memo[tuple(sorted(top))], u_of, feat, known))
        return best

    pool = list(dict.fromkeys(pl for elems, _ in lattices.values() for pl in elems))
    warm = ([ids for _, ids in sol.shard_placements] if transition is not None else
            [it.candidate.machine_ids for it in sol.selected for _ in range(it.count)])
    picks = _gate_picks(sol)
    if gates:   # gate choices stay open, over their menus plus the current picks
        gates = [GateMenu(g.gate, g.exact, list(dict.fromkeys([*g.menu, p])), g.estimate) for g, p in zip(gates, picks)]
    sol, n_rounds, t_ilp, t_mc, _ = solve_exact(pool, price, exact, estimate, num_rsms, capacity, budget, warm=warm,
                                                threads=threads, transition=transition, rounds=rounds,
                                                rsm_cost=rsm_cost, gates=gates, warm_gates=picks)
    return sol, n_rounds, t_ilp, t_mc, len(pool)


def carry_forward(new_rows: dict) -> None:
    """A deployment that fits a smaller budget fits every larger one: report the best at or below each budget
    (keys are budget fractions)."""
    best = None
    for f in sorted(new_rows, key=float):
        r = new_rows[f]
        if best is not None and best["feasible"] and (not r["feasible"]
                                                     or best["mean_availability"] > r["mean_availability"]):
            new_rows[f] = {**{k: v for k, v in best.items() if k != "from"},
                           "source": f"carried from the {float(best['from']):.0%} budget",
                           "candidates": r.get("candidates"), "rounds": r.get("rounds")}
        elif r["feasible"]:
            best = {**r, "from": f}


def filter_tier(cat: dict, tier: str) -> dict:
    """The catalogue restricted to one machine tier ("ondemand" / "spot"); "all" returns it unchanged."""
    if tier == "all":
        return cat
    out = {**cat, "machines": [m for m in cat["machines"] if m.get("tier") == tier]}
    if not out["machines"]:
        raise ValueError(f"no catalogue machines of tier {tier!r}")
    return out


def skip_near(fracs, anchors, rel: float) -> list:
    """Grid fractions not within ``rel`` (relative) of any anchor fraction; the anchors themselves are kept."""
    return [f for f in fracs if all(abs(f - g) > rel * g for g in anchors)]


def anchor_budgets(solved, target: float):
    """(B_hi, B_lo) keys for a min-cost search: B_hi = the cheapest solved budget whose deployment's believed mean
    availability meets ``target``; B_lo = the next solved budget below it (None if B_hi is the cheapest).
    ``solved``: (budget $/h, key, mean availability or None if infeasible). (None, None) if no budget meets it."""
    rows = sorted(solved, key=lambda r: r[0])
    for i, (_, key, avail) in enumerate(rows):
        if avail is not None and avail >= target:
            return key, (rows[i - 1][1] if i else None)
    return None, None


def validation_runs(a: argparse.Namespace, k: float) -> int:
    """Validation runs per placement: fixed, or (``--validate-runs-scaled``) scaled like the exact batches."""
    if not a.validate_runs_scaled:
        return a.validate_runs
    return int(round(a.validate_runs * exact_runs(k) / exact_runs(1)))


def cpu_s() -> float:
    """User+sys CPU of this process (all threads) plus its reaped children (Rust MC, solvers)."""
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


#: transient (re)placement time used by the ``downtime`` machine score: the strategy's failure timeout
REPLACE_S = 600.0


def run_one(a: argparse.Namespace, k: float, price_model: str) -> dict:
    t0, c0 = time.time(), cpu_s()
    simple = not getattr(a, "full_pipeline", True)
    global MIP_GAP   # run_one runs in a worker process
    MIP_GAP = float(a.mip_gap)
    GI.LOSS = a.objective
    lib = FaultLibrary.load()
    cat = C.load(ROOT / CATALOGUE)
    cat = filter_tier(cat, a.tier)   # e.g. on-demand only: every stage (baselines, candidates, ILPs) sees that tier
    protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    strategy = NodeReplacementStrategy(failure_timeout=600.0, default_node_config=None)
    network = scenario_network_config(lib, SCENARIO).as_network_config(engine=True)
    horizon_s = cat["horizon_h"] * 3600.0
    log = lambda msg: print(f"[x{k:g} {price_model} {time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731

    # old random-menu ILP: candidates, unrestricted cost (sets the budget grid)
    rsm_cost = replication_cost(lib, cat, a.write_gb_per_s)
    if rsm_cost is not None and a.compare_highs:
        raise ValueError("--compare-highs times the machine-only model; drop it with --write-gb-per-s")
    old = solve_catalogue_placement(lib, cat, protocol, strategy, num_rsms=a.num_rsms, replica_counts=(3, 5),
                                    capacity=a.capacity, price=price_model, random_samples_per_size=400,
                                    scenario_id=SCENARIO, scoring="markov", rescore_exact=False, rate_scale=k,
                                    solver=a.lp_solver, threads=a.gurobi_threads)
    machines = old["machines"]
    by_id = {m.machine_id: m for m in machines}
    price = {m.machine_id: m.node_config.cost_per_hour for m in machines}
    tag = f"x{k:g}-{price_model}"
    mode = "" if (a.min_batches == 1 and a.is_beta == 1.0) else f"-b{a.min_batches}-is{a.is_beta:g}"
    n_exact = a.exact_runs or (simple_exact_runs(k) if simple else exact_runs(k))
    if n_exact != exact_runs(k):   # a different run count is a different score: its own cache file
        mode += f"-r{n_exact}"
    exact = Exact(by_id, protocol, strategy, horizon_s, network, n_exact, a.mc_threads,
                  cache_path=Path(a.cache_dir) / f"exact-x{k:g}{mode}.json",
                  min_batches=a.min_batches, is_beta=a.is_beta, private=a.private_exact)
    screen = None
    if getattr(a, "screen", "mc") == "markov":
        if not simple:
            raise ValueError("--screen markov is implemented for the default (simplified) pipeline only")
        screen = MarkovScreen(by_id, protocol, strategy, a.markov_rfs, a.markov_quality, a.mc_threads,
                              Path(a.cache_dir) / f"markov-x{k:g}-{a.markov_quality}.json")
    gate_specs = [parse_gate(g) for g in a.gate]
    gate_exact = {}   # one thresholded scorer per threshold (gates with equal T share scores)
    for g in gate_specs:
        if g.threshold_s not in gate_exact:
            gate_exact[g.threshold_s] = Exact(by_id, protocol, strategy, horizon_s, network, exact_runs(k), a.mc_threads,
                                              cache_path=Path(a.cache_dir) / f"exact-x{k:g}{mode}-T{g.threshold_s:g}.json",
                                              min_batches=a.min_batches, threshold_s=g.threshold_s)
    free_cost = old["solution"].total_cost_per_hour
    if rsm_cost is not None:  # unrestricted: the bill does not change the choice, only the budget grid
        free_cost += sum(rsm_cost(it.candidate.machine_ids) * it.count for it in old["solution"].selected)
    fracs = list(a.budget_fractions)
    if a.budgets_usd:   # absolute $/h budgets, expressed as fractions of the reference so the rest is unchanged
        fracs = [usd / free_cost for usd in a.budgets_usd]
    budgets = [f * free_cost for f in fracs]

    # clusters + centroid table + downtime score u
    feats = F.features(machines)
    labels, cent = F.kmeans_log(feats, k=a.clusters, seed=0)
    med = F.medoids(feats, labels, cent)
    table = CentroidTable([machines[i].node_config for i in med], {f.machine_id: int(l) for f, l in zip(feats, labels)},
                          REGIONS, {f.machine_id: f.region for f in feats}, protocol, strategy,
                          horizon_s=horizon_s, network=network, runs=max(2_000, exact_runs(k) // 5),
                          cache_path=Path(a.cache_dir) / f"table-x{k:g}.json")
    if a.u_score == "table":
        with ThreadPoolExecutor(a.mc_threads) as tp:
            u_c = [1 - x for x in tp.map(lambda j: table.availability([j, j, j], (1, 1, 1)), range(len(cent)))]
        lam = np.array([f.lam_t + f.lam_p for f in feats])
        u = np.array([u_c[l] * lam[i] / lam[med[l]] for i, l in enumerate(labels)])
    else:  # "downtime": the machine's own expected down fraction (no clusters, no MC)
        u = np.array([(f.lam_t * f.recovery_s + f.lam_p * REPLACE_S) / 3600.0 for f in feats])
    u_of = {f.machine_id: float(x) for f, x in zip(feats, u)}
    # gate templates; unscored gate placements use the table's plain availability (all downtime counts, so it
    # never overstates a thresholded gate)
    gate_tpl = [GateMenu(g, gate_exact[g.threshold_s], [], table.score) for g in gate_specs]
    log(f"clusters + table seeds done; budgets {[round(b, 2) for b in budgets]}"
        + (f"; gates {[f'{g.name} T={g.threshold_s:g}s RF{g.rfs}' for g in gate_specs]}" if gate_specs else ""))

    # baselines (exact MC) -- also offered to the new ILP as columns
    base_pl, baselines, base_raw = [], {}, {}
    dummy = lambda ms: type("S", (), {"availability": 0.0})()  # noqa: E731
    for rf in (3, 5, 7):
        for policy, cheap in (("blind", False), ("cheap", True)):
            b = baseline(machines, a.num_rsms, rf, a.capacity, cheap=cheap, seed=0, scorer=dummy)
            base_raw[f"rf{rf}-{policy}"] = (b["cost_per_hour"], [tuple(sorted(p)) for p in b["placements"]])
            base_pl += base_raw[f"rf{rf}-{policy}"][1]
    exact.batch(base_pl)
    for name, (cost, pls) in base_raw.items():
        mean = sum(exact(p) for p in pls) / a.num_rsms
        baselines[name] = {"cost_per_hour": cost, "mean_availability": mean, "nines": nines(mean),
                           "placements": [list(p) for p in pls]}
        if rsm_cost is not None:
            traffic = sum(rsm_cost(p) for p in pls)
            baselines[name].update(cost_per_hour=cost + traffic, machine_cost_per_hour=cost,
                                   replication_cost_per_hour=traffic)
        if gate_specs:   # the baseline's policy places its gates too: its own first placements, one per gate
            gpl = [pls[i % len(pls)] for i in range(len(gate_specs))]
            for g, p in zip(gate_tpl, gpl):
                g.exact.batch([p])
            baselines[name].update(gate_fields(gate_specs, gpl, mean, [g.exact for g in gate_tpl]))
    exact.save()
    for ex in gate_exact.values():
        ex.save()
    vruns = validation_runs(a, k)
    vmemo = {}

    def validate_row(r) -> dict:
        """Independent re-score of a row's deployment (user RSMs, and each gate thresholded), memoized."""
        dep = (tuple(sorted(tuple(sorted(p)) for p in r["placements"])),
               tuple((g["threshold_s"], tuple(sorted(g["placement"]))) for g in r.get("gates", ())))
        if dep not in vmemo:
            user = validate(r["placements"], by_id, protocol, strategy, horizon_s, network, vruns, a.mc_threads)
            if r.get("gates"):
                gv = [{**validate_gate(g["placement"], by_id, protocol, strategy, horizon_s, network, vruns,
                                       a.mc_threads, g["threshold_s"]), "name": g["name"]} for g in r["gates"]]
                vmemo[dep] = compose_validated(user, gv)
            else:
                vmemo[dep] = user
            if a.joint_runs:   # final estimator: every RSM on shared fault timelines, gates past their lease
                gates = [(g["name"], g["threshold_s"], g["placement"]) for g in r.get("gates", ())]
                j = joint_availability(r["placements"], gates, by_id, protocol, strategy, horizon_s, network,
                                       runs=a.joint_runs, threads=a.mc_threads)
                j.pop("per_user_joint_availability")
                vmemo[dep] = {**vmemo[dep], "joint": j}
        return vmemo[dep]

    if a.validate_baselines and vruns:
        for name, b in baselines.items():
            b["validated"] = validate_row(b)
            log(f"baseline {name}: believed {b['nines']:.3f} -> validated {b['validated']['nines']:.3f} nines")
    matched, anchor_key = {}, {}
    if a.cheapest_budgets:  # extra budgets at the cheapest-first baselines' costs
        for rf in (3, 5, 7):
            f = baselines[f"rf{rf}-cheap"]["cost_per_hour"] / free_cost
            matched[f"{f:g}"] = f"rf{rf}-cheap"
            fracs.append(f)
        budgets = [f * free_cost for f in fracs]
    if a.baseline_budgets:  # one budget at every baseline's cost (anchors), grid fractions near them dropped
        anchor_f = {name: b["cost_per_hour"] / free_cost for name, b in baselines.items()}
        fracs = skip_near(fracs, list(anchor_f.values()), a.skip_near)
        keys = {f"{f:g}" for f in fracs}
        for name, f in anchor_f.items():
            anchor_key[name] = f"{f:g}"
            matched.setdefault(f"{f:g}", name)
            if f"{f:g}" not in keys:
                keys.add(f"{f:g}")
                fracs.append(f)
        budgets = [f * free_cost for f in fracs]
    log("baselines scored")
    cpu_setup = cpu_s() - c0

    # old ILP at each budget, exact-rescored
    if rsm_cost is None and a.lp_solver == "highs":
        old_sols = {f"{f:g}": solve_candidate_ilp(old["candidates"], machines, PlacementSolverConfig(
            num_rsms=a.num_rsms, objective="sum_availability", budget_per_hour=None if f >= 1 else b,
            unique_machine_cost=True)) for f, b in zip(fracs, budgets)}
    else:  # the same model (unique machine billing) on Gurobi, with replication in the budget
        old_sols = {f"{f:g}": solve_unique_cost_gurobi(
            old["candidates"], price, capacity=a.capacity, num_rsms=a.num_rsms, budget=None if f >= 1 else b,
            threads=a.gurobi_threads, rsm_cost=_rsm_costs(rsm_cost, [c.machine_ids for c in old["candidates"]]))
            for f, b in zip(fracs, budgets)}
    exact.batch(it.candidate.machine_ids for sol in old_sols.values() for it in sol.selected)
    old_rows = {f: summarize(sol, price, exact, a.num_rsms, rsm_cost) for f, sol in old_sols.items()}
    if gate_specs:   # the random-menu ILP is a reference without gates; its rows are user-RSM availability only
        for r in old_rows.values():
            r["gates_not_modeled"] = True
    exact.save()
    if vruns and a.validate_variants:   # the random-menu ILP (ablation arm OLD), independently re-scored
        for r in old_rows.values():
            if r.get("feasible"):
                r["validated"] = validate_row(r)
    log("old ILP rescored")
    cpu_old = cpu_s() - c0 - cpu_setup
    touched0 = set(exact.touched)   # baselines + random-menu ILP: not part of the new pipeline's work

    # new candidates: fleets per budget, packing passes, dominance
    feat_of = {f.machine_id: f for f in feats}

    def fleet_raw(job):
        """Covering + randomized passes on the per-machine score (own RNG, so results are reproducible)."""
        seed, fl = job
        rng = random.Random(seed + 100_000 * a.seed)
        ff = [feat_of[m] for m in sorted(fl)]
        cover, rand, full = set(), set(), []
        rfs = [r for r in (3, 5, 7) if F.pack_pass(ff, r, 1, a.capacity, u_of, rng)]
        if not rfs:  # e.g. a small knapsack spanning < 3 regions: no valid placement at all
            return ff, set(), set(), []
        mix = F.balanced_mix(a.num_rsms, a.capacity * len(ff), rfs)
        for r, n_pass in F.split_passes(mix, a.passes).items():
            c = F.pack_pass(ff, r, a.num_rsms, a.capacity, u_of, rng)
            cover.update(c)
            if len(c) == a.num_rsms:
                full.append(c)          # a complete deployment inside the fleet: the ILP fallback
            for _ in range(0 if a.no_random_passes else n_pass):
                rand.update(F.pack_pass(ff, r, a.num_rsms, a.capacity, u_of, rng, noise=0.5, near=0.1))
        return ff, cover, rand, full

    def table_batch(placements) -> None:
        """Every centroid key the placements (and their one-swap neighbours) need, computed in parallel."""
        keys = {}
        for ids in placements:
            cids, pat = [table.labels[m] for m in ids], table.pattern_of(ids)
            keys.setdefault(CentroidTable.key(cids, pat), (cids, pat))
        todo = [v for k, v in keys.items() if k not in table.memo]
        with ThreadPoolExecutor(a.mc_threads) as tp:
            list(tp.map(lambda kv: table.availability(*kv), todo))

    # Fleets are machine-only knapsacks. With replication, each RF's fleets get the budget net of the least
    # traffic N RSMs of that RF can incur (an upper bound on what machines can cost); the ILP enforces the total.
    traffic_floor = ({r: a.num_rsms * min_replication_per_rsm(rsm_cost, r) for r in (3, 5, 7)}
                     if rsm_cost is not None else {})
    if traffic_floor:
        log("least replication $/h per RF: " + ", ".join(f"RF{r} ${t:.2f}" for r, t in traffic_floor.items()))
    new_rows, fleet_counts, pools, gate_menus_by = {}, [], {}, {}
    for bi, (f, b) in enumerate(zip(fracs, budgets)):
        t_budget, c_budget = time.time(), cpu_s()
        SOLVE_LOG.clear()
        machine_budgets = sorted({b - t for t in traffic_floor.values() if b > t} if traffic_floor else {b})
        fleets = list(dict.fromkeys(fl for mb in machine_budgets for fl in F.fleets_for_budget(
            feats, u, mb, num_rsms=a.num_rsms, capacity=a.capacity, sizes=a.fleet_sizes,
            repeats=a.fleet_repeats, alpha=a.alpha, single=a.single_fleet, solver=a.lp_solver)))
        fleet_counts.append(len(fleets))
        raw = [fleet_raw((1000 * bi + i, fl)) for i, fl in enumerate(fleets)]
        # improvement swaps step by step over all placements, each step's table entries in one parallel batch
        items = [(p, ff) for ff, _, rand, _ in raw for p in sorted(rand)]
        if a.no_improve or simple:
            placements: set = {p for p, _ in items}
        else:
            placements = set(F.improve_many(items, table.score, prefetch=table_batch))
        for ff, cover, rand, _ in raw:
            placements |= cover
        log(f"budget ${b:.2f}: {len(fleets)} fleets, {len(placements)} placements, table {len(table.memo)}")
        # this budget's fleets + the baselines; Gurobi starts from the best full covering
        pool = list(dict.fromkeys([*placements, *base_pl]))
        pools[f"{f:g}"] = pool
        if simple and screen is not None:   # Markov for the screened RFs, exact MC for the rest; picks get MC
            mk = [p for p in pool if screen.wants(p) and p not in exact.memo]
            screen.batch(mk)
            exact.batch([p for p in pool if p not in screen.memo])
            times_screen = {"markov_scored": len(mk), "markov_s": screen.seconds}
            log(f"screen: {len(mk)} Markov ({a.markov_quality}, RF {sorted(screen.rfs)}), "
                f"{len(pool) - len(mk)} exact MC")

            def estimate(ids, _p=a.markov_pessimism):   # main ILP: Markov unavailability x pessimism
                ids = tuple(sorted(ids))
                if ids in exact.memo or ids not in screen.memo:
                    return exact(ids)
                return 1.0 - _p * (1.0 - screen.memo[ids])

            def raw_estimate(ids):   # cost tie-break applies its own pessimism to unscored placements
                ids = tuple(sorted(ids))
                return exact(ids) if (ids in exact.memo or ids not in screen.memo) else screen.memo[ids]
        elif simple:   # exact MC on every candidate; no table estimates anywhere
            exact.batch(pool)
            estimate = raw_estimate = exact
            times_screen = {}
        else:
            table_batch(pool)  # every candidate's estimate up front, in parallel, before the ILP reads them
            table.save()
            estimate = raw_estimate = table.score
            times_screen = {}
        gm = gate_menus(gate_tpl, pool, size=a.gate_candidates) if gate_specs else None
        gate_menus_by[f"{f:g}"] = gm
        row_f, rounds, times = {"feasible": False}, 0, {}
        covers = [c for *_, full in raw for c in full]
        if fleets:
            best_cover = max(covers, key=lambda c: sum(map(estimate, c))) if covers else []
            if a.compare_highs:
                cands = [PlacementCandidate(f"c{i}", ids, exact.memo.get(ids, table.score(ids)),
                                            sum(price[m] for m in ids)) for i, ids in enumerate(pool)]
                t = time.time()
                hs = solve_candidate_ilp(cands, machines, PlacementSolverConfig(
                    num_rsms=a.num_rsms, objective="sum_availability", budget_per_hour=b, unique_machine_cost=True,
                    time_limit_seconds=300))
                gs = solve_unique_cost_gurobi(cands, price, capacity=a.capacity, num_rsms=a.num_rsms, budget=b,
                                              warm_start=best_cover, threads=a.gurobi_threads)
                times["highs_first_solve_s"] = time.time() - t - gs.solver_runtime_seconds
                times["gurobi_first_solve_s"] = gs.solver_runtime_seconds
                log(f"first solve on {len(pool)} candidates: HiGHS {times['highs_first_solve_s']:.1f}s "
                    f"({'incumbent' if hs.selected else 'no incumbent'}), Gurobi {gs.solver_runtime_seconds:.1f}s "
                    f"({gs.status})")
            sol, rounds, t_ilp, t_mc, consolidated = solve_exact(
                pool, price, exact, estimate, a.num_rsms, a.capacity, b, warm=best_cover, threads=a.gurobi_threads,
                feat_of=feat_of if (a.consolidate and not simple) else None, seed=bi + 1000 * a.seed, u_of=u_of,
                prefetch=table_batch, rounds=a.rounds, rsm_cost=rsm_cost, gates=gm)
            main = summarize(sol, price, exact, a.num_rsms, rsm_cost, gm)
            if a.no_lattice or simple:
                asc, a_rounds, a_ilp, a_mc, a_pool = sol, 0, 0.0, 0.0, 0
            else:
                asc, a_rounds, a_ilp, a_mc, a_pool = lattice_ascent(
                    sol, [feat_of[m] for m in {m for ids in pool for m in ids}], u_of, exact, price, a.num_rsms,
                    a.capacity, b, threads=a.gurobi_threads, seed=bi + 1000 * a.seed, rounds=a.rounds,
                    rsm_cost=rsm_cost, gates=gm)
            row_f = summarize(asc, price, exact, a.num_rsms, rsm_cost, gm)
            if not row_f["feasible"] or (main["feasible"] and main["mean_availability"] > row_f["mean_availability"]):
                row_f = {**main, "source": "main ILP (lattice ascent found nothing better)"}
            row_f["main_ilp"] = main
            if a.tiebreak_nines > 0 and row_f["feasible"]:
                tb, tb_rounds, tb_ilp, tb_mc = cost_tiebreak(
                    pool, row_f["placements"], price, exact, raw_estimate, a.num_rsms, a.capacity, b,
                    tolerance_nines=a.tiebreak_nines, threads=a.gurobi_threads, rsm_cost=rsm_cost,
                    gates=gm, final_gates=[g["placement"] for g in row_f.get("gates", ())])
                tbs = summarize(tb, price, exact, a.num_rsms, rsm_cost, gm) if tb is not None else {"feasible": False}
                if (tbs["feasible"] and tbs["cost_per_hour"] < row_f["cost_per_hour"] - 1e-9
                        and tbs["nines"] >= row_f["nines"] - a.tiebreak_nines - 1e-9):
                    best_avail = {k: v for k, v in row_f.items() if k != "main_ilp"}
                    row_f = {**tbs, "main_ilp": main, "max_availability": best_avail,
                             "source": f"cost tie-break within {a.tiebreak_nines:g} nines of the best"}
                times.update({"tiebreak_rounds": tb_rounds, "tiebreak_ilp_s": tb_ilp, "tiebreak_mc_s": tb_mc})
                log(f"cost tie-break: ${row_f.get('max_availability', row_f)['cost_per_hour']:.2f} -> "
                    f"${row_f['cost_per_hour']:.2f}/h at {row_f['nines']:.3f} nines ({tb_rounds} rounds)")
            times.update({"main_rounds": rounds, "main_ilp_s": t_ilp, "main_mc_s": t_mc,
                          "consolidation_columns": consolidated, "ascent_rounds": a_rounds,
                          "ascent_ilp_s": a_ilp, "ascent_mc_s": a_mc, "ascent_columns": a_pool})
            log(f"main ILP {main.get('nines', float('nan')):.3f} ({rounds} rounds, ILP {t_ilp:.0f}s, MC {t_mc:.0f}s, "
                f"+{consolidated} consolidation columns) -> lattice "
                f"{row_f.get('max_availability', row_f).get('nines', float('nan')):.3f} ({a_rounds} rounds on {a_pool} columns, ILP {a_ilp:.0f}s, MC {a_mc:.0f}s)")
        times["budget_wall_s"] = time.time() - t_budget          # optimization only (excludes validation)
        times["budget_cpu_s"] = cpu_s() - c_budget
        times["gurobi_solves"] = list(SOLVE_LOG)
        if vruns and not a.min_cost_anchors and row_f.get("feasible"):  # anchors: validated after carry-forward
            row_f["validated"] = validate_row(row_f)
            if a.validate_variants:   # the deployments before the tie-break and before lattice ascent
                for key in ("max_availability", "main_ilp"):
                    if row_f.get(key, {}).get("feasible"):
                        row_f[key]["validated"] = validate_row(row_f[key])
            times["validate_s"] = row_f["validated"]["seconds"]
            log(f"validated {f:.0%}: believed {row_f['nines']:.3f} -> independent {row_f['validated']['nines']:.3f} nines")
        exact.save()
        for ex in gate_exact.values():
            ex.save()
        new_rows[f"{f:g}"] = {**row_f, "candidates": len(pool), "rounds": rounds, "times": {**times, **times_screen}}
        log(f"new ILP {f:.0%}: " + (f"{row_f['nines']:.2f} nines ${row_f['cost_per_hour']:.2f}/h, {len(pool)} cands, "
                                   f"{rounds} rounds{' (' + row_f['source'] + ')' if 'source' in row_f else ''}"
                                   if row_f["feasible"] else "infeasible"))
    anchored = {}
    if a.min_cost_anchors:  # min cost subject to each baseline's (validated) availability
        budget_of = dict(zip([f"{f:g}" for f in fracs], budgets))
        solved = [(budget_of[key], key, r["mean_availability"] if r.get("feasible") else None)
                  for key, r in new_rows.items()]
        for name, base in baselines.items():
            target = base.get("validated", base)["mean_availability"]
            # never above the baseline's cost: the baseline itself is a feasible answer there
            hi, lo = anchor_budgets([s_ for s_ in solved if s_[0] <= budget_of[anchor_key[name]] * (1 + 1e-9)], target)
            entry = {"budget_key": anchor_key.get(name), "target_availability": target, "target_nines": nines(target),
                     "b_hi": hi, "b_lo": lo}
            t_anchor = time.time()
            if hi is None:  # optimizer scores put nothing at or below the baseline's cost at the target
                at = new_rows[anchor_key[name]]
                entry["min_cost"] = ({**{k2: v for k2, v in at.items() if k2 not in ("main_ilp", "max_availability", "times")},
                                      "source": "target not met at or below the baseline's cost: max-availability "
                                                "deployment at the baseline's cost", "target_met": False}
                                     if at.get("feasible") else {"feasible": False, "source": "no feasible deployment"})
                log(f"min-cost @ {name}: target {nines(target):.3f} not met at or below ${base['cost_per_hour']:.2f}/h")
            else:
                start = {k2: v for k2, v in new_rows[hi].items() if k2 not in ("main_ilp", "max_availability", "times")}
                chosen = [tuple(sorted(p)) for key, r in new_rows.items()
                          if r.get("feasible") and budget_of[key] <= budget_of[hi] for p in r["placements"]]
                menu = list(dict.fromkeys([*pools[hi], *(pools[lo] if lo else []), *chosen]))
                gm = None
                if gate_specs:   # gate menus over the same columns, plus every chosen gate placement so far
                    chosen_g = [g["placement"] for key, r in new_rows.items() if r.get("feasible")
                                and budget_of[key] <= budget_of[hi] for g in r.get("gates", ())]
                    gm = gate_menus(gate_tpl, menu, extra=chosen_g, size=a.gate_candidates)
                tb, tb_rounds, tb_ilp, tb_mc = cost_tiebreak(
                    menu, start["placements"], price, exact, table.score, a.num_rsms, a.capacity, budget_of[hi],
                    tolerance_nines=0.0, threads=a.gurobi_threads, rsm_cost=rsm_cost,
                    cap_ppm=(a.num_rsms * (1.0 - target) if GI.LOSS == "sum" else   # product: the baseline's
                             sum(GI.loss(exact(p)) for p in base["placements"])) * 1e6,     # own product, same scorer
                    gates=gm, final_gates=[g["placement"] for g in start.get("gates", ())])
                tbs = summarize(tb, price, exact, a.num_rsms, rsm_cost, gm) if tb is not None else {"feasible": False}
                if tbs["feasible"] and tbs["cost_per_hour"] < start["cost_per_hour"] - 1e-9:
                    entry["min_cost"] = {**tbs, "source": f"min-cost ILP over budgets {hi}/{lo} pools"}
                else:
                    entry["min_cost"] = {**start, "source": f"budget {hi} deployment (min-cost ILP found nothing cheaper)"}
                entry["min_cost"]["times"] = {"rounds": tb_rounds, "ilp_s": tb_ilp, "mc_s": tb_mc,
                                              "menu": len(menu), "wall_s": time.time() - t_anchor}
                mc = entry["min_cost"]
                log(f"min-cost @ {name} ({nines(target):.3f} nines, ${base['cost_per_hour']:.2f}/h): "
                    f"${mc['cost_per_hour']:.2f}/h at {mc['nines']:.3f} believed nines ({tb_rounds} rounds, "
                    f"{len(menu)} columns, B_hi {hi})")
            anchored[name] = entry
            exact.save()
            for ex in gate_exact.values():
                ex.save()
    row = {"rate_scale": k, "price": price_model, "budgets": dict(zip([f"{f:g}" for f in fracs], budgets)),
           "matched_budgets": matched, "anchored": anchored, "validate_runs": vruns, "write_gb_per_s": a.write_gb_per_s,
           "tier": a.tier, "gates": [{"name": g.name, "threshold_s": g.threshold_s, "rfs": list(g.rfs)} for g in gate_specs],
           **({"transfer": TRANSFER, "cost": "machines + replication"} if rsm_cost is not None else {}),
           "free_cost_old": free_cost, "exact_runs": exact.runs, "table_runs": table.runs,
           "table_entries": len(table.memo), "exact_scored": len(exact.memo), "fleets_per_budget": fleet_counts,
           "new_ilp": new_rows, "old_ilp": old_rows, "baselines": baselines, "seconds": time.time() - t0,
           "setup_cpu_s": cpu_setup, "old_ilp_cpu_s": cpu_old, "total_cpu_s": cpu_s() - c0,
           "exact_touched_new": len(exact.touched - touched0), "table_touched": len(table.touched),
           "ablation": {key: getattr(a, key) for key in ("seed", "full_pipeline", "no_improve", "no_random_passes",
                                                         "single_fleet", "no_lattice", "u_score", "consolidate",
                                                         "rounds", "tiebreak_nines", "private_exact", "mip_gap",
                                                         "lp_solver", "exact_runs")}}
    row["new_ilp_raw"] = json.loads(json.dumps(new_rows, default=str))   # per-budget results before carry-forward
    carry_forward(new_rows)
    if anchored and vruns:  # validate the plotted ILP points only (grid-only budgets are search aids)
        def check(r):
            if r.get("feasible") and "validated" not in r:
                r["validated"] = validate_row(r)
        for name, entry in anchored.items():
            check(new_rows[entry["budget_key"]])
            check(entry["min_cost"])
            log(f"validated @ {name}: max-avail {new_rows[entry['budget_key']].get('validated', {}).get('nines')} "
                f"min-cost {entry['min_cost'].get('validated', {}).get('nines')} nines")
        row["seconds"] = time.time() - t0
    rows_dir = ROOT / a.output / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    (rows_dir / f"{tag}.json").write_text(json.dumps(row, indent=1, default=str) + "\n")
    log("done")
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 10, 20, 30])
    ap.add_argument("--prices", nargs="+", default=["rho0", "rho1"])
    ap.add_argument("--num-rsms", type=int, default=50)
    ap.add_argument("--capacity", type=int, default=5)
    ap.add_argument("--budget-fractions", type=float, nargs="*", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    ap.add_argument("--budgets-usd", type=float, nargs="*", default=[],
                    help="absolute budgets in modeled $/h (replace --budget-fractions)")
    ap.add_argument("--cheapest-budgets", action="store_true",
                    help="add budgets equal to the RF 3/5/7 cheapest-first baselines' costs")
    ap.add_argument("--baseline-budgets", action="store_true",
                    help="add budgets at every RF 3/5/7 baseline's cost (price-blind and cheapest-first)")
    ap.add_argument("--skip-near", type=float, default=0.0,
                    help="with --baseline-budgets, drop grid fractions within this relative distance of one")
    ap.add_argument("--min-cost-anchors", action="store_true",
                    help="per baseline, also the min-cost deployment at the baseline's availability (validated if "
                         "--validate-baselines); validation then covers only the anchored points")
    ap.add_argument("--validate-baselines", action="store_true",
                    help="re-score the baselines on independent seeds (--validate-runs)")
    ap.add_argument("--validate-runs-scaled", action="store_true",
                    help="--validate-runs is the 1x count; scale it like the exact batches (max(20k, 100k/sqrt(k)))")
    ap.add_argument("--tier", choices=["all", "ondemand", "spot"], default="all",
                    help="catalogue machines to use (default all; e.g. ondemand excludes spot instances everywhere)")
    ap.add_argument("--gate", action="append", default=[], metavar="NAME:T[:RFS]",
                    help="a shared gate RSM every RSM depends on (e.g. TiDB schema metadata 'meta:45', system tables "
                         "'system:45'): one placement chosen by the same ILP, scored by its post-threshold outage tail "
                         "(T s), weighted by the RSM count; reported availability = RSM mean x gates. Repeatable.")
    ap.add_argument("--gate-candidates", type=int, default=300,
                    help="gate candidate placements per solve (best by score among the budget's pool)")
    ap.add_argument("--clusters", type=int, default=16)
    ap.add_argument("--fleet-sizes", type=int, default=4)
    ap.add_argument("--fleet-repeats", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.9, help="fleets must spend at least alpha x budget")
    ap.add_argument("--passes", type=int, default=4, help="randomized packing passes per fleet (split by RF mix)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="configurations in parallel")
    ap.add_argument("--threads", type=int, default=None,
                    help="legacy per-configuration thread share (default: cores / configurations, at least 2); "
                         "MC uses --mc-threads and Gurobi --gurobi-threads")
    ap.add_argument("--gurobi-threads", type=int, default=os.cpu_count() or 1,
                    help="Gurobi threads per solve (default: all cores; a configuration solving alone should not "
                         "be capped at its share)")
    ap.add_argument("--output", default="outputs/pilot-ilp-rate-scale")
    ap.add_argument("--resume", action="store_true", help="reuse finished configurations' rows/*.json")
    ap.add_argument("--cache-dir", default=None, help="MC caches (default: <output>/cache); shared across prices")
    ap.add_argument("--compare-highs", action="store_true", help="also time one HiGHS solve per budget")
    ap.add_argument("--min-batches", type=int, default=1,
                    help="independent exact-MC batches a placement needs before it counts as scored; each ILP "
                         "selection of an under-sampled placement adds one (1 = original single fixed-seed score)")
    ap.add_argument("--is-beta", type=float, default=1.0,
                    help="importance-sampling tilt on permanent failures for exact MC (1 = plain MC)")
    ap.add_argument("--validate-runs", type=int, default=0,
                    help="re-score each budget's final deployment on independent seeds with this many runs")
    ap.add_argument("--rounds", type=int, default=10, help="ILP <-> exact-MC rounds per solve")
    ap.add_argument("--mc-threads", type=int, default=os.cpu_count() or 1,
                    help="Rust MC jobs in flight per configuration (default: all cores; batches are chunked so "
                         "small batches still fill them)")
    ap.add_argument("--tiebreak-nines", type=float, default=0.01,
                    help="report the cheapest deployment within this many nines of the best (0 = off)")
    ap.add_argument("--write-gb-per-s", type=float, default=0.0,
                    help="replication write rate per RSM (decimal GB/s, leader to each follower); > 0 makes every "
                         "budget and reported cost total $/h = machines + replication traffic (0 = machine-only)")
    ap.add_argument("--no-consolidate", dest="consolidate", action="store_false",
                    help="skip consolidation columns from machines with free slots")
    # ablation switches (docs/plans/ilp-ablation.md); defaults reproduce the pipeline
    ap.add_argument("--seed", type=int, default=0, help="candidate-generation seed (packing and consolidation RNGs)")
    ap.add_argument("--no-improve", action="store_true", help="skip the table-scored same-AZ swap ascent")
    ap.add_argument("--no-random-passes", action="store_true", help="deterministic coverings only")
    ap.add_argument("--single-fleet", action="store_true", help="one knapsack fleet per budget (all-RF5 size)")
    ap.add_argument("--no-lattice", action="store_true", help="skip dominance-lattice ascent")
    ap.add_argument("--u-score", choices=["table", "downtime"], default="table",
                    help="machine downtime score for fleets/packing: centroid-table MC (default) or the machine's "
                         "own expected down fraction (no MC)")
    ap.add_argument("--full-pipeline", action="store_true",
                    help="the pre-2026-12-04 pipeline: table-estimated candidates, swap ascent, ILP <-> MC loop, "
                         "consolidation and lattice ascent, 100k exact runs at 1x (default: knapsack fleets + covering "
                         "+ randomized passes, exact MC on every candidate, one ILP, the tie-break)")
    ap.add_argument("--simple", action="store_true",
                    help="(default; kept so older commands still parse) the simplified pipeline")
    ap.add_argument("--mip-gap", type=float, default=1e-5,
                    help="Gurobi relative MIP gap of the fleet ILP solves (main, lattice, tie-break)")
    ap.add_argument("--lp-solver", choices=["gurobi", "highs"], default="gurobi",
                    help="MILP solver for the fleet knapsacks and the random-menu ILP (budget grid); the fleet ILP "
                         "is always Gurobi. highs reproduces results before 2026-12-03")
    ap.add_argument("--exact-runs", type=int, default=None,
                    help="exact-MC runs per candidate (default: max(100k, 500k / sqrt(scale)); with --full-pipeline "
                         "max(20k, 100k / sqrt(scale)))")
    ap.add_argument("--private-exact", action="store_true",
                    help="shared exact cache saves compute only; a placement counts as scored once this run asks")
    ap.add_argument("--objective", choices=["sum", "product"], default="sum",
                    help="fleet ILP objective and caps: sum = mean availability (sum of 1 - a), product = product of "
                         "availabilities (sum of -log a); min-cost anchors then target the baseline's product")
    ap.add_argument("--joint-runs", type=int, default=0,
                    help="also re-score each validated deployment with the joint estimator (all RSMs on shared fault "
                         "timelines, gates past their lease; powder/faults/joint_mc.py): runs per deployment")
    ap.add_argument("--screen", choices=["mc", "markov"], default="mc",
                    help="candidate scores before the ILP: exact MC for all (default), or a Markov chain for "
                         "--markov-rfs (steady state, machine faults only; exact MC for the rest). Every ILP pick is "
                         "re-scored by exact MC until the selection is all exact. Default pipeline only")
    ap.add_argument("--markov-rfs", type=int, nargs="+", default=[3, 5])
    ap.add_argument("--markov-quality", default="NO_ORPHANS")
    ap.add_argument("--markov-pessimism", type=float, default=1.5,
                    help="Markov-scored unavailability is multiplied by this in the max-availability ILP")
    ap.add_argument("--validate-variants", action="store_true",
                    help="also validate the pre-tie-break, pre-lattice and random-menu ILP deployments")
    a = ap.parse_args()
    if a.simple and a.full_pipeline:
        ap.error("--simple and --full-pipeline are exclusive")
    if a.min_cost_anchors and not a.baseline_budgets:
        ap.error("--min-cost-anchors needs --baseline-budgets (the max-availability point sits at each baseline's cost)")
    configs = [(k, p) for k in a.scales for p in a.prices]
    a.cache_dir = str(ROOT / (a.cache_dir or f"{a.output}/cache"))
    if a.threads is None:
        a.threads = max(2, (os.cpu_count() or 1) // len(configs))
    done = {c: ROOT / a.output / "rows" / f"x{c[0]:g}-{c[1]}.json" for c in configs}
    todo = [c for c in configs if not (a.resume and done[c].exists())]
    if todo:
        with ProcessPoolExecutor(max_workers=min(a.workers, len(todo))) as pool:
            list(pool.map(run_one, [a] * len(todo), *zip(*todo)))
    rows = [json.loads(done[c].read_text()) for c in configs]
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(a).items()
            if k not in ("output", "workers", "threads", "resume", "cache_dir", "compare_highs")}
    (out / "results-fleet.json").write_text(json.dumps(
        {"catalogue": CATALOGUE, "scenario": SCENARIO, "params": meta, "protocol": "raft, election Exp(0.2/s)",
         "strategy": "node replacement after 600 s", "scoring": "exact Rust MC, region/AZ outages on",
         "rows": rows}, indent=1, default=str) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
