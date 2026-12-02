#!/usr/bin/env python3
"""Offline four-store MC race; expand only after a confident four-way result.

Two proxies use catalogue machines: all-healthy post-repair placement, or
replacement starting at t=0 with two healthy voters and a fresh third node.
Neither represents TiKV's exact in-flight learner/peer membership or PD eligibility.
The initial candidate list is the four lowest node-downtime-score machines in
the failed peer's region; later candidates are visited in the same order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powder.faults import FaultLibrary  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402
from powder.faults.convert import planned_as_cause, scenario_network_config  # noqa: E402
from powder.faults.paired_mc import PairedRace, RaceConfig  # noqa: E402
from powder.mc_backend import run_monte_carlo  # noqa: E402
from powder.mc_jobs import ensure_binary  # noqa: E402
from powder.simulation import (ClusterState, Exponential, NetworkState, NodeReplacementStrategy,  # noqa: E402
                               NodeState, RaftLikeProtocol)

CATALOGUE = ROOT / "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
DEPLOYMENT = ROOT / "outputs/figs/deployments/rows/x1-rho1.json"
SCENARIO = "scenario/canonical-central-az-aware@v3"


def choose_machines(cat: dict, deployment: dict, budget: str, limit: int) -> tuple[list[str], list[dict]]:
    by_id = {m["id"]: m for m in cat["machines"]}
    old = deployment["new_ilp"][budget]["placements"][0]
    if len(old) != 3:
        raise ValueError("the reference placement must have exactly three voters")
    failed = by_id[old[0]]
    candidates = [m for m in cat["machines"] if m["region"] == failed["region"] and m["id"] not in old]
    candidates.sort(key=lambda m: (C.reliability_score(m, 24.0), m["id"]))
    if len(candidates) < limit:
        raise ValueError("not enough same-region replacement machines")
    return old, candidates[:limit]


def make_sampler(lib, cat: dict, fixed: list[str], candidates: list[dict], *, mode: str = "post-repair"):
    scenario = lib.get(SCENARIO, "scenario")
    planned = planned_as_cause(lib, scenario, scenario.get("level", "central"))
    model = scenario_network_config(lib, SCENARIO)
    network = model.as_network_config(engine=True)
    by_id = {m["id"]: m for m in cat["machines"]}
    configs = {}
    for mid in set(fixed) | {m["id"] for m in candidates}:
        m = by_id[mid]
        configs[mid] = C.node_config(m, horizon_h=24.0, planned=planned, system=scenario.get("system"),
                                     time_varying=True, cost_per_hour=C.machine_price(m, "rho1") or 0.0)
    protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    if mode not in ("post-repair", "replace-now-proxy"):
        raise ValueError(f"unknown MC mode {mode!r}")

    def sample(mid: str, count: int, offset: int, seed: int) -> np.ndarray:
        ids = [*fixed, mid] if mode == "post-repair" else fixed
        cluster = ClusterState(
            nodes={f"n{i}": NodeState(node_id=f"n{i}", config=configs[m]) for i, m in enumerate(ids)},
            network=NetworkState(), target_cluster_size=len(fixed) + 1)
        strategy = NodeReplacementStrategy(failure_timeout=600.0,
                                           default_node_config=configs[mid] if mode == "replace-now-proxy" else None)
        result = run_monte_carlo(cluster, strategy, protocol, num_simulations=count, max_time=24 * 3600.0,
                                 stop_on_data_loss=False, seed=seed + offset, network_config=network)
        samples = np.asarray(result.availability_samples, dtype=float)
        if len(samples) != count:
            raise ValueError(f"Rust MC returned {len(samples)} of {count} runs for {mid}")
        return samples

    return sample


def race_stores(sample, candidates: list[str], config: RaceConfig, *, seed: int, budget_s: float,
                workers: int = 4, progress=None) -> dict:
    if (len(candidates) < 4 or len(candidates) > config.max_candidates
            or budget_s <= 0 or workers < 1 or seed < 0):
        raise ValueError("need four to max_candidates stores, workers, and a positive budget/seed")
    race = PairedRace(config)
    active = candidates[:4]
    started = time.monotonic()
    deadline = started + budget_s
    measurements = []
    initial_winner = None
    batch_wall = None
    stop = "budget"

    def round_for(names: list[str], count: int) -> bool:
        nonlocal batch_wall
        if batch_wall is not None and time.monotonic() + 1.2 * batch_wall >= deadline:
            return False
        t0 = time.monotonic()
        offsets = {name: len(race.samples.get(name, ())) for name in names}
        with ThreadPoolExecutor(max_workers=min(workers, len(names))) as pool:
            futures = {name: pool.submit(sample, name, count, offsets[name], seed) for name in names}
            for name in names:
                race.add(name, futures[name].result())
        elapsed = time.monotonic() - t0
        batch_wall = max(batch_wall or 0.0, elapsed)
        measurements.append({"stores": names, "runs_each": count, "wall_s": elapsed,
                             "elapsed_s": time.monotonic() - started})
        if progress is not None:
            progress({"race": race.diagnostics(), "batches": measurements, "initial_winner": initial_winner})
        return True

    if not round_for(active, config.min_runs):
        raise RuntimeError("initial batch could not start")
    while True:
        winner = race.winner()
        if winner is not None and len(active) == 4 and initial_winner is None:
            initial_winner = winner
        if winner is not None and len(active) < len(candidates):
            target = max(len(race.samples[name]) for name in active)
            needed = math.ceil(target / config.batch_runs)
            if time.monotonic() + 1.2 * (batch_wall or 0) * needed >= deadline:
                stop = "no_time_to_expand"
                break
            new = candidates[len(active)]
            active.append(new)
            for offset in range(0, target, config.batch_runs):
                if not round_for([new], min(config.batch_runs, target - offset)):
                    stop = "budget_during_expansion"
                    break
            if stop == "budget_during_expansion":
                break
            continue
        if winner is not None:
            stop = "confident_winner"
            break
        next_names = [name for name in active if len(race.samples[name]) == min(len(race.samples[x]) for x in active)]
        n = min(config.batch_runs, min(config.max_runs - len(race.samples[name]) for name in next_names))
        if n < 2:
            stop = "max_runs_undecided"
            break
        if not round_for(next_names, n):
            break
    return {"initial_winner": initial_winner, "winner": race.winner(), "active": active,
            "stop": stop, "total_wall_s": time.monotonic() - started,
            "race": race.diagnostics(), "batches": measurements}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("post-repair", "replace-now-proxy"), default="replace-now-proxy")
    ap.add_argument("--budget-seconds", type=float, default=120.0)
    ap.add_argument("--max-candidates", type=int, default=8)
    ap.add_argument("--batch-runs", type=int, default=100_000)
    ap.add_argument("--max-runs", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=88000)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        ap.error(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = RaceConfig(batch_runs=args.batch_runs, max_runs=args.max_runs,
                        max_candidates=args.max_candidates)
    lib = FaultLibrary.load()
    cat = C.load(CATALOGUE)
    deployment = json.loads(DEPLOYMENT.read_text())
    old, candidates = choose_machines(cat, deployment, "0.2", config.max_candidates)
    fixed = old[1:]
    binary = ensure_binary()
    meta = {"method": "paired empirical-Bernstein; catalogue proxy, not calibrated PD/TiKV",
            "mode": args.mode, "fixed_stores": fixed, "failed_store": old[0],
            "candidates": [{"id": m["id"], "node_downtime_score": C.reliability_score(m, 24.0),
                            "region": m["region"], "az": m.get("az")} for m in candidates],
            "catalogue_hash": C.digest(cat), "scenario": SCENARIO, "seed": args.seed,
            "binary_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
            "budget_s": args.budget_seconds, "workers": args.workers, "config": vars(config)}
    sampler = make_sampler(lib, cat, fixed, candidates, mode=args.mode)

    def progress(state):
        tmp = args.output.with_suffix(args.output.suffix + ".tmp")
        tmp.write_text(json.dumps({"meta": meta, **state}, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, args.output)
        print(f"runs={state['race']['runs']} winner={state['race']['winner']} "
              f"elapsed={state['batches'][-1]['elapsed_s']:.1f}s", flush=True)

    result = race_stores(sampler, [m["id"] for m in candidates], config, seed=args.seed,
                         budget_s=args.budget_seconds, workers=args.workers, progress=progress)
    progress(result)
    print(f"stop={result['stop']} winner={result['winner']} initial_winner={result['initial_winner']} "
          f"wall={result['total_wall_s']:.1f}s output={args.output}", flush=True)


if __name__ == "__main__":
    main()
