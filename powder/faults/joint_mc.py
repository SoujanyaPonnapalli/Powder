"""Joint Monte Carlo of a whole deployment: the final availability estimator (docs/plans/joint-final-estimator.md).

Every RSM of a deployment -- the user RSMs and the gate RSMs (TiDB schema metadata, system tables) -- is simulated
on shared fault timelines: in run i a machine carrying replicas of several RSMs fails and recovers at the same
instants in all of them, and a region or AZ outage hits every RSM at once. A user RSM is down when it cannot
commit itself or when some gate has been unable to commit for longer than its lease (the post-lease tail of a gate
episode); its availability is its up fraction over the horizon, and the deployment's is the mean over user RSMs.

Per-RSM scoring gives each RSM's own availability exactly (sharing machines changes no marginal law, so the user
mean is the same estimand); what only the joint run gets right is the gate term: the composite is not the product
``user x gate``, since a gate outage that overlaps a user RSM's own outage costs nothing extra, and gate and user
outages are correlated through shared machines and regions. The optimizer never calls this.

    from powder.faults.joint_mc import joint_availability
    out = joint_availability(row["placements"], [(g["name"], g["threshold_s"], g["placement"]) for g in row["gates"]],
                             by_id, protocol, strategy, horizon_s, network, runs=100_000, threads=32)
"""

from __future__ import annotations

import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from powder.mc_jobs import build_job, ensure_binary
from powder.simulation import ClusterState, NetworkState, NodeState


def _nines(a: float) -> float:
    return -math.log10(max(1.0 - a, 1e-15))


def rsm_entry(machine_ids: Sequence[str], by_id, protocol, strategy, network, horizon_s: float, *,
              name: str | None = None, lease_seconds: float | None = None) -> dict[str, Any]:
    """One RSM of a deployment job: an ordinary engine job and the machine of each node."""
    nodes = {f"n{i}": NodeState(node_id=f"n{i}", config=by_id[m].node_config) for i, m in enumerate(machine_ids)}
    if len(set(machine_ids)) != len(machine_ids):
        raise ValueError(f"placement {list(machine_ids)} repeats a machine")
    cluster = ClusterState(nodes=nodes, network=NetworkState(), target_cluster_size=len(nodes))
    job = build_job(cluster, strategy, protocol, num_simulations=1, max_time=horizon_s, stop_on_data_loss=False,
                    base_seed=0, network_config=network)
    out = {"job": job, "machines": {f"n{i}": str(m) for i, m in enumerate(machine_ids)}}
    if lease_seconds is not None:
        out.update(name=name, lease_seconds=float(lease_seconds))
    return out


def deployment_job(users: Sequence[Sequence[str]], gates: Sequence[tuple[str, float, Sequence[str]]], by_id,
                   protocol, strategy, horizon_s: float, network, *, runs: int, seed: int) -> dict[str, Any]:
    """A ``mode: "deployment"`` engine job; ``gates`` are (name, lease seconds, placement)."""
    return {"mode": "deployment", "horizon_seconds": float(horizon_s), "num_runs": int(runs), "base_seed": int(seed),
            "users": [rsm_entry(p, by_id, protocol, strategy, network, horizon_s) for p in users],
            "gates": [rsm_entry(p, by_id, protocol, strategy, network, horizon_s, name=n, lease_seconds=t)
                      for n, t, p in gates]}


def run_deployment_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one deployment job on the engine; returns its ``deployment`` record."""
    done = subprocess.run([str(ensure_binary()), "--config", "-"], input=json.dumps(job), capture_output=True,
                          text=True)
    if done.returncode != 0:
        raise RuntimeError(f"the Monte Carlo engine exited {done.returncode}:\n{done.stderr.strip()}")
    out = json.loads(done.stdout)
    if isinstance(out, list):
        out = out[0]
    if out.get("error"):
        raise RuntimeError(f"deployment job failed: {out['error']}")
    return out["deployment"]


def _pool(parts: list[dict], key) -> tuple[float, float]:
    """Mean and standard error of a per-run quantity over chunk records (pooled within + between variance)."""
    n = sum(p["num_runs"] for p in parts)
    mean = sum(p["num_runs"] * key(p)["mean"] for p in parts) / n
    var = sum(p["num_runs"] * (key(p)["std"] ** 2 + (key(p)["mean"] - mean) ** 2) for p in parts) / n
    return mean, math.sqrt(var / n)


def joint_availability(users: Sequence[Sequence[str]], gates: Sequence[tuple[str, float, Sequence[str]]], by_id,
                       protocol, strategy, horizon_s: float, network, *, runs: int, threads: int = 1,
                       seed: int = 2 * 10**9, chunk_runs: int = 2_000) -> dict[str, Any]:
    """Joint estimate of a deployment's availability, run in ``chunk_runs``-run engine jobs on ``threads`` threads.

    Returns the mean over user RSMs with the gates (``mean_availability``, ``se``, ``nines``, ``nines_ci95``), its
    parts (users' own availability, the union of the gates' post-lease tails, the overlap the union discounts) and
    ``independent_product`` -- what multiplying the marginals would have reported from these same runs."""
    runs = int(runs)
    chunks = max(1, -(-runs // chunk_runs))
    size = -(-runs // chunks)
    jobs = [(lo, min(runs, lo + size)) for lo in range(0, runs, size)]

    def one(span):
        lo, hi = span
        return run_deployment_job(deployment_job(users, gates, by_id, protocol, strategy, horizon_s, network,
                                                 runs=hi - lo, seed=seed + lo))

    with ThreadPoolExecutor(max(1, threads)) as pool:
        parts = list(pool.map(one, jobs))
    n = sum(p["num_runs"] for p in parts)
    mean, se = _pool(parts, lambda p: p["availability"])
    own, own_se = _pool(parts, lambda p: p["user_availability"])
    tail, tail_se = _pool(parts, lambda p: p["gate_tail"])
    over, _ = _pool(parts, lambda p: p["overlap"])
    all_up, all_up_se = _pool(parts, lambda p: p["all_up"])
    all_users, all_users_se = _pool(parts, lambda p: p["all_users_up"])
    gate_out = []
    for k, (name, lease, placement) in enumerate(gates):
        u, u_se = _pool(parts, lambda p: p["gates"][k]["unavailability"])
        t, t_se = _pool(parts, lambda p: p["gates"][k]["tail"])
        gate_out.append({"name": name, "lease_seconds": lease, "placement": list(placement),
                         "unavailability": u, "unavailability_se": u_se, "tail": t, "tail_se": t_se,
                         "thresholded_availability": 1.0 - t})
    product = own
    for g in gate_out:
        product *= g["thresholded_availability"]
    per_user = [sum(p["num_runs"] * p["per_user_availability"][i] for p in parts) / n for i in range(len(users))]
    per_joint = [sum(p["num_runs"] * p["per_user_joint_availability"][i] for p in parts) / n
                 for i in range(len(users))]
    return {"mean_availability": mean, "se": se, "nines": _nines(mean),
            "nines_ci95": [_nines(mean - 1.96 * se), _nines(min(mean + 1.96 * se, 1 - 1e-15))],
            "user_availability": own, "user_se": own_se, "user_nines": _nines(own),
            "gate_tail": tail, "gate_tail_se": tail_se, "overlap": over,
            "all_up": all_up, "all_up_se": all_up_se, "all_users_up": all_users, "all_users_up_se": all_users_se,
            "independent_product": product, "independent_product_nines": _nines(product),
            "gates": gate_out, "per_user_availability": per_user, "per_user_joint_availability": per_joint,
            "runs": n, "seed": seed}
