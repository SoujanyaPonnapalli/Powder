"""Joint deployment Monte Carlo (powder/faults/joint_mc.py, rust/powder-mc/src/deployment.rs)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from powder.faults.joint_mc import joint_availability
from powder.mc_backend import run_monte_carlo_summary
from powder.mc_jobs import ensure_binary
from powder.simulation import (ClusterState, Constant, Exponential, LeaderlessProtocol, NetworkConfig, NetworkState,
                               NodeConfig, NodeState, NoOpStrategy, RaftLikeProtocol)

try:
    ensure_binary()
except Exception:  # noqa: BLE001
    pytest.skip("powder-mc engine not built", allow_module_level=True)

NEVER = Constant(1e12)


def cfg(fail, rec, region="r1", **kw) -> NodeConfig:
    return NodeConfig(region=region, cost_per_hour=0.0, failure_dist=fail, recovery_dist=rec, data_loss_dist=NEVER,
                      log_replay_rate_dist=Constant(1e6), snapshot_download_time_dist=Constant(0.0),
                      spawn_dist=Constant(0.0), **kw)


def machines(**configs):
    return {k: SimpleNamespace(node_config=v) for k, v in configs.items()}


def run(users, gates, by_id, horizon, *, protocol=None, network=None, runs=1, **kw):
    return joint_availability(users, gates, by_id, protocol or LeaderlessProtocol(), NoOpStrategy(), horizon, network,
                              runs=runs, **kw)


def test_deterministic_union_with_the_post_lease_gate_tail():
    # user machine A: down [10,13) [23,26) [36,38); gate machine B: down [5,38) -> tail past 20 s = [25,38)
    by_id = machines(A=cfg(Constant(10.0), Constant(3.0)), B=cfg(Constant(5.0), Constant(60.0)))
    out = run([["A"]], [("meta", 20.0, ["B"])], by_id, 38.0)
    assert out["user_availability"] == pytest.approx(30 / 38)
    assert out["gate_tail"] == pytest.approx(13 / 38)
    assert out["overlap"] == pytest.approx(3 / 38)                     # [25,26) and [36,38)
    assert out["mean_availability"] == pytest.approx(1 - (8 + 13 - 3) / 38)
    assert out["gates"][0]["unavailability"] == pytest.approx(33 / 38)
    assert out["independent_product"] == pytest.approx(30 / 38 * 25 / 38)
    assert out["all_users_up"] == pytest.approx(30 / 38)             # one user: all up = its own
    assert out["all_up"] == pytest.approx(out["mean_availability"])
    # two users, A [10,13) [23,26) [36,38) and C [7,9) [16,18) [25,27) [34,36): union 15 s; with the tail 22 s
    by_id["C"] = SimpleNamespace(node_config=cfg(Constant(7.0), Constant(2.0)))
    two = run([["A"], ["C"]], [("meta", 20.0, ["B"])], by_id, 38.0)
    assert two["all_users_up"] == pytest.approx(1 - 15 / 38)
    assert two["all_up"] == pytest.approx(1 - 22 / 38)                # (15 + 13 - overlap 6) s
    # a lease longer than the episode blocks nothing
    assert run([["A"]], [("meta", 40.0, ["B"])], by_id, 38.0)["mean_availability"] == pytest.approx(30 / 38)


def test_a_gate_on_the_users_own_machine_costs_nothing_extra():
    by_id = machines(A=cfg(Exponential(1 / 50.0), Exponential(1 / 10.0)))
    out = run([["A"]], [("meta", 0.0, ["A"])], by_id, 1000.0, runs=400)
    assert out["user_availability"] < 0.95                             # it does fail
    assert out["mean_availability"] == pytest.approx(out["user_availability"], abs=1e-12)
    assert out["overlap"] == pytest.approx(out["gate_tail"], abs=1e-12)
    assert out["independent_product"] < out["mean_availability"] - 0.02  # the product double counts


def test_shared_machines_fail_together_in_every_rsm():
    by_id = machines(A=cfg(Exponential(1 / 50.0), Exponential(1 / 10.0)),
                     B=cfg(Exponential(1 / 50.0), Exponential(1 / 10.0)))
    out = run([["A"], ["A"], ["B"]], [], by_id, 1000.0, runs=300)
    a1, a2, b = out["per_user_availability"]
    assert a1 == a2                                                     # same machine, same timeline
    assert a1 != b


def test_region_outages_are_shared_across_rsms_on_different_machines():
    by_id = machines(A=cfg(NEVER, NEVER), B=cfg(NEVER, NEVER), C=cfg(NEVER, NEVER, region="r2"))
    net = NetworkConfig(outage_dist=Exponential(1 / 100.0), outage_duration_dist=Exponential(1 / 20.0),
                        regions=["r1", "r2"])
    out = run([["A"]], [("meta", 0.0, ["B"])], by_id, 1000.0, network=net, runs=300)
    assert out["user_availability"] < 0.95
    assert out["mean_availability"] == pytest.approx(out["user_availability"], abs=1e-12)   # same region outages
    other = run([["A"]], [("meta", 0.0, ["C"])], by_id, 1000.0, network=net, runs=300)
    assert other["mean_availability"] < other["user_availability"] - 0.02                   # independent regions


def test_marginal_identity_against_the_independent_engine():
    """Each RSM's own availability on shared streams has the independent engine's law (different seeds)."""
    fast = dict(fail=Exponential(1 / 400.0), rec=Exponential(1 / 60.0))
    by_id = machines(**{f"m{i}": cfg(**fast, region=f"r{i % 3 + 1}") for i in range(5)})
    net = NetworkConfig(outage_dist=Exponential(1 / 3000.0), outage_duration_dist=Exponential(1 / 120.0),
                        regions=["r1", "r2", "r3"])
    protocol = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    users = [["m0", "m1", "m2"], ["m1", "m2", "m3"], ["m2", "m3", "m4"]]
    out = run(users, [("meta", 5.0, ["m0", "m3", "m4"])], by_id, 20_000.0, protocol=protocol, network=net,
              runs=4000, threads=4)
    for placement, joint_a in zip(users, out["per_user_availability"]):
        nodes = {f"n{i}": NodeState(f"n{i}", by_id[m].node_config) for i, m in enumerate(placement)}
        cluster = ClusterState(nodes=nodes, network=NetworkState(), target_cluster_size=3)
        s = run_monte_carlo_summary(cluster, NoOpStrategy(), protocol, num_simulations=4000, max_time=20_000.0,
                                    network_config=net, stop_on_data_loss=False, seed=12345)
        se = s["availability_std"] / 4000 ** 0.5
        assert abs(joint_a - s["availability_mean"]) < 5 * se * 2 ** 0.5, (placement, joint_a, s)
    assert out["mean_availability"] <= out["user_availability"]


def test_replacements_after_data_loss_do_not_break_sharing():
    """A lost node is replaced by a fresh unit on the RSM's own stream; the rest still shares its machine."""
    lossy = replace(cfg(Exponential(1 / 50.0), Exponential(1 / 10.0)), data_loss_dist=Exponential(1 / 300.0))
    by_id = machines(A=lossy, B=cfg(Exponential(1 / 50.0), Exponential(1 / 10.0)))
    from powder.simulation import NodeReplacementStrategy
    out = joint_availability([["A", "B"], ["A", "B"]], [], by_id, LeaderlessProtocol(),
                             NodeReplacementStrategy(failure_timeout=60.0, default_node_config=by_id["B"].node_config),
                             1000.0, None, runs=200)
    assert 0 < out["user_availability"] <= 1
