"""Raft without pre-vote: a reconnecting member that was cut off past its timeout forces an election."""
from pathlib import Path

import numpy as np
import pytest

from powder.mc_jobs import protocol_spec
from powder.simulation import (ClusterState, Constant, Exponential, NetworkState, NodeConfig, NodeState,
                               NoOpStrategy, RaftLikeProtocol)
from powder.simulation.distributions import days, hours
from powder.simulation.network import NetworkConfig

ROOT = Path(__file__).resolve().parents[1]


def test_spec_is_unchanged_with_pre_vote_and_carries_the_timeout_without():
    on = protocol_spec(RaftLikeProtocol(Constant(2.0)))
    assert "pre_vote" not in on and "election_timeout_s" not in on
    off = protocol_spec(RaftLikeProtocol(Constant(2.0), pre_vote=False, election_timeout_s=0.05))
    assert off["pre_vote"] is False and off["election_timeout_s"] == 0.05
    assert RaftLikeProtocol(Constant(2.0)).cache_tag == ""
    assert RaftLikeProtocol(Constant(2.0), pre_vote=False, election_timeout_s=0.05).cache_tag == "no-prevote-T0.05"


@pytest.mark.parametrize("kw", [{"pre_vote": False}, {"election_timeout_s": 1.0},
                                {"pre_vote": False, "election_timeout_s": 0.0},
                                {"pre_vote": False, "election_timeout_s": float("inf")}])
def test_timeout_required_exactly_when_pre_vote_is_off(kw):
    with pytest.raises(ValueError):
        RaftLikeProtocol(Constant(2.0), **kw)


def test_python_simulator_refuses_pre_vote_off():
    with pytest.raises(NotImplementedError):
        RaftLikeProtocol(Constant(2.0), pre_vote=False, election_timeout_s=1.0).on_simulation_start(
            _cluster(), np.random.default_rng(0))


def _cluster():
    def cfg(region):
        return NodeConfig(region=region, cost_per_hour=1.0, failure_dist=Constant(days(10_000)),
                          recovery_dist=Constant(1.0), data_loss_dist=Constant(days(10_000)),
                          log_replay_rate_dist=Constant(1e6), snapshot_download_time_dist=Constant(60),
                          spawn_dist=Constant(300))
    regions = ["us-east"] * 3 + ["us-west"] * 2          # the leader (n0) and a quorum are in us-east
    return ClusterState(nodes={f"n{i}": NodeState(f"n{i}", cfg(r)) for i, r in enumerate(regions)},
                        network=NetworkState(), target_cluster_size=5)


@pytest.mark.parametrize("pre_vote", [True, False])
def test_rust_minority_region_outage_costs_one_election_per_outage_only_without_pre_vote(pre_vote):
    from powder.mc_backend import run_monte_carlo
    if not (ROOT / "rust/target/release/powder-mc").is_file():
        pytest.skip("build the release powder-mc binary for this integration test")
    net = NetworkConfig(outage_dist=Constant(days(10_000)), outage_duration_dist=Constant(600.0),
                        regions=["us-east", "us-west"],
                        per_region={"us-west": (Exponential(rate=1 / hours(2)), None)})
    kw = {} if pre_vote else {"pre_vote": False, "election_timeout_s": 1.0}
    horizon = days(1)
    r = run_monte_carlo(_cluster(), NoOpStrategy(), RaftLikeProtocol(Constant(2.0), **kw), num_simulations=200,
                        max_time=horizon, network_config=net, stop_on_data_loss=False, seed=3)
    elections = float(np.sum(r.leader_election_samples))
    downtime = (1 - np.asarray(r.availability_samples)).sum() * horizon
    if pre_vote:
        assert elections == 0 and downtime == pytest.approx(0, abs=1e-9)
    else:
        # ~ 200 runs x 24 h / (2 h + 10 min) outages; each costs exactly one 2 s election
        assert 1_800 < elections < 2_700
        assert downtime / elections == pytest.approx(2.0, rel=1e-6)


def test_no_prevote_is_opt_in_only_every_default_protocol_keeps_pre_vote():
    """The disruptive-rejoin logic is a standalone mode: nothing turns it on unless asked."""
    import importlib.util
    from powder.faults.election_profiles import measured_raft_protocol
    spec = importlib.util.spec_from_file_location("figs_common_prevote", ROOT / "scripts/figs/common.py")
    common = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ROOT / "scripts/figs"))
    sys.modules[spec.name] = common
    spec.loader.exec_module(common)
    for proto in (RaftLikeProtocol(Constant(2.0)), measured_raft_protocol(), common.protocol(),
                  common.protocol(legacy_exponential=True)):
        assert proto.pre_vote is True and proto.election_timeout_s is None and "no-prevote" not in proto.cache_tag
        spec_json = protocol_spec(proto, rsm_size=5)
        assert "pre_vote" not in spec_json and "election_timeout_s" not in spec_json
