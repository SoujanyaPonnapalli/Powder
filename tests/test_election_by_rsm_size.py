"""Measured election laws are selected by RSM size in the Markov and Monte Carlo paths."""
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from powder.faults.centroid_table import CentroidTable
from powder.faults.election_profiles import (
    MEASURED_PROFILES, measured_election_times, measured_raft_protocol,
)
from powder.mc_jobs import build_job, protocol_spec
from powder.results import markov_analyze
from powder.scenario import QualityLevel
from powder.simulation import (
    ClusterState, Constant, ElectionTimesByRSMSize, Exponential, NetworkState, NodeConfig,
    NodeReplacementStrategy, NodeState, NoOpStrategy, RaftLikeProtocol, Seconds,
)
from powder.simulation.distributions import days, hours, minutes

ROOT = Path(__file__).resolve().parents[1]
AUDITED_MEAN_S = {3: 1.3978333479336666, 5: 1.1886126374326667, 7: 1.13515108121}


def profile_values(rf):
    return set(json.loads((ROOT / "data/election_profiles" / MEASURED_PROFILES[rf][0]).read_text())["samples_s"])


def test_measured_laws_load_pinned_and_match_the_audit():
    laws = measured_election_times()
    assert laws.sizes == (3, 5, 7)
    for rf, mean in AUDITED_MEAN_S.items():
        dist = laws.for_size(rf)
        assert dist.mean == pytest.approx(mean, rel=1e-12)
        assert len(dist.components) == 3000 and sum(dist.weights) == pytest.approx(1.0)


def test_unmeasured_sizes_use_nearest_with_ties_to_the_smaller_size():
    laws = measured_election_times()
    assert {n: laws.size_for(n) for n in range(1, 12)} == {
        1: 3, 2: 3, 3: 3, 4: 3, 5: 5, 6: 5, 7: 7, 8: 7, 9: 7, 10: 7, 11: 7}
    strict = measured_election_times(strict=True)
    assert strict.size_for(5) == 5
    with pytest.raises(KeyError, match="size 4"):
        strict.size_for(4)
    for bad in (0, -1, 3.0, True):
        with pytest.raises(ValueError):
            laws.size_for(bad)


def test_edited_profile_is_rejected(tmp_path):
    for name, _ in MEASURED_PROFILES.values():
        shutil.copy(ROOT / "data/election_profiles" / name, tmp_path / name)
    target = tmp_path / MEASURED_PROFILES[5][0]
    doc = json.loads(target.read_text())
    doc["clock_uncertainty_s"] = 0.0
    target.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        measured_election_times(tmp_path)


def test_protocol_api_keeps_single_distribution_behaviour():
    legacy = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    assert legacy.election_rate == pytest.approx(0.2)
    assert legacy.election_rate_for(3) == legacy.election_rate_for(7) == pytest.approx(0.2)
    assert legacy.cache_tag == ""
    assert protocol_spec(legacy)["election_time_dist"] == {"type": "exponential", "rate": 0.2}

    measured = measured_raft_protocol()
    with pytest.raises(TypeError, match="election_rate_for"):
        measured.election_rate
    for rf, mean in AUDITED_MEAN_S.items():
        assert measured.election_rate_for(rf) == pytest.approx(1 / mean)
    assert measured.cache_tag.startswith("election-by-size-")
    assert copy.deepcopy(measured).election_time_dist is measured.election_time_dist
    with pytest.raises(ValueError, match="RSM size"):
        protocol_spec(measured)
    with pytest.raises(TypeError):
        ElectionTimesByRSMSize({3: 1.0})


def _config(failure_mean_s=hours(12), recovery_s=minutes(10)) -> NodeConfig:
    return NodeConfig(
        region="us-east", cost_per_hour=1.0,
        failure_dist=Exponential(rate=1.0 / failure_mean_s), recovery_dist=Constant(recovery_s),
        data_loss_dist=Exponential(rate=1.0 / days(365)), log_replay_rate_dist=Constant(1e6),
        snapshot_download_time_dist=Constant(60), spawn_dist=Constant(300),
    )


@pytest.mark.parametrize("n", [3, 4, 5, 7, 9])
def test_markov_uses_the_rate_for_this_rsm_size(n):
    measured = measured_raft_protocol()
    rf = measured.election_time_dist.size_for(n)
    equivalent = RaftLikeProtocol(election_time_dist=Exponential(rate=1.0 / AUDITED_MEAN_S[rf]))
    strategy = NodeReplacementStrategy(failure_timeout=Seconds(hours(1)))
    got = markov_analyze([_config()] * n, measured, strategy, QualityLevel.SIMPLIFIED)
    want = markov_analyze([_config()] * n, equivalent, strategy, QualityLevel.SIMPLIFIED)
    assert got.availability == pytest.approx(want.availability, rel=1e-12, abs=1e-15)


def _cluster(n, config):
    return ClusterState(nodes={f"n{i}": NodeState(f"n{i}", config) for i in range(n)},
                        network=NetworkState(), target_cluster_size=n)


@pytest.mark.parametrize("n,rf", [(3, 3), (4, 3), (5, 5), (6, 5), (7, 7), (9, 7)])
def test_rust_job_carries_the_law_for_this_rsm_size(n, rf):
    job = build_job(_cluster(n, _config()), NoOpStrategy(), measured_raft_protocol(),
                    num_simulations=1, max_time=60.0, stop_on_data_loss=False, base_seed=1)
    spec = job["protocol"]["election_time_dist"]
    assert spec["type"] == "mixture" and len(spec["components"]) == 3000
    values = {c["dist"]["value"] for c in spec["components"]}
    assert values == profile_values(rf)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_python_simulator_samples_the_law_for_this_rsm_size(n):
    protocol = measured_raft_protocol()
    cluster = _cluster(n, _config())
    rng = np.random.default_rng(5)
    support = profile_values(n)
    for _ in range(50):
        event = protocol._start_election(cluster, rng)[0]
        assert float(event.time) - cluster.current_time in support


@pytest.mark.parametrize("n", [3, 5])
def test_rust_monte_carlo_downtime_per_election_matches_the_selected_law(n):
    """End to end through the Rust engine: frequent single failures with 0.1 s recovery, so nearly
    all unavailability is elections and downtime per election must be that size's mean. (Longer
    recovery adds RF3 quorum-loss downtime from overlapping failures, which is not an election.)"""
    from powder.mc_backend import run_monte_carlo
    binary = ROOT / "rust/target/release/powder-mc"
    if not binary.is_file():
        pytest.skip("build the release powder-mc binary for this integration test")
    horizon = days(1)
    result = run_monte_carlo(_cluster(n, _config(failure_mean_s=hours(1), recovery_s=0.1)), NoOpStrategy(),
                             measured_raft_protocol(), num_simulations=400, max_time=horizon,
                             stop_on_data_loss=False, seed=11)
    downtime = (1 - np.asarray(result.availability_samples)).sum() * horizon
    elections = float(np.sum(result.leader_election_samples))
    assert elections > 5_000
    assert downtime / elections == pytest.approx(AUDITED_MEAN_S[n], rel=0.01)


def test_centroid_cache_for_a_size_dependent_law_is_kept_apart(tmp_path):
    path = tmp_path / "centroid-1x.json"
    legacy = CentroidTable([], {}, [], {}, RaftLikeProtocol(election_time_dist=Exponential(0.2)), None,
                           horizon_s=1.0, cache_path=path)
    measured = CentroidTable([], {}, [], {}, measured_raft_protocol(), None, horizon_s=1.0, cache_path=path)
    assert legacy.cache_path == path
    assert measured.cache_path.parent.name.startswith("election-by-size-")
    assert measured.cache_path.name == path.name and measured.cache_path.parent.parent == tmp_path


def test_figure_pipeline_defaults_to_the_measured_law():
    import importlib.util
    spec = importlib.util.spec_from_file_location("figs_common_under_test", ROOT / "scripts/figs/common.py")
    common = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = common  # dataclasses resolve annotations through sys.modules
    try:
        spec.loader.exec_module(common)
    finally:
        sys.modules.pop(spec.name, None)
    assert isinstance(common.protocol().election_time_dist, ElectionTimesByRSMSize)
    assert common.protocol(legacy_exponential=True).election_rate == pytest.approx(0.2)
    assert common.protocol(1.0).election_time_dist.mean == pytest.approx(1.6)  # timeout what-if unchanged
