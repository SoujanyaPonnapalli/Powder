"""Rust engine: periodic planned downtime and restart delay (docs/plans/exec-09-mc-match.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from powder.faults import FaultLibrary
from powder.faults.dists import from_spec
from powder.faults.emulation import _scaled_planned
from powder.faults.planned_downtime import _gap_bound
from powder.faults.planned_downtime import schedule as planned_schedule
from powder.faults.schema import pick
from powder.simulation import NodeReplacementStrategy, RaftLikeProtocol
from powder.simulation.distributions import Constant, Exponential
from powder.simulation.node import NodeConfig

pytest.importorskip("powder.mc_backend")
from powder.faults.mc_scoring import node_config_batch_sampler  # noqa: E402

LIB = FaultLibrary.load()
PD = LIB.get("planned_downtime/ford10-rate", "planned_downtime")
NEVER = Exponential(1e-30)
H = 12 * 3600.0


def planned_laws(scale: float):
    prof = _scaled_planned(PD, scale)
    period = from_spec(prof["period"])
    duration = from_spec(pick(prof["duration"], "central", "duration"))
    return prof, period, duration


def node(period=None, duration=None, gap=0.0, *, failure=NEVER, recovery=Constant(1.0), delay=0.0):
    return NodeConfig(region="r", cost_per_hour=0.0, failure_dist=failure, recovery_dist=recovery,
                      data_loss_dist=NEVER, log_replay_rate_dist=Constant(1e12),
                      snapshot_download_time_dist=Constant(1.0), spawn_dist=Constant(1.0),
                      planned_period=period, planned_duration=duration, planned_gap_max=gap, restart_delay=delay)


def emulator_down_fraction(prof, horizon, seeds):
    fr = []
    for s in range(seeds):
        ev = planned_schedule(["n"], horizon, prof, np.random.default_rng(s), level="central")
        fr.append(sum(min(e.end, horizon) - e.start for e in ev) / horizon)
    return float(np.mean(fr)), float(np.std(fr) / math.sqrt(seeds))


def test_planned_windows_match_the_emulator_at_60x():
    prof, period, duration = planned_laws(60.0)
    want, want_se = emulator_down_fraction(prof, H, 20_000)
    proto = RaftLikeProtocol(election_time_dist=Constant(0.0))
    strat = NodeReplacementStrategy(failure_timeout=1e12)
    s = node_config_batch_sampler([node(period, duration, _gap_bound(period))], proto, strat, horizon_s=H)(200_000, 7)
    got, got_se = 1 - s.mean, s.sample_std / math.sqrt(s.count)
    assert want > 0.005                                        # ~2% of the time down at 60x
    assert abs(got - want) < 4 * math.hypot(want_se, got_se), (got, want)


def test_restart_delay_extends_every_outage():
    lam, rec, delay = 1 / 3600.0, 100.0, 50.0
    proto = RaftLikeProtocol(election_time_dist=Constant(0.0))
    strat = NodeReplacementStrategy(failure_timeout=1e12)
    horizon = 200 * 3600.0
    s = node_config_batch_sampler([node(failure=Exponential(lam), recovery=Constant(rec), delay=delay)], proto,
                                  strat, horizon_s=horizon)(20_000, 3)
    down = rec + delay
    want = (lam * down) / (1 + lam * down)                    # renewal: up ~ Exp(lam), down = rec + delay
    assert abs((1 - s.mean) - want) < 0.05 * want


def test_job_format_unchanged_without_the_new_fields():
    from powder.mc_jobs import node_config_spec
    spec = node_config_spec(node())
    assert "planned" not in spec and "restart_delay" not in spec
    _, period, duration = planned_laws(60.0)
    spec = node_config_spec(node(period, duration, 123.0, delay=2.5))
    assert spec["planned"]["gap_max"] == 123.0 and spec["restart_delay"] == 2.5
    with pytest.raises(ValueError):
        node_config_spec(node(period, None, 1.0))


def test_shared_machine_streams_give_identical_windows():
    from powder.faults.joint_mc import joint_availability
    _, period, duration = planned_laws(60.0)
    cfg = node(period, duration, _gap_bound(period))

    class M:
        def __init__(self, c):
            self.node_config = c
    by_id = {"a": M(cfg), "b": M(node(failure=NEVER)), "c": M(node(failure=NEVER))}
    proto = RaftLikeProtocol(election_time_dist=Constant(0.0))
    strat = NodeReplacementStrategy(failure_timeout=1e12)
    # two single-replica RSMs on machine a: same windows in every run, so per-run availability is identical
    out = joint_availability([["a"], ["a"]], [], by_id, proto, strat, H, None, runs=4_000, threads=1, seed=5)
    assert out["user_availability"] < 1.0
    # both RSMs are down in exactly the same windows: "all users up" equals each one's own availability
    assert out["all_users_up"] == pytest.approx(out["user_availability"], abs=1e-12)
    # control: two RSMs on different machines with the same law are down at different times
    by_id["d"] = M(cfg)
    ind = joint_availability([["a"], ["d"]], [], by_id, proto, strat, H, None, runs=4_000, threads=1, seed=5)
    assert ind["all_users_up"] < ind["user_availability"] - 1e-4
