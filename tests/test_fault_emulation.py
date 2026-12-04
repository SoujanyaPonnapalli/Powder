"""Failure-emulator schedules (docs/plans/exec-08-failure-emulator.md): reproducible per machine from its own seed."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from powder.faults import FaultLibrary
from powder.faults import catalogue as C
from powder.faults import emulation as E
from powder.faults.trace import FaultEvent, scenario_events

CATALOGUE = "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
SCENARIO = "scenario/canonical-central-az-aware@v3"
LIB = FaultLibrary.load()
CAT = C.load(Path(__file__).resolve().parents[1] / CATALOGUE)
MACHINES = {m["id"]: m for m in CAT["machines"]}
SPOT = next(m for m in CAT["machines"] if "spot_interrupt" in m["causes"])
ON_DEMAND = CAT["machines"][0]
HOUR = 3600.0


def sched(machine, seed=None, *, node="tikv-1", run_seed=7, horizon=6 * HOUR, scale=3000.0, **kw):
    return E.machine_schedule(LIB, CAT, node=node, role="tikv", region=machine["region"], zone=machine["az"],
                              machine_id=machine["id"], run_seed=run_seed, seed=seed, scenario_id=SCENARIO,
                              horizon_s=horizon, rate_scale=scale, **kw)


def host_only(s):
    return [e for e in s["events"] if e["kind"] in E.HOST_KINDS]


def test_same_inputs_give_the_same_schedule_and_it_verifies_from_its_header():
    a, b = sched(SPOT), sched(SPOT)
    assert E.dumps(a) == E.dumps(b) and a["actions"]
    assert E.verify(E.dumps(a), LIB, CAT)
    tampered = E.dumps(a).replace(str(a["header"]["node_seed"]), str(a["header"]["node_seed"] + 1))
    assert not E.verify(tampered, LIB, CAT)


def test_host_events_are_a_function_of_the_profile_and_the_node_seed_only():
    # same machine and seed under another slot name and run seed: identical host faults
    a, b = sched(SPOT, 12345, node="tikv-1", run_seed=1), sched(SPOT, 12345, node="systikv-9", run_seed=99)
    assert host_only(a) == host_only(b) and host_only(a)
    # another seed or another machine: different faults
    assert host_only(sched(SPOT, 12346)) != host_only(a)
    assert host_only(sched(ON_DEMAND, 12345, scale=3e4)) != host_only(a)


def test_default_node_seed_depends_on_run_seed_and_slot():
    assert E.node_seed(1, "tikv-1") == E.node_seed(1, "tikv-1")
    assert len({E.node_seed(1, "tikv-1"), E.node_seed(2, "tikv-1"), E.node_seed(1, "tikv-2")}) == 3
    assert sched(SPOT)["header"]["node_seed"] == E.node_seed(7, "tikv-1")


def test_permanent_failure_ends_the_machine_and_drops_the_replacement_events():
    seen = 0
    for seed in range(40):
        s = sched(SPOT, seed, horizon=24 * HOUR)
        ev = host_only(s)
        perms = [e for e in ev if e["kind"] == "permanent"]
        if not perms:
            continue
        seen += 1
        assert len(perms) == 1 and ev[-1] == perms[0]              # nothing after it
        fails = [a for a in s["actions"] if a["action"] == "fail"]
        assert len(fails) == 1 and fails[0]["t"] == perms[0]["start"]
        assert not [a for a in s["actions"] if a["action"] in ("stop", "start") and a["t"] > fails[0]["t"]]
    assert seen >= 5


def test_rate_scale_multiplies_every_hazard():
    m = E.scaled_machine(SPOT, 10.0)
    base, scaled = C.horizon_rates(SPOT, 720), C.horizon_rates(m, 720)
    assert scaled == pytest.approx({c: 10 * r for c, r in base.items()})
    assert E.scaled_machine(SPOT, 1.0) is SPOT and C.horizon_rates(SPOT, 720) == base   # input untouched
    with pytest.raises(ValueError):
        E.scaled_machine(SPOT, 0.0)


def test_stay_down_is_the_only_permanent_mode():
    with pytest.raises(ValueError, match="respawn"):
        sched(SPOT, permanent="respawn")


def ev(kind, start, dur, cause="sw"):
    return FaultEvent("n", "r", "m", kind, cause, start, dur)


def test_actions_merge_overlaps_and_never_restart_after_a_permanent_failure():
    events = [ev("transient", 10, 20), ev("planned", 25, 10, "planned"), ev("transient", 50, 100),
              ev("permanent", 80, None, "disk"), ev("region", 5, 200, "region"), ev("global", 100, 10, "global")]
    acts = [(a["t"], a["action"]) for a in E.actions(events, 1000, host=True)]
    assert acts == [(5, "isolate"), (10, "stop"), (35, "start"), (50, "stop"), (80, "fail"), (205, "unisolate")]
    # recoveries past the horizon are left to the restore step
    assert [a["action"] for a in E.actions([ev("transient", 10, 100)], 50, host=True)] == ["stop"]
    # nodes without a machine only get isolation
    assert [a["action"] for a in E.actions(events, 1000, host=False)] == ["isolate", "unisolate"]


def test_shared_outages_match_the_simulator_draws_and_are_per_region():
    horizon = 300 * 8766 * HOUR                       # long enough for a few region outages at the real rates
    regions = ["us-east-1", "us-west-2"]
    mine = [e for e in E.shared_outages(LIB, SCENARIO, regions, [], horizon, 5) if e.kind in ("region", "global")]
    slots = {f"s{i}": ("m", r) for i, r in enumerate(regions)}
    lvl = LIB.get(SCENARIO, "scenario").get("level", "central")
    theirs = sorted((e for e in scenario_events(LIB, SCENARIO, slots, horizon, 5, lvl) if e.kind != "planned"),
                    key=lambda e: (e.start, e.kind, e.region))
    assert mine == theirs and len(mine) >= 10
    # a region's outages do not depend on which other regions are present
    alone = [e for e in E.shared_outages(LIB, SCENARIO, ["us-east-1"], [], horizon, 5) if e.region == "us-east-1"]
    assert alone == [e for e in mine if e.region == "us-east-1"]


def test_az_outages_hit_only_nodes_in_that_az():
    e = FaultEvent("*", "us-east-1:az1", "*", "az", "az", 1, 2)
    assert E.affects(e, "us-east-1", "us-east-1:az1")
    assert not E.affects(e, "us-east-1", "us-east-1:az2") and not E.affects(e, "us-east-1", "")


def test_header_records_what_is_needed_to_reproduce():
    h = sched(SPOT)["header"]
    for k in ("node", "machine", "region", "zone", "node_seed", "run_seed", "scenario", "horizon_s", "rate_scale",
              "permanent", "catalogue_digest", "library_hashes"):
        assert k in h
    assert set(h["library_hashes"]) >= {SCENARIO, "planned_downtime/ford10-rate"}
    assert math.isfinite(h["horizon_s"])


def test_gradient_table_rates_follow_the_fault_rate_scale():
    from scripts.export_pd_oracle_scores import machine_rates
    base = machine_rates(CAT, {ON_DEMAND["id"]}, scenario=SCENARIO)[ON_DEMAND["id"]][0]
    fast = machine_rates(CAT, {ON_DEMAND["id"]}, scenario=SCENARIO, rate_scale=60)[ON_DEMAND["id"]][0]
    assert fast.failure_rate == pytest.approx(60 * base.failure_rate, rel=1e-6)
    assert fast.data_loss_rate == pytest.approx(60 * base.data_loss_rate, rel=1e-6)
    assert fast.recovery_rate == pytest.approx(base.recovery_rate, rel=1e-6)    # durations unchanged
