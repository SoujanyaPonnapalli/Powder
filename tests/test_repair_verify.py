"""After-repair verification and local plan repair (docs/plans/tidb-pd-gradient-repair.md §4), with fake MC samplers."""

from __future__ import annotations

import json
import os

import pytest

gp = pytest.importorskip("gurobipy")

from powder.deploy.pd_gradients import (GradientTable, ReloadingTable, RepairWaveCap, update_gradient_table,
                                        write_table)
from powder.deploy.pd_oracle import StoreSignature
from powder.deploy.repair_verify import (Certifier, FleetState, FleetTargets, affected_shards, check_fleet,
                                         double_moves, local_search, pd_move_commands, repair_plan, single_moves)
from powder.faults.mc_scoring import BatchSummary, MCScoringConfig
from powder.faults.transition_costs import ShardSpec
from powder.markov_builders.common import ExtractedRates
from powder.simulation import Exponential, RaftLikeProtocol

CONFIG = MCScoringConfig(target_nines=5.0, min_runs=100_000, batch_runs=100_000, max_runs=200_000)
# Per-machine "badness" in ppm: a placement's fake availability is 1 - sum(badness) * 1e-6.
BAD = {"a1": 50, "a2": 40, "a3": 5, "a4": 1, "b1": 30, "b2": 20, "b3": 2, "c1": 30, "c2": 25, "c3": 3}
LOC = {m: (f"r-{m[0]}", f"z-{m[0]}") for m in BAD}


def fake_sampler(calls):
    def sampler_for(placement):
        calls.append(placement)
        mean = 1.0 - sum(BAD[m] for m in placement) * 1e-6

        def sample(count, seed):
            return BatchSummary(count, mean, 1e-5)
        return sample
    return sampler_for


def state(placements):
    shards = tuple(ShardSpec(s, 0.0, 10.0, tuple(p)) for s, p in placements.items())
    return FleetState(shards, {m: 0.1 for m in BAD}, LOC, lambda a, b, same: 0.0, lambda a, b: 0.0, 24.0)


FAILED = {"a3"}  # the machine whose failure triggered the repair is not eligible


def same_region(machine, placement):
    return [m for m in BAD if m[0] == machine[0] and m not in placement and m not in FAILED]


def stored(placements):
    return {tuple(sorted(p)): 1.0 - sum(BAD[m] for m in p) * 1e-6 for p in placements.values()}


BEFORE = {"r1": ("a3", "b3", "c3"), "r2": ("a4", "b2", "c2")}


def test_affected_shards_are_changed_or_waiting():
    after = dict(BEFORE, r1=("a1", "b3", "c3"))
    assert affected_shards(BEFORE, after) == {"r1"}
    assert affected_shards(BEFORE, after, waiting=["r2"]) == {"r1", "r2"}
    with pytest.raises(ValueError):
        affected_shards(BEFORE, {"r1": BEFORE["r1"]})


def test_certifier_caches_and_uses_the_lower_bound():
    calls = []
    cert = Certifier(fake_sampler(calls), CONFIG)
    a = cert.certify(("c3", "a3", "b3"))
    b = cert.certify(("a3", "b3", "c3"))
    assert a is b and len(calls) == 1
    assert a.availability <= a.decision.availability


def test_fleet_check_passes_when_the_repaired_region_still_meets_the_fleet_cap():
    after = dict(BEFORE, r1=("a2", "b3", "c3"))            # repair landed on a2 (40 ppm)
    s = state(after)
    cert = Certifier(fake_sampler([]), CONFIG)
    loose = FleetTargets(capacity=1, budget=None, max_unavailability_ppm=200)
    ok = check_fleet(s, loose, {"r1"}, cert, stored(BEFORE))
    assert ok.ok and set(ok.certified) == {"r1"}
    # r1 = 40 + 2 + 3 = 45 ppm, r2 = 1 + 20 + 25 = 46 ppm: 91 ppm in total.
    tight = FleetTargets(capacity=1, budget=None, max_unavailability_ppm=80)
    assert not check_fleet(s, tight, {"r1"}, cert, stored(BEFORE)).ok


def test_local_fix_moves_only_the_affected_region():
    after = dict(BEFORE, r1=("a1", "b3", "c3"))            # PD put r1 on a1: 55 ppm + r2's 46 ppm = 101 > 95
    s = state(after)
    targets = FleetTargets(capacity=1, budget=None, max_unavailability_ppm=95)
    cert = Certifier(fake_sampler([]), CONFIG)
    decision = repair_plan(s, targets, {"r1"}, cert, stored(BEFORE), same_region, local_search_budget_s=60)
    # Moving a1 -> a2 gives 45 + 46 = 91 ppm. r2 could also improve (b2 -> b1 is worse, but it is pinned anyway).
    assert decision.status == "local_fix" and not decision.check.ok
    assert decision.moves == {"r1": (("a1", "b3", "c3"), ("a2", "b3", "c3"))}
    cmds = pd_move_commands(decision, {"r1": 101}, {m: i + 1 for i, m in enumerate(sorted(BAD))}, LOC)
    assert len(cmds) == 1 and "transfer-peer 101" in cmds[0]


def test_escalates_when_no_local_alternative_fits():
    after = dict(BEFORE, r1=("a1", "b3", "c3"))
    s = state(after)
    targets = FleetTargets(capacity=1, budget=None, max_unavailability_ppm=10)
    called = []
    decision = repair_plan(s, targets, {"r1"}, Certifier(fake_sampler([]), CONFIG), stored(BEFORE), same_region,
                           global_solve=lambda st: called.append(st) or "global")
    assert decision.status == "escalate" and decision.global_result == "global" and len(called) == 1


def test_local_search_respects_the_time_budget_and_move_rounds():
    s = state(dict(BEFORE, r1=("a1", "b3", "c3")))
    ticks = iter(range(1000))
    result = local_search(s, {"r1"}, Certifier(fake_sampler([]), CONFIG), same_region, budget_s=3.5,
                          clock=lambda: next(ticks))
    assert not result.exhausted and result.evaluated == 3
    full = local_search(s, {"r1"}, Certifier(fake_sampler([]), CONFIG), same_region, budget_s=1e9, max_moves=1)
    assert full.exhausted and full.evaluated == len(single_moves(("a1", "b3", "c3"), same_region))
    doubles = double_moves(("a1", "b3", "c3"), same_region)
    assert doubles and all(len(set(d) & {"a1", "b3", "c3"}) == 1 for d in doubles)
    assert not any("a3" in d for d in doubles + single_moves(("a1", "b3", "c3"), same_region))


def test_composed_targets_need_the_stored_trajectory():
    s = state(BEFORE)
    with pytest.raises(ValueError, match="timeline provider"):
        check_fleet(s, FleetTargets(capacity=1, budget=None, min_full_access=0.99), {"r1"},
                    Certifier(fake_sampler([]), CONFIG), stored(BEFORE))


def _rates(failure):
    return ExtractedRates(failure, 7.4e-4, 7.6e-9, 1 / 120.0, 0.116, 1 / 600.0)


def _labels(i):
    return StoreSignature("c", "us-east-1", "us-east-1a", f"h{i}")


def test_update_adds_new_placements_and_the_server_table_reloads(tmp_path):
    proto = RaftLikeProtocol(election_time_dist=Exponential(0.2))
    rates = {i: _rates(1.65e-7 * (1 + 0.1 * i)) for i in range(1, 8)}
    labels = {i: _labels(i) for i in rates}
    from powder.deploy.pd_gradients import build_gradient_table
    table = build_gradient_table([[1, 2, 3]], rates, labels, {}, protocol=proto, model_id="m",
                                 cap=RepairWaveCap(min_cap=1, fraction=0.01))
    updated, added = update_gradient_table(table, [[1, 2, 3], [1, 2, 4]], rates, labels, {}, protocol=proto)
    assert added == 1 and {e.placement for e in updated.slots} == {(1, 2, 3), (1, 2, 4)}
    assert update_gradient_table(updated, [[1, 2, 4]], rates, labels, {}, protocol=proto)[1] == 0
    path = tmp_path / "t.json"
    write_table(table, path)
    served = ReloadingTable(path)

    def req(old, peers, region):
        sig = lambda i: vars(labels[i])
        return {"version": 1, "model_id": "m", "event": "replace", "region_id": region,
                "epoch": {"version": 1, "conf_ver": 1}, "old_store_id": old,
                "peers": [{"store_id": i, "labels": sig(i), "role": "voter", "witness": False} for i in peers],
                "candidates": [{"store_id": i, "labels": sig(i), "region_score": 0} for i in (5, 6, 7)]}
    assert served.recommend(req(1, (1, 2, 4), 9))["reason"] == "no_gradient_entry"  # survivors (2, 4) are new
    write_table(updated, path)
    os.utime(path, ns=(1, served._mtime + 1))
    assert served.recommend(req(1, (1, 2, 4), 9))["store_id"] in (5, 6, 7)
    assert isinstance(served.table, GradientTable) and served.table.cap is not None
    path.write_text("{broken")
    os.utime(path, ns=(1, served._mtime + 1))
    assert served.recommend(req(1, (1, 2, 4), 10))["store_id"] in (5, 6, 7) and served.reload_errors == 1


def test_joint_timeline_provider_reuses_the_stored_trajectory():
    from powder.deploy.repair_verify import joint_timeline_provider

    job = {"mode": "joint", "hosts": {m: {"region": LOC[m][0], "az": LOC[m][1]} for m in BAD},
           "events": [{"time": 5, "scope": "host", "target": "a1", "down": True}], "shards": {}, "selected": {}}
    seen = []

    def replay(j):
        seen.append(j)
        cands = {s: [{"machine_ids": p, "local_ok": [True, "a1" not in p]} for p in menu]
                 for s, menu in j["shards"].items()}
        return {"timeline": {"seconds": [5.0, 5.0], "global_ok": [True, True], "candidates": cands}}

    provider = joint_timeline_provider(job, replay)
    timeline = provider({"r1": {("a1", "b3", "c3"), ("a2", "b3", "c3")}, "r2": {("a4", "b2", "c2")}})
    assert seen[0]["events"] == job["events"] and job["shards"] == {}  # stored job untouched
    assert timeline.candidate_access("r1", ("a1", "b3", "c3")) == pytest.approx(0.5)
    assert timeline.candidate_access("r1", ("a2", "b3", "c3")) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="outside the stored trajectory"):
        provider({"r1": {("zz", "b3", "c3")}})
    # The composed fleet check uses the replayed masks: full access with r1 on a1 is 50%.
    s = state(dict(BEFORE, r1=("a1", "b3", "c3")))
    cert = Certifier(fake_sampler([]), CONFIG)
    bad = check_fleet(s, FleetTargets(capacity=1, budget=None, min_full_access=0.9), {"r1"}, cert, stored(BEFORE),
                      timeline_for=provider)
    assert not bad.ok
    fix = repair_plan(s, FleetTargets(capacity=1, budget=None, min_full_access=0.9), {"r1"}, cert, stored(BEFORE),
                      same_region, max_moves=1, timeline_for=provider)
    assert fix.status == "local_fix" and "a1" not in fix.moves["r1"][1]


def test_restricted_ilp_prefers_the_fewest_moves():
    # Both Regions changed; one move (r1: a1 -> a2) already meets the target, so r2 must not move as well.
    after = {"r1": ("a1", "b3", "c3"), "r2": ("a4", "b2", "c2")}
    s = state(after)
    targets = FleetTargets(capacity=1, budget=None, max_unavailability_ppm=95)
    decision = repair_plan(s, targets, {"r1", "r2"}, Certifier(fake_sampler([]), CONFIG), stored(BEFORE), same_region)
    assert decision.status == "local_fix" and list(decision.moves) == ["r1"]
