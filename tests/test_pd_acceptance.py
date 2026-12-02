"""PD acceptance checks and the ILP's majority rule and data band (live plan §6)."""

from __future__ import annotations

import pytest

from powder.deploy.pd_acceptance import check, majority_ok, region_score_v2, tolerance

REGION = {"a1": "a", "a2": "a", "a3": "a", "b1": "b", "b2": "b", "c1": "c", "c2": "c", "d1": "d"}


def test_majority_rule():
    assert majority_ok(("a1", "b1", "c1"), REGION)
    assert not majority_ok(("a1", "a2", "c1"), REGION)
    assert majority_ok(("a1", "a2", "b1", "b2", "c1"), REGION)
    assert not majority_ok(("a1", "a2", "a3", "b1", "c1"), REGION)


def test_tolerance_and_score_follow_pd():
    assert tolerance(100, 0.096) == pytest.approx(1.0 * 0.096)       # max(1, 0.5) Regions
    assert tolerance(1000, 0.096) == pytest.approx(5.0 * 0.096)      # 0.005 x 1000
    # with the same free space the score is proportional to the data (factor ~1.16 on a 95%-free 1.8 TB disk)
    assert region_score_v2(200, 1800, 1700, 100) == pytest.approx(2 * region_score_v2(100, 1800, 1700, 100))
    assert 1.0 < region_score_v2(100, 1800, 1700, 100) / 100 < 1.3
    assert region_score_v2(100, 1800, 30, 1770) > 1e9                # below F: free space dominates


def test_check_reports_majority_and_balance_violations_per_group():
    placements = {f"s{i}": ("a1", "b1", "c1") for i in range(5)} | {"bad": ("a1", "a2", "b1")}
    report = check(placements, REGION, stores=["a1", "a2", "b1", "b2", "c1"])
    assert report.majority_violations == ["bad"]
    assert any(v[1] in ("a1", "b1") and v[2] == "b2" for v in report.balance_violations)  # 6 shards vs none
    balanced = {f"s{i}": (("a1", "b1", "c1") if i % 2 else ("a2", "b2", "c2")) for i in range(4)}
    assert check(balanced, REGION).ok
    groups = {"a1": "system", "b1": "system", "c1": "system"}
    split = {"sys": ("a1", "b1", "c1"), "u": ("a2", "b2", "c2")}
    assert check(split, REGION, group_of=groups, sizes={"sys": 1, "u": 1}).ok


gp = pytest.importorskip("gurobipy")


def _solve(**kwargs):
    from powder.faults.gurobi_ilp import TransitionProblem, solve_transition_gurobi
    from powder.faults.transition_costs import ShardSpec
    from powder.placement_optimizer import PlacementCandidate

    loc = {m: (r, r + "z") for m, r in REGION.items()}
    cands = [PlacementCandidate("same-region", ("a1", "a2", "b1"), 0.99999, 0.3),
             PlacementCandidate("spread", ("a3", "b2", "c1"), 0.999, 0.3),
             PlacementCandidate("spread2", ("a1", "b1", "c2"), 0.998, 0.3)]
    shards = tuple(ShardSpec(s, 0.0, 10.0, ()) for s in ("s1", "s2"))
    problem = TransitionProblem(shards, loc, lambda *a: 0.0, lambda *a: 0.0, 24.0)
    return solve_transition_gurobi(cands, {m: 0.1 for m in loc}, capacity=2, budget=None, transition=problem,
                                   **kwargs)


def test_ilp_majority_rule_drops_quorum_breaking_candidates():
    free = _solve()
    assert any(p == ("a1", "a2", "b1") for _, p in free.shard_placements)
    ruled = _solve(majority_rule=True)
    assert all(p != ("a1", "a2", "b1") for _, p in ruled.shard_placements)


def test_ilp_data_band_keeps_active_machines_balanced():
    banded = _solve(majority_rule=True, data_band_gb=0.0)
    loads: dict[str, float] = {}
    for _, p in banded.shard_placements:
        for m in p:
            loads[m] = loads.get(m, 0.0) + 10.0
    assert max(loads.values()) - min(loads.values()) <= 1e-6
