"""Named-shard unique-machine MILP, including running and moving costs."""

import pytest

gp = pytest.importorskip("gurobipy")

from powder.faults.gurobi_ilp import TransitionProblem, solve_transition_gurobi
from powder.faults.transition_costs import ShardSpec
from powder.placement_optimizer import PlacementCandidate


def problem(shards, loc, *, horizon=10, cap=None, cross=0.02):
    def traffic(src, dst, same_az):
        return 0 if same_az else (0.01 if src == dst else cross)

    def migration(src, dst):
        return cross if src != dst else 0

    return TransitionProblem(tuple(shards), loc, traffic, migration, horizon, cap)


LOC = {"a": ("r1", "z1"), "b": ("r1", "z1"), "c": ("r1", "z1"),
       "d": ("r2", "z2")}
OLD = PlacementCandidate("old", ("a", "b", "c"), 0.9, 3)
NEW = PlacementCandidate("new", ("a", "b", "d"), 0.99, 3)


def test_cap_and_hourly_budget_include_migration_without_new_machine_premium():
    shard = ShardSpec("s", 0.0, 100, OLD.machine_ids)
    prices = {m: 0.1 for m in LOC}
    stay = solve_transition_gurobi([OLD, NEW], prices, capacity=1, budget=None,
                                   transition=problem([shard], LOC, cap=0))
    assert stay.shard_placements == (("s", OLD.machine_ids),)
    assert stay.replica_moves == 0 and stay.migration_usd == 0
    assert stay.total_cost_per_hour == pytest.approx(0.3)

    # The new fleet costs the same $/h, but its $2 copy is $0.20/h over 10h.
    capped = solve_transition_gurobi([OLD, NEW], prices, capacity=1, budget=0.4,
                                     transition=problem([shard], LOC, cap=1))
    assert capped.shard_placements == (("s", OLD.machine_ids),)
    switched = solve_transition_gurobi([OLD, NEW], prices, capacity=1, budget=0.5,
                                       transition=problem([shard], LOC, cap=1))
    assert switched.shard_placements == (("s", NEW.machine_ids),)
    assert switched.machine_cost_per_hour == pytest.approx(0.3)
    assert switched.migration_usd == pytest.approx(2.0)
    assert switched.gb_moved == 100 and switched.replica_moves == 1
    assert switched.total_cost_per_hour == pytest.approx(0.5)


def test_minimum_cost_switches_only_when_horizon_pays_for_copy():
    shard = ShardSpec("s", 0, 100, OLD.machine_ids)
    equally_reliable = [PlacementCandidate("old", OLD.machine_ids, 0.99, 3),
                        PlacementCandidate("new", NEW.machine_ids, 0.99, 2.1)]
    prices = {"a": 1, "b": 1, "c": 1, "d": 0.1}
    def solve(h):
        return solve_transition_gurobi(equally_reliable, prices, capacity=1, budget=None,
                                       transition=problem([shard], LOC, horizon=h, cap=1),
                                       minimize_cost=True, max_unavailability_ppm=10_000)
    assert solve(1).shard_placements[0][1] == OLD.machine_ids
    assert solve(10).shard_placements[0][1] == NEW.machine_ids


def test_shard_specific_traffic_assignment_respects_machine_capacity():
    loc = {"a": ("r1", "z1"), "b": ("r1", "z1"), "c": ("r2", "z2"),
           "d": ("r1", "z1")}
    candidates = [PlacementCandidate("expensive-traffic", ("a", "b", "c"), 0.99, 1.5),
                  PlacementCandidate("free-traffic", ("a", "b", "d"), 0.99, 1.5)]
    shards = [ShardSpec("hot", 0.01, 100, candidates[0].machine_ids),
              ShardSpec("cold", 0, 100, candidates[0].machine_ids)]
    result = solve_transition_gurobi(candidates, {m: 0.5 for m in loc}, capacity=2, budget=None,
                                     transition=problem(shards, loc, cap=1), minimize_cost=True,
                                     max_unavailability_ppm=20_000)
    assert dict(result.shard_placements) == {"hot": candidates[1].machine_ids,
                                             "cold": candidates[0].machine_ids}
    assert result.machine_cost_per_hour == pytest.approx(2.0)
    assert result.replication_cost_per_hour == 0


def test_change_cap_counts_assignments_not_newly_activated_fleet_machines():
    shards = [ShardSpec("s0", 0, 100, OLD.machine_ids), ShardSpec("s1", 0, 100, OLD.machine_ids)]
    # d is already used by one shard in the new deployment; switching the other
    # still counts as a second new shard-to-machine assignment.
    result = solve_transition_gurobi([OLD, NEW], {m: 0.1 for m in LOC}, capacity=2,
                                     budget=None, transition=problem(shards, LOC, cap=1))
    assert result.replica_moves == 1
    assert sum(ids == NEW.machine_ids for _, ids in result.shard_placements) == 1
    both = solve_transition_gurobi([OLD, NEW], {m: 0.1 for m in LOC}, capacity=2,
                                   budget=None, transition=problem(shards, LOC, cap=2))
    assert both.replica_moves == 2
    assert sum(ids == NEW.machine_ids for _, ids in both.shard_placements) == 2


def test_invalid_transition_inputs_and_infeasible_budget():
    shard = ShardSpec("s", 0, 100, OLD.machine_ids)
    prices = {m: 0.1 for m in LOC}
    with pytest.raises(ValueError, match="movement cap requires old"):
        solve_transition_gurobi([OLD], prices, capacity=1, budget=None,
                                transition=problem([ShardSpec("s", 0, 100, ())], LOC, cap=0))
    with pytest.raises(ValueError, match="horizon_h"):
        solve_transition_gurobi([OLD], prices, capacity=1, budget=None,
                                transition=problem([shard], LOC, horizon=0))
    result = solve_transition_gurobi([OLD, NEW], prices, capacity=1, budget=0.1,
                                     transition=problem([shard], LOC, cap=0))
    assert result.status == "infeasible" and not result.selected


LOC2 = {m: ("r1", "z1") for m in "abcdefgh"}


def _solve_local(candidates, shards, alternatives, **kwargs):
    from powder.faults.gurobi_ilp import local_repair_menus

    return solve_transition_gurobi(candidates, {m: 0.1 for m in LOC2}, capacity=1, budget=None,
                                   transition=problem(shards, LOC2), shard_menus=local_repair_menus(shards, alternatives),
                                   **kwargs)


def test_pinned_shard_never_moves_but_still_uses_capacity():
    s1_old = PlacementCandidate("s1-old", ("a", "b", "c"), 0.99, 0.3)
    s1_better = PlacementCandidate("s1-better", ("b", "c", "h"), 0.9999, 0.3)
    s2_old = PlacementCandidate("s2-old", ("d", "e", "f"), 0.9, 0.3)
    s2_needs_a = PlacementCandidate("s2-a", ("a", "e", "f"), 0.9999, 0.3)
    s2_ok = PlacementCandidate("s2-g", ("d", "e", "g"), 0.999, 0.3)
    cands = [s1_old, s1_better, s2_old, s2_needs_a, s2_ok]
    shards = [ShardSpec("s1", 0, 10, s1_old.machine_ids), ShardSpec("s2", 0, 10, s2_old.machine_ids)]
    free = solve_transition_gurobi(cands, {m: 0.1 for m in LOC2}, capacity=1, budget=None,
                                   transition=problem(shards, LOC2))
    assert dict(free.shard_placements)["s1"] == s1_better.machine_ids  # unrestricted, s1 would move
    local = _solve_local(cands, shards, {"s2": [s2_needs_a.machine_ids, s2_ok.machine_ids]})
    # s1 is pinned on a, b, c; with capacity 1, s2 cannot take a and settles for g.
    assert dict(local.shard_placements) == {"s1": s1_old.machine_ids, "s2": s2_ok.machine_ids}


def test_pinned_shard_counts_toward_the_fleet_unavailability_target():
    s1_old = PlacementCandidate("s1-old", ("a", "b", "c"), 0.999, 0.3)
    s2_old = PlacementCandidate("s2-old", ("d", "e", "f"), 0.99, 0.3)
    s2_cheap = PlacementCandidate("s2-cheap", ("d", "e", "f", "g"), 0.995, 0.4)
    s2_best = PlacementCandidate("s2-best", ("d", "e", "g"), 0.9995, 0.3)
    cands = [s1_old, s2_old, s2_cheap, s2_best]
    shards = [ShardSpec("s1", 0, 10, s1_old.machine_ids), ShardSpec("s2", 0, 10, s2_old.machine_ids)]
    alts = {"s2": [s2_cheap.machine_ids, s2_best.machine_ids]}
    # Fleet cap 1,600 ppm: s1 contributes 1,000, so s2 must reach <= 600 ppm -> only s2-best qualifies.
    tight = _solve_local(cands, shards, alts, minimize_cost=True, max_unavailability_ppm=1_600)
    assert dict(tight.shard_placements) == {"s1": s1_old.machine_ids, "s2": s2_best.machine_ids}
    infeasible = _solve_local(cands, shards, alts, minimize_cost=True, max_unavailability_ppm=1_400)
    assert infeasible.status == "infeasible"


def test_shard_menu_validation():
    from powder.faults.gurobi_ilp import local_repair_menus

    shard = ShardSpec("s", 0, 100, OLD.machine_ids)
    prices = {m: 0.1 for m in LOC}
    kwargs = dict(capacity=1, budget=None, transition=problem([shard], LOC))
    with pytest.raises(ValueError, match="unknown shard"):
        solve_transition_gurobi([OLD, NEW], prices, shard_menus={"x": [OLD.machine_ids]}, **kwargs)
    with pytest.raises(ValueError, match="empty"):
        solve_transition_gurobi([OLD, NEW], prices, shard_menus={"s": []}, **kwargs)
    with pytest.raises(ValueError, match="not a candidate"):
        solve_transition_gurobi([OLD, NEW], prices, shard_menus={"s": [("a", "b", "x")]}, **kwargs)
    pinned = solve_transition_gurobi([OLD, NEW], prices, shard_menus={"s": [tuple(reversed(OLD.machine_ids))]},
                                     **kwargs)
    assert pinned.shard_placements == (("s", OLD.machine_ids),)  # order-insensitive, and NEW is not allowed
    assert local_repair_menus([shard], {}) == {"s": {tuple(sorted(OLD.machine_ids))}}
    with pytest.raises(ValueError, match="unknown shards"):
        local_repair_menus([shard], {"x": [NEW.machine_ids]})
    with pytest.raises(ValueError, match="current placement"):
        local_repair_menus([ShardSpec("s", 0, 100, ())], {})
