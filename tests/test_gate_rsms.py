"""Shared gate RSMs (TiDB schema metadata / system tables) in the fleet ILP and frontier pipeline."""

import math

import pytest

import scripts.pilot_fleet_frontier as P
from powder.faults.mc_scoring import BatchSummary
from powder.placement_optimizer import PlacementCandidate


def test_parse_gate_specs():
    assert P.parse_gate("meta:45") == P.Gate("meta", 45.0, (3, 5, 7))
    assert P.parse_gate("system:0:3,5") == P.Gate("system", 0.0, (3, 5))
    for bad in ("meta", "meta:-1", "meta:45:4", ":45", "meta:45:3:5"):
        with pytest.raises(ValueError):
            P.parse_gate(bad)


def test_compose_and_delta_method():
    assert P.compose(0.999, [0.99, 0.9]) == pytest.approx(0.999 * 0.99 * 0.9)
    v = P.compose_validated({"mean_availability": 0.999, "se": 1e-4},
                            [{"mean_availability": 0.99, "se": 1e-3}])
    mean = 0.999 * 0.99
    assert v["mean_availability"] == pytest.approx(mean)
    assert v["se"] == pytest.approx(math.hypot(1e-4 * mean / 0.999, 1e-3 * mean / 0.99))
    assert v["nines_ci95"][0] < v["nines"] < v["nines_ci95"][1]


def test_gate_scoring_passes_the_threshold_to_the_engine(monkeypatch):
    seen = {}

    def sampler(configs, protocol, strategy, *, horizon_s, network=None, episode_threshold_seconds=None):
        seen["t"] = episode_threshold_seconds
        return lambda count, seed: BatchSummary(count, 0.9999, 0.0)
    monkeypatch.setattr(P, "node_config_batch_sampler", sampler)
    by_id = {m: type("M", (), {"node_config": None})() for m in "abc"}
    ex = P.Exact(by_id, None, None, 1.0, None, 10_000, 2, threshold_s=45.0)
    assert ex(("a", "b", "c")) == pytest.approx(0.9999) and seen["t"] == 45.0
    v = P.validate_gate(("a", "b", "c"), by_id, None, None, 1.0, None, 160_000, 4, 45.0)
    assert v["mean_availability"] == pytest.approx(0.9999) and v["se"] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        P.Exact(by_id, None, None, 1.0, None, 10_000, 2, threshold_s=45.0, is_beta=2.0)


class FakeExact:
    def __init__(self, memo):
        self.memo = {tuple(sorted(k)): v for k, v in memo.items()}

    def __call__(self, ids):
        return self.memo[tuple(sorted(ids))]

    def needs(self, ids):
        return False

    def batch(self, placements):
        raise AssertionError("all placements are scored")


gp = pytest.importorskip("gurobipy")
from powder.faults.gurobi_ilp import solve_unique_cost_gurobi  # noqa: E402

PRICE = {m: 1.0 for m in "abcdefghi"}
USER = PlacementCandidate("u", ("a", "b", "c"), 0.9999, 3.0)


def test_gate_weight_buys_a_reliable_gate_and_bills_its_machines():
    cheap_gate = PlacementCandidate("g0", ("a", "b", "c"), 0.999, 3.0)     # shares the user machines: free
    good_gate = PlacementCandidate("g1", ("d", "e", "f"), 0.999999, 3.0)   # 3 more machines
    # Budget for both: the gate's unavailability counts num_rsms (=2) times, so the reliable gate wins.
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=3, num_rsms=2, budget=6.0, gates=[[cheap_gate, good_gate]])
    assert sol.gate_selected == (good_gate,) and sol.total_cost_per_hour == pytest.approx(6.0)
    # Budget for the user machines only: the gate must share them.
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=3, num_rsms=2, budget=3.0, gates=[[cheap_gate, good_gate]])
    assert sol.gate_selected == (cheap_gate,) and sol.total_cost_per_hour == pytest.approx(3.0)
    # By default gate replicas take no slots (metadata Regions are tiny): a full fleet still hosts the gate.
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=2, num_rsms=2, budget=3.0, gates=[[cheap_gate, good_gate]])
    assert sol.gate_selected == (cheap_gate,)
    # With gate_uses_capacity, capacity 2 leaves no room next to 2 user RSMs, so the gate needs other machines.
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=2, num_rsms=2, budget=None, gates=[[cheap_gate, good_gate]],
                                   gate_uses_capacity=True)
    assert sol.gate_selected == (good_gate,)


def test_min_cost_cap_counts_gate_unavailability_num_rsms_times():
    cheap_gate = PlacementCandidate("g0", ("a", "b", "c"), 0.999, 3.0)
    good_gate = PlacementCandidate("g1", ("d", "e", "f"), 0.999999, 3.0)
    # cap 1000 ppm: user 2 x 100 ppm + gate 2 x 1000 ppm (cheap) is over; the good gate fits.
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=3, num_rsms=2, budget=None, minimize_cost=True,
                                   max_unavailability_ppm=1000.0, gates=[[cheap_gate, good_gate]])
    assert sol.gate_selected == (good_gate,)
    sol = solve_unique_cost_gurobi([USER], PRICE, capacity=3, num_rsms=2, budget=None, minimize_cost=True,
                                   max_unavailability_ppm=3000.0, gates=[[cheap_gate, good_gate]])
    assert sol.gate_selected == (cheap_gate,) and sol.total_cost_per_hour == pytest.approx(3.0)


def test_solve_exact_and_summarize_with_gates():
    a, b, c, d, e, f = (f"m0000{i}" for i in range(6))          # catalogue-style ids (spot = index >= 1000)
    price = {m: 1.0 for m in (a, b, c, d, e, f)}
    user = FakeExact({(a, b, c): 0.9999})
    gate_ex = FakeExact({(a, b, c): 0.999, (d, e, f): 0.99999})
    g = P.GateMenu(P.Gate("meta", 45.0, (3,)), gate_ex, [(a, b, c), (d, e, f)], lambda ids: 0.5)
    sol, rounds, *_ = P.solve_exact([(a, b, c)], price, user, lambda ids: 0.5, 2, 3, 6.0, gates=[g])
    assert P._gate_picks(sol) == [(d, e, f)]
    row = P.summarize(sol, price, user, 2, gates=[g])
    assert row["user_mean_availability"] == pytest.approx(0.9999)
    assert row["mean_availability"] == pytest.approx(0.9999 * 0.99999)
    assert row["gates"][0]["placement"] == [d, e, f] and row["cost_per_hour"] == pytest.approx(6.0)
    assert row["machines_used"] == 6 and row["spot"] == 0
    # tie-break with gates: the cap includes the gate, so the cheap gate is not allowed within 0.01 nines
    tb, *_ = P.cost_tiebreak([(a, b, c)], row["placements"], price, user, lambda ids: 0.5, 2, 3, 6.0,
                             tolerance_nines=0.01, gates=[g], final_gates=[row["gates"][0]["placement"]])
    assert P._gate_picks(tb) == [(d, e, f)]


def test_gate_menus_keep_allowed_rfs_best_first_plus_extras():
    ex = FakeExact({("a", "b", "c"): 0.99, ("d", "e", "f"): 0.999})
    tpl = P.GateMenu(P.Gate("meta", 45.0, (3,)), ex, [], lambda ids: 0.9)
    pool = [("a", "b", "c"), ("d", "e", "f"), ("a", "b", "c", "d", "e"), ("g", "h", "i")]
    (m,) = P.gate_menus([tpl], pool, extra=[("i", "h", "g")], size=2)
    assert m.menu == [("d", "e", "f"), ("a", "b", "c"), ("g", "h", "i")]   # RF5 dropped; extra kept, sorted


def test_filter_tier_keeps_only_that_tier():
    cat = {"horizon_h": 720, "machines": [{"id": "m00000", "tier": "ondemand"}, {"id": "m01000", "tier": "spot"}]}
    assert P.filter_tier(cat, "all") is cat
    assert [m["id"] for m in P.filter_tier(cat, "ondemand")["machines"]] == ["m00000"]
    with pytest.raises(ValueError):
        P.filter_tier({"machines": []}, "spot")


def test_real_engine_threshold_never_lowers_availability():
    from powder.faults import catalogue as C
    from powder.simulation import Exponential, NodeReplacementStrategy, RaftLikeProtocol
    cat = C.load(P.ROOT / P.CATALOGUE)
    spot = [m for m in cat["machines"] if m["tier"] == "spot"][:3]
    by_id = {m["id"]: type("M", (), {"node_config": C.node_config(m)})() for m in spot}
    ids = tuple(sorted(by_id))
    args = (by_id, RaftLikeProtocol(election_time_dist=Exponential(0.2)),
            NodeReplacementStrategy(failure_timeout=600.0, default_node_config=None), 720 * 3600.0, None, 2_000, 2)
    plain, gated = P.Exact(*args)(ids), P.Exact(*args, threshold_s=45.0)(ids)
    assert 0.0 < plain <= gated <= 1.0
