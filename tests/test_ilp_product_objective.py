"""Fleet ILP objective: sum of unavailabilities (mean availability) vs product of availabilities (-log a)."""

import math

import pytest

gp = pytest.importorskip("gurobipy")

import powder.faults.gurobi_ilp as GI  # noqa: E402
from powder.placement_optimizer import PlacementCandidate  # noqa: E402

# One RSM per machine (capacity 1), two RSMs, budget 1: {c1, c2} (u = 0 + 0.6) or {c3, c4} (u = 0.31 + 0.31).
# Sum of u prefers {c1, c2} (0.60 < 0.62); product prefers {c3, c4} (0.4 < 0.69^2 = 0.476).
CANDS = [PlacementCandidate("c1", ("m1",), 1.0, 1.0), PlacementCandidate("c2", ("m2",), 0.4, 0.0),
         PlacementCandidate("c3", ("m3",), 0.69, 0.5), PlacementCandidate("c4", ("m4",), 0.69, 0.5)]
PRICE = {"m1": 1.0, "m2": 0.0, "m3": 0.5, "m4": 0.5}


@pytest.fixture
def loss_mode():
    saved = GI.LOSS
    yield lambda mode: setattr(GI, "LOSS", mode)
    GI.LOSS = saved


def picks(sol):
    return sorted(it.candidate.candidate_id for it in sol.selected for _ in range(it.count))


@pytest.mark.parametrize("mode, want", [("sum", ["c1", "c2"]), ("product", ["c3", "c4"])])
def test_objective_chooses_by_its_loss(loss_mode, mode, want):
    loss_mode(mode)
    sol = GI.solve_unique_cost_gurobi(CANDS, PRICE, capacity=1, num_rsms=2, budget=1.0)
    assert picks(sol) == want


def test_min_cost_under_a_product_cap(loss_mode):
    loss_mode("product")
    cap = -2 * math.log(0.69) * 1e6 * (1 + 1e-9)          # product >= 0.69^2: only {c3, c4} or better
    sol = GI.solve_unique_cost_gurobi(CANDS, PRICE, capacity=1, num_rsms=2, budget=None, minimize_cost=True,
                                      max_unavailability_ppm=cap)
    assert picks(sol) == ["c3", "c4"]


def test_loss_values(loss_mode):
    loss_mode("product")
    assert GI.loss(0.5) == pytest.approx(math.log(2))
    assert GI.loss(1 - 1e-6) == pytest.approx(1e-6, rel=1e-5)   # at real availabilities product ~= sum
    loss_mode("sum")
    assert GI.loss(0.5) == 0.5
