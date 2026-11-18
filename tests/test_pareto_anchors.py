"""Baseline-anchored frontier points (scripts/pilot_fleet_frontier.py --baseline-budgets --min-cost-anchors)."""

import argparse

import pytest

from scripts.pilot_fleet_frontier import anchor_budgets, skip_near, validation_runs


def test_skip_near_drops_only_grid_fractions_close_to_an_anchor():
    assert skip_near([0.1, 0.15, 0.2, 0.3, 0.5], [0.16, 0.47], 0.1) == [0.1, 0.2, 0.3]
    assert skip_near([0.1, 0.2], [0.1], 0.0) == [0.2]          # an exact duplicate is always dropped
    assert skip_near([0.1, 0.2], [], 0.1) == [0.1, 0.2]


def test_anchor_budgets_picks_cheapest_budget_meeting_target_and_the_one_below():
    solved = [(10.0, "b10", 0.99999), (3.0, "b3", 0.999), (5.0, "b5", None), (7.0, "b7", 0.9999)]
    assert anchor_budgets(solved, 0.9995) == ("b7", "b5")      # b5 is infeasible but still the next pool down
    assert anchor_budgets(solved, 0.999) == ("b3", None)
    assert anchor_budgets(solved, 0.999999) == (None, None)


def test_validation_runs_scale_like_exact_batches():
    a = argparse.Namespace(validate_runs=1_000_000, validate_runs_scaled=True)
    assert validation_runs(a, 1) == 1_000_000
    assert validation_runs(a, 30) == 200_000                    # exact batches: 100k at 1x, 20k at 30x
    a.validate_runs_scaled = False
    assert validation_runs(a, 30) == 1_000_000


gp = pytest.importorskip("gurobipy")
from scripts.pilot_fleet_frontier import cost_tiebreak  # noqa: E402


class FakeExact:
    """Exact MC stand-in: every placement is already scored (no batches needed)."""

    def __init__(self, memo):
        self.memo = dict(memo)

    def __call__(self, ids):
        return self.memo[tuple(sorted(ids))]

    def needs(self, ids):
        return False

    def batch(self, placements):
        raise AssertionError("all placements are scored")


def test_cost_tiebreak_absolute_cap_is_min_cost_at_target():
    price = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 3.0, "e": 3.0, "f": 3.0}
    cheap, good = ("a", "b", "c"), ("d", "e", "f")
    exact = FakeExact({cheap: 0.999, good: 0.99999})
    # Target 0.9999 per RSM: only `good` meets it, though the cheap placement costs a third.
    sol, *_ = cost_tiebreak([cheap, good], [good], price, exact, lambda ids: 0.5, 1, 1, 9.0,
                            tolerance_nines=0.0, cap_ppm=1 * (1 - 0.9999) * 1e6)
    assert [it.candidate.machine_ids for it in sol.selected] == [good]
    # A looser target (0.998) admits the cheap placement, even though the warm start is `good`.
    sol, *_ = cost_tiebreak([cheap, good], [good], price, exact, lambda ids: 0.5, 1, 1, 9.0,
                            tolerance_nines=0.0, cap_ppm=1 * (1 - 0.998) * 1e6)
    assert [it.candidate.machine_ids for it in sol.selected] == [cheap]
    assert sol.total_cost_per_hour == pytest.approx(3.0)


def test_pareto_envelope_keeps_only_non_dominated_points():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "figs"))
    from render import pareto_envelope
    pts = [(5.0, 5.9), (3.0, 5.0), (4.0, 4.8), (3.0, 5.2), (8.0, 5.9), (9.0, 6.1)]
    assert pareto_envelope(pts) == [(3.0, 5.2), (5.0, 5.9), (9.0, 6.1)]
