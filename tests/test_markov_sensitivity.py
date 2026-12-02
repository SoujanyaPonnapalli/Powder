"""Adjoint steady-state sensitivities: dual-number derivatives of Q, finite-difference checks, backend agreement."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from powder.markov_builders.common import ExtractedRates
from powder.markov_builders.dual import DualRate
from powder.markov_builders.raft import SENSITIVITY_PARAMS, SENSITIVITY_RATE_FLOOR, build_raft_sensitivity_model
from powder.markov_solver import availability, steady_state, steady_state_sensitivity
from powder.scenario import QualityLevel
from powder.simulation import Exponential, RaftLikeProtocol

PROTOCOL = RaftLikeProtocol(election_time_dist=Exponential(0.2))


def machine(failure=1.65e-7, recovery=7.4e-4, data_loss=7.6e-9) -> ExtractedRates:
    # Rates in the range of the AWS catalogue (events/s); spawn, sync and timeout are identical across it.
    return ExtractedRates(failure_rate=failure, recovery_rate=recovery, data_loss_rate=data_loss,
                          spawn_rate=1 / 120.0, sync_rate=0.116, timeout_rate=1 / 600.0)


def placement(rf: int) -> list[ExtractedRates]:
    scale = np.linspace(0.6, 3.0, rf)
    return [machine(1.65e-7 * s, 7.4e-4 / s, 7.6e-9 * (1 + i)) for i, s in enumerate(scale)]


def unavailability(model) -> float:
    # Sum over down states directly: 1 - availability cancels most significant digits at U ~ 1e-6.
    return float(steady_state(model, normalization="pin")[~model.live_mask].sum())


def exact_unavailability(rates, quality) -> float:
    return unavailability(build_raft_sensitivity_model(rates, PROTOCOL, quality, slot=0))


def test_dual_rate_arithmetic_and_comparisons():
    a = DualRate.seed(2.0, 0, 2)
    b = DualRate.seed(4.0, 1, 2)
    r = 1.0 / (1.0 / a + 1.0 / b)  # harmonic composite used by the builders
    assert r.value == pytest.approx(4.0 / 3.0)
    assert r.grad == pytest.approx([(4.0 / 6.0) ** 2, (2.0 / 6.0) ** 2])
    assert (3 * a).grad == pytest.approx([3.0, 0.0])
    assert ((a * b) / a).grad == pytest.approx([0.0, 1.0])
    assert a > 0 and a != float("inf") and not (a == 3.0) and float(a) == 2.0


@pytest.mark.parametrize("rf,quality", [
    (3, QualityLevel.SIMPLIFIED), (3, QualityLevel.COLLAPSED_PIPELINE), (3, QualityLevel.NO_ORPHANS),
    (3, QualityLevel.MERGED_PIPELINE), (5, QualityLevel.SIMPLIFIED), (5, QualityLevel.COLLAPSED_PIPELINE),
])
def test_adjoint_gradient_matches_finite_differences(rf, quality):
    rates = placement(rf)
    for slot in (0, rf - 1):
        model = build_raft_sensitivity_model(rates, PROTOCOL, quality, slot=slot)
        sens = steady_state_sensitivity(model)
        assert sens.unavailability == pytest.approx(unavailability(model), rel=1e-9)
        assert 1.0 - availability(model, steady_state(model, normalization="pin")) == pytest.approx(
            sens.unavailability, rel=1e-6)
        for k, name in enumerate(SENSITIVITY_PARAMS):
            theta, step = getattr(rates[slot], name), 1e-3
            values = []
            for sign in (1, -1):
                perturbed = list(rates)
                perturbed[slot] = replace(rates[slot], **{name: theta * (1 + sign * step)})
                values.append(exact_unavailability(perturbed, quality))
            fd = (values[0] - values[1]) / (2 * step * theta)
            # Recovery barely matters at RF>=5; compare its derivative on the scale of the others.
            scale = max(abs(fd), 1e-3 * max(abs(sens.gradient) * [getattr(rates[slot], p) for p in SENSITIVITY_PARAMS])
                        / theta)
            assert abs(sens.gradient[k] - fd) <= 1e-5 * scale, (rf, quality.name, slot, name, sens.gradient[k], fd)


def test_rate_derivatives_are_exact_for_linear_rates():
    rates = placement(3)
    model = build_raft_sensitivity_model(rates, PROTOCOL, QualityLevel.NO_ORPHANS, slot=1)
    k = SENSITIVITY_PARAMS.index("failure_rate")
    bumped = list(rates)
    bumped[1] = replace(rates[1], failure_rate=2 * rates[1].failure_rate)
    other = build_raft_sensitivity_model(bumped, PROTOCOL, QualityLevel.NO_ORPHANS, slot=1)
    assert other.state_names == model.state_names
    # Q is linear in the failure rate, so Q(2 lam) - Q(lam) = lam dQ/dlam exactly.
    diff = (other.Q - model.Q) - rates[1].failure_rate * model.rate_derivatives[k]
    assert abs(diff).max() <= 1e-12 * abs(model.Q).max()


def test_zero_data_loss_rate_is_floored_so_candidates_with_data_loss_are_covered():
    rates = placement(3)
    rates[0] = replace(rates[0], data_loss_rate=0.0)
    model = build_raft_sensitivity_model(rates, PROTOCOL, QualityLevel.NO_ORPHANS, slot=0)
    sens = steady_state_sensitivity(model)
    k = SENSITIVITY_PARAMS.index("data_loss_rate")
    assert sens.gradient[k] > 0
    floored = list(rates)
    floored[0] = replace(rates[0], data_loss_rate=SENSITIVITY_RATE_FLOOR)
    assert sens.unavailability == pytest.approx(exact_unavailability(floored, QualityLevel.NO_ORPHANS), rel=1e-9)


def test_pardiso_and_scipy_backends_agree():
    pytest.importorskip("pypardiso")
    model = build_raft_sensitivity_model(placement(5), PROTOCOL, QualityLevel.COLLAPSED_PIPELINE, slot=2)
    a = steady_state_sensitivity(model, backend="scipy")
    b = steady_state_sensitivity(model, backend="pardiso")
    assert b.unavailability == pytest.approx(a.unavailability, rel=1e-9)
    assert b.gradient == pytest.approx(a.gradient, rel=1e-7, abs=1e-12 * abs(a.gradient).max())


def test_first_order_scores_rank_replacements_like_exact_solves():
    rng = np.random.default_rng(3)
    rates = placement(3)
    reference = machine()  # a typical machine of the failed peer's region
    pool = [machine(1.65e-7 * rng.uniform(0.9, 3.5), 7.4e-4 * rng.uniform(0.2, 1.1),
                    float(rng.choice([0.0, 7.6e-9, 1.4e-7]))) for _ in range(30)]
    with_ref = list(rates)
    with_ref[0] = reference
    sens = steady_state_sensitivity(build_raft_sensitivity_model(with_ref, PROTOCOL, QualityLevel.NO_ORPHANS, slot=0))
    predicted, exact = [], []
    for cand in pool:
        delta = np.array([getattr(cand, p) - max(getattr(reference, p), SENSITIVITY_RATE_FLOOR)
                          for p in SENSITIVITY_PARAMS])
        predicted.append(sens.unavailability + sens.gradient @ delta)
        trial = list(rates)
        trial[0] = cand
        exact.append(exact_unavailability(trial, QualityLevel.NO_ORPHANS))
    predicted, exact = np.array(predicted), np.array(exact)
    pairs = [(i, j) for i in range(len(pool)) for j in range(i + 1, len(pool))
             if abs(exact[i] - exact[j]) > 0.01 * exact.min()]
    agree = np.mean([np.sign(predicted[i] - predicted[j]) == np.sign(exact[i] - exact[j]) for i, j in pairs])
    assert agree >= 0.98
    assert exact[np.argmin(predicted)] <= 1.01 * exact.min()


def test_sensitivity_requires_rate_derivatives():
    model = build_raft_sensitivity_model(placement(3), PROTOCOL, QualityLevel.SIMPLIFIED, slot=0)
    with pytest.raises(ValueError):
        steady_state_sensitivity(replace(model, rate_derivatives=None))
    with pytest.raises(ValueError):
        build_raft_sensitivity_model(placement(3), PROTOCOL, QualityLevel.SIMPLIFIED, slot=3)
