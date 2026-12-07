"""Analytic regressions for the 1x Raft timeout what-if; never run real MC."""

import csv
import importlib.util
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/figs/election_timeout.py"
_SPEC = importlib.util.spec_from_file_location("election_timeout_under_test", _SCRIPT)
E = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(E)


def scenario(rate=1.0, max_s=None):
    return {"rate_per_h": rate, "x_m": 0.05, "alpha": 1.5, "max_s": max_s}


def uniform_pareto15(T, vote=0.1):
    """Closed-form integrals over U ~ Uniform(T, 2T), for T >= x_m."""
    xm = 0.05
    exceed = 2 * (xm / T) ** 1.5 * (1 - 1 / math.sqrt(2))
    before_vote = 3 * xm - 4 * xm ** 1.5 / T * (math.sqrt(2 * T) - math.sqrt(T))
    return exceed, before_vote + vote * exceed


@pytest.mark.parametrize("alpha", [1.0, 1.5])
def test_pareto_survival_is_unbounded_or_conditioned_not_capped(alpha):
    x = np.array([-0.1, 0, 0.025, 0.05, 0.1, 0.2, 0.4])
    np.testing.assert_allclose(E.pareto_sf(x, 0.05, alpha),
                               [1, 1, 1, 1, 2 ** -alpha, 4 ** -alpha, 8 ** -alpha])
    tail = 4 ** -alpha
    np.testing.assert_allclose(E.pareto_sf(x, 0.05, alpha, max_s=0.2),
                               [1, 1, 1, 1, (2 ** -alpha - tail) / (1 - tail), 0, 0])
    assert E.pareto_sf(60, 0.05, alpha) == pytest.approx(1200 ** -alpha)


@pytest.mark.parametrize("alpha,unbounded,conditioned", [
    (1.0, [0, 0.5, 1, 1 + math.log(2), 1 + math.log(4), 1 + math.log(8)],
     [0, 0.5, 1, (math.log(2) + 0.5) / 0.75, math.log(4) / 0.75, math.log(4) / 0.75]),
    (1.5, [0, 0.5, 1, 3 - math.sqrt(2), 2, 3 - 1 / math.sqrt(2)],
     [0, 0.5, 1, (2.75 - math.sqrt(2)) / 0.875, 12 / 7, 12 / 7]),
])
def test_mean_min_from_pareto_density_integrals(alpha, unbounded, conditioned):
    # Conditional expectations integrate d*f(d) below c, plus c times the tail.
    xm = 0.05
    c = xm * np.array([0, 0.5, 1, 2, 4, 8])
    np.testing.assert_allclose(E.pareto_mean_min(c, xm, alpha), xm * np.array(unbounded))
    np.testing.assert_allclose(E.pareto_mean_min(c, xm, alpha, max_s=4 * xm),
                               xm * np.array(conditioned))


def test_campaign_finishes_the_whole_vote_even_if_old_leader_resumes():
    T, vote = 0.1, 0.1
    exceed, blocked = uniform_pareto15(T, vote)
    model = E.network_model(T, 3, scenario(), p_loss=0, vote_s=vote)
    assert model["timeout_exceedance_probability"] == pytest.approx(exceed, rel=2e-7)
    assert model["mean_blocked_s_per_stall"] == pytest.approx(blocked, rel=2e-7)
    assert model["mean_vote_s_per_stall"] == pytest.approx(vote * exceed, rel=2e-7)
    # The tempting min(D, U + vote) shortcut forgives part of an already-started campaign.
    wrong = 0.15 - 4 * 0.05 ** 1.5 / T * (math.sqrt(2 * T + vote) - math.sqrt(T + vote))
    assert blocked - wrong > 0.005
    short = E.network_model(0.005, 3, scenario(), p_loss=0, vote_s=vote)
    assert short["mean_blocked_s_per_stall"] == pytest.approx(0.0075 + vote)
    conditioned = E.network_model(0.2, 3, scenario(max_s=0.2), p_loss=0)
    assert conditioned["timeout_exceedance_probability"] == 0
    assert conditioned["mean_blocked_s_per_stall"] == pytest.approx(0.05 * 12 / 7)


def test_low_high_rates_change_arrivals_24x_not_duration_distribution():
    low = E.network_model(60, 3, scenario(1 / 24), p_loss=0)
    high = E.network_model(60, 3, scenario(1), p_loss=0)
    for key in ("timeout_exceedance_probability", "mean_blocked_s_per_stall", "mean_vote_s_per_stall"):
        assert low[key] == high[key]
    assert low["timeout_exceedance_probability"] > 0  # No default 10-second cutoff.
    assert high["spurious_per_day"] == pytest.approx(24 * low["spurious_per_day"])
    assert -math.log(high["uptime_factor"]) == pytest.approx(-24 * math.log(low["uptime_factor"]))


@pytest.mark.parametrize("rate,p_loss", [(0, 0), (36_000, 0.8)])
def test_poisson_coverage_product_bounds_and_zero_overlay(rate, p_loss):
    T, vote = 0.1, 0.1
    exceed, blocked = uniform_pareto15(T, vote)
    model = E.network_model(T, 3, scenario(rate), p_loss=p_loss, vote_s=vote)
    stall_load = rate / 3600 * blocked
    loss_rate = sum(p_loss ** (2 * k) for k in range(6, 11)) / T
    stall, loss = -math.expm1(-stall_load), -math.expm1(-loss_rate * vote)
    assert model["stall_unavailability"] == pytest.approx(stall, rel=2e-7)
    assert model["loss_unavailability"] == pytest.approx(loss)
    assert model["spurious_per_day"] == pytest.approx(rate * 24 * exceed, rel=2e-7)
    combined = model["spurious_unavailability"]
    assert combined == pytest.approx(1 - (1 - stall) * (1 - loss), rel=2e-7)
    assert model["uptime_factor"] == pytest.approx((1 - stall) * (1 - loss), rel=2e-7)
    assert max(stall, loss) - 1e-8 <= combined <= min(1, stall + loss) + 1e-8
    if rate == p_loss == 0:
        assert combined == model["stall_unavailability"] == model["loss_unavailability"] == 0
        assert model["loss_spurious_per_day"] == model["spurious_per_day"] == 0
        assert model["uptime_factor"] == 1


@pytest.mark.parametrize("n,majority_tail", [(3, lambda q: q ** 2), (5, lambda q: 4 * q ** 3 - 3 * q ** 4)])
def test_prevote_requires_majority_of_voters_and_averages_k6_through_10(n, majority_tail):
    T, p = 0.2, 0.8
    model = E.network_model(T, n, scenario(0), p_loss=p)
    # For n=3 BOTH follower links must miss k heartbeats, not either follower.
    expected_rate = sum(majority_tail(p ** k) for k in range(6, 11)) / T
    assert model["loss_spurious_per_day"] == pytest.approx(86400 * expected_rate)
    assert model["loss_unavailability"] == pytest.approx(-math.expm1(-0.1 * expected_rate))


def test_aggregate_weights_shared_mc_se_and_applies_rf_overlay_before_averaging(monkeypatch):
    p3, p5, T = ("a", "b", "c"), ("a", "b", "c", "d", "e"), 0.2
    counts = Counter({p3: 3, p5: 1})
    stats = {(T, p3): SimpleNamespace(mean=0.99, se=0.01, elections_mean=12),
             (T, p5): SimpleNamespace(mean=0.8, se=0.02, elections_mean=24)}

    def overlay(timeout, n, scen, *, p_loss, vote_s, detection=None, weights=None):
        assert (timeout, p_loss, vote_s) == (T, 0.2, 0.3) and detection is None and weights is None
        return {"uptime_factor": {3: 0.8, 5: 0.5}[n], "spurious_per_day": n,
                "loss_spurious_per_day": n / 10, "jitter_spurious_per_day": 0.0}

    monkeypatch.setattr(E, "network_model", overlay)
    row = E.aggregate_timeout(T, counts, stats, {"test": scenario()}, horizon_h=12, vote_s=0.3, p_loss=0.2)
    failure, combined = row["failure_only"], row["network"]["test"]
    assert failure["mean_availability"] == pytest.approx((3 * 0.99 + 0.8) / 4)
    assert failure["se"] == pytest.approx(math.hypot(3 * 0.01, 0.02) / 4)
    assert combined["mean_availability"] == pytest.approx((3 * 0.99 * 0.8 + 0.8 * 0.5) / 4)
    assert combined["se"] == pytest.approx(math.hypot(3 * 0.01 * 0.8, 0.02 * 0.5) / 4)
    assert combined["mean_availability"] != pytest.approx(failure["mean_availability"] * combined["uptime_factor"])
    assert row["failure_elections_per_rsm_day"] == 30
    assert combined["total_elections_per_rsm_day"] == pytest.approx(30 + 3.5 + 0.35)
    assert row["below_vote_round"] is True


def test_availability_summary_has_finite_json_and_null_for_unbounded_nines():
    perfect = E.availability_summary(1, 0)
    assert perfect["nines"] is None
    assert perfect["availability_ci95"] == [1, 1]
    assert perfect["nines_ci95"] == [None, None]
    uncertain = E.availability_summary(0.99, 0.02)
    assert uncertain["nines"] == pytest.approx(2)
    assert uncertain["availability_ci95"] == pytest.approx([0.9508, 1])
    assert uncertain["nines_ci95"][0] == pytest.approx(-math.log10(1 - 0.9508))
    assert uncertain["nines_ci95"][1] is None
    assert E.availability_summary(0, 0.02)["availability_ci95"] == pytest.approx([0, 0.0392])
    assert json.loads(json.dumps([perfect, uncertain], allow_nan=False)) == [perfect, uncertain]


def test_cli_approved_defaults():
    a = E.parse_args([])
    assert a.timeouts_s == [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60]
    assert a.stall_rates_per_h == pytest.approx([1 / 24, 1])
    assert (a.stall_min_s, a.stall_alpha, a.stall_max_s) == (0.05, 1.5, None)


@pytest.mark.parametrize("loss", ["0", "1"])
def test_cli_accepts_endpoints_sorted_timeouts_and_optional_conditioning(loss):
    a = E.parse_args(["--timeouts-s", "60", "0.005", "--packet-loss", loss,
                      "--stall-rates-per-h", "0", "1", "--vote-round-s", "0",
                      "--stall-max-s", "0.2", "--stall-alpha", "1", "--runs", "2", "--threads", "1"])
    assert a.timeouts_s == [0.005, 60]
    assert (a.packet_loss, a.vote_round_s, a.stall_max_s, a.stall_alpha) == (float(loss), 0, 0.2, 1)


@pytest.mark.parametrize("argv", [
    ["--timeouts-s", "0"], ["--timeouts-s", "nan"], ["--timeouts-s", "inf"], ["--timeouts-s", "0.1", "0.1"],
    ["--stall-rates-per-h", "-1", "1"], ["--stall-rates-per-h", "1", "1"],
    ["--stall-rates-per-h", "2", "1"], ["--stall-rates-per-h", "0", "inf"], ["--stall-rates-per-h", "nan", "1"],
    ["--stall-min-s", "0"], ["--stall-min-s", "nan"], ["--stall-max-s", "0.05"], ["--stall-max-s", "inf"],
    ["--stall-alpha", "0"], ["--stall-alpha", "nan"], ["--vote-round-s", "-0.1"], ["--vote-round-s", "inf"],
    ["--packet-loss", "-0.1"], ["--packet-loss", "1.1"], ["--packet-loss", "nan"],
    ["--runs", "1"], ["--threads", "0"], ["--horizon-h", "0"], ["--horizon-h", "inf"],
])
def test_cli_rejects_invalid_inputs(argv):
    with pytest.raises(SystemExit) as exc:
        E.parse_args(argv)
    assert exc.value.code == 2


@pytest.mark.parametrize("scale", [0.5, 2])
def test_main_rejects_non1x_before_deployment_or_mc(monkeypatch, scale):
    monkeypatch.setattr(E.K, "load_row", lambda _: {"rate_scale": scale, "price": "on-demand"})

    def forbidden(*args, **kwargs):
        pytest.fail("non-1x must be rejected before deployment construction or MC")

    for name in ("deployment", "machines", "mc_stats"):
        monkeypatch.setattr(E.K, name, forbidden)
    with pytest.raises(ValueError, match="1x"):
        E.main(["--runs", "2", "--threads", "1"])


def test_main_json_csv_smoke_without_real_mc(monkeypatch, tmp_path):
    placements = [("a", "b", "c"), ("a", "b", "c"), ("a", "b", "c", "d", "e")]
    row_path, output = tmp_path / "row.json", tmp_path / "nested" / "election.json"
    row_path.write_text(json.dumps({"rate_scale": 1, "price": "on-demand", "placements": placements}))
    monkeypatch.setattr(E.K, "load_row", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(E.K, "deployment", lambda row, budget: [tuple(p) for p in row["placements"]])
    monkeypatch.setattr(E.K, "machines", lambda *args: {m: SimpleNamespace(node_config=m) for m in "abcde"})
    monkeypatch.setattr(E.K, "placement_seed", lambda p: len(p))
    monkeypatch.setattr(E.K, "protocol", lambda T, vote: (T, vote))
    calls = []

    def fake_mc(nodes, **kwargs):
        calls.append((nodes, kwargs))
        return SimpleNamespace(mean=1.0, se=0.0, elections_mean=1.0)

    monkeypatch.setattr(E.K, "mc_stats", fake_mc)
    assert E.main(["--row", str(row_path), "--output", str(output), "--timeouts-s", "60", "0.005",
                   "--stall-rates-per-h", "0", "1", "--packet-loss", "0", "--runs", "2", "--threads", "1",
                   "--election-model", "uniform", "--jitter-sigmas", "--no-measured-gaps"]) == 0
    assert len(calls) == 4  # Two timeouts times two UNIQUE placements, not three RSMs.
    assert {kw["proto"] for _, kw in calls} == {(0.005, 0.1), (60, 0.1)}
    assert all(kw["runs"] == 2 and kw["horizon_s"] == 86400 for _, kw in calls)
    doc = json.loads(output.read_text(), parse_constant=lambda s: pytest.fail(f"nonfinite JSON: {s}"))
    assert doc["timeouts_s"] == [0.005, 60]
    assert set(doc["deployments"]) == {"1x"}
    deployment = doc["deployments"]["1x"]
    assert (deployment["num_rsms"], deployment["unique_placements"], deployment["rf_counts"]) == (3, 2, {"3": 2, "5": 1})
    assert sorted(p["count"] for p in deployment["per_placement"]) == [1, 1, 2, 2]
    for name, rate in (("low", 0), ("high", 1)):
        assert doc["scenarios"][name] == scenario(rate)
    for row in deployment["results"]:
        assert row["failure_only"]["nines"] is None
        assert row["network"]["low"]["mean_availability"] == 1
        assert row["network"]["low"]["nines_ci95"] == [None, None]
        assert row["network"]["high"]["mean_availability"] < 1
    with output.with_suffix(".csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 4
    lookup = {(row["timeout_s"], name): model for row in deployment["results"] for name, model in row["network"].items()}
    for row in csv_rows:
        model = lookup[(float(row["timeout_s"]), row["scenario"])]
        assert float(row["mean_availability"]) == model["mean_availability"]
        assert row["failure_only_nines"] == ""
        if row["scenario"] == "low":
            assert row["nines"] == row["nines_ci95_low"] == row["nines_ci95_high"] == ""


@pytest.mark.parametrize("max_s", [None, 0.2])
def test_render_round_trip_with_null_nines_and_optional_cutoff(tmp_path, max_s):
    pytest.importorskip("matplotlib")
    from scripts.figs import render

    T = [0.005, 0.1, 60.0]
    placement = ("a", "b", "c")
    counts = Counter({placement: 1})
    stats = {(t, placement): SimpleNamespace(mean=1.0, se=0.0, elections_mean=0.0) for t in T}
    scenarios = {"low": scenario(0, max_s), "high": scenario(1, max_s)}
    rows = [E.aggregate_timeout(t, counts, stats, scenarios, horizon_h=24, p_loss=0) for t in T]
    path = tmp_path / "election.json"
    path.write_text(json.dumps({
        "schema_version": 2, "runs": 2, "horizon_h": 24, "vote_round_s": 0.1,
        "scenarios": scenarios, "deployments": {"1x": {"num_rsms": 1, "budget": "0.5", "results": rows}},
    }, allow_nan=False))
    render.election(str(path))
    assert path.with_suffix(".png").stat().st_size > 1000
    assert path.with_suffix(".svg").stat().st_size > 1000


# --- measured-scaled election model (v3) -------------------------------------------------------

def measured_x(rf):
    from powder.faults.election_profiles import measured_election_times
    law = measured_election_times().for_size(rf)
    return np.array([c.value for c in law.components]), np.array(law.weights)


@pytest.mark.parametrize("rf", [3, 5, 7])
def test_scaled_law_is_exact_at_one_second_and_affine_in_T(rf):
    x, w = measured_x(rf)
    r = E.TWO_RTT_S[rf]
    v1, w1, rtt = E.scaled_election_law(1.0, rf)
    assert rtt == r and np.array_equal(w1, w)
    assert np.allclose(v1, x, rtol=0, atol=1e-15)          # T = 1 s reproduces the measurement
    for T in (0.005, 0.1, 10, 60):
        vT, _, _ = E.scaled_election_law(T, rf)
        assert np.allclose(vT, (x - r) * T + r)
        assert np.sum(w * vT) == pytest.approx((np.sum(w * x) - r) * T + r)
        assert vT.min() > r                                 # never below the two vote rounds


def test_scaled_law_selects_by_rsm_size():
    assert np.array_equal(E.scaled_election_law(2.0, 4)[0], E.scaled_election_law(2.0, 3)[0])
    assert np.array_equal(E.scaled_election_law(2.0, 9)[0], E.scaled_election_law(2.0, 7)[0])
    proto = E.scaled_protocol(5.0)
    for n, rf in ((3, 3), (5, 5), (7, 7)):
        assert proto.election_time_dist_for(n).mean == pytest.approx(
            (measured_x(rf)[0] @ measured_x(rf)[1] - E.TWO_RTT_S[rf]) * 5 + E.TWO_RTT_S[rf])
    with pytest.raises(ValueError):
        E.scaled_election_law(0.0, 5)


def test_empirical_overlay_matches_uniform_overlay_for_uniform_samples():
    """The empirical path reproduces the legacy integral when fed Uniform(T, 2T) samples."""
    T, n = 1.0, 5
    u = np.linspace(T, 2 * T, 200_001)
    w = np.full(u.size, 1 / u.size)
    legacy = E.network_model(T, n, scenario(1.0), p_loss=1e-3, vote_s=0.1)
    empirical = E.network_model(T, n, scenario(1.0), p_loss=1e-3, vote_s=0.1, detection=u, weights=w)
    for key in ("timeout_exceedance_probability", "mean_blocked_s_per_stall", "stall_unavailability"):
        assert empirical[key] == pytest.approx(legacy[key], rel=1e-4)
    assert empirical["loss_spurious_per_day"] == pytest.approx(legacy["loss_spurious_per_day"], rel=1e-3)


def test_measured_overlay_uses_scaled_detection_and_two_rtt_vote():
    T, n = 10.0, 5
    U, w, vote = E.election_timing("measured-scaled", T, n)
    x, _ = measured_x(5)
    assert vote == E.TWO_RTT_S[5] and np.allclose(U, T * (x - vote))
    model = E.network_model(T, n, scenario(1.0), p_loss=0.0, vote_s=vote, detection=U, weights=w)
    sf = E.pareto_sf(U, 0.05, 1.5)
    assert model["timeout_exceedance_probability"] == pytest.approx(float(np.sum(w * sf)))
    assert model["mean_vote_s_per_stall"] == pytest.approx(vote * float(np.sum(w * sf)))
    assert model["loss_spurious_per_day"] == 0
    with pytest.raises(ValueError):
        E.network_model(T, n, scenario(1.0), detection=U, weights=w * 2)


def test_main_measured_default_records_model_and_uses_scaled_laws(monkeypatch, tmp_path):
    placements = [("a", "b", "c", "d", "e"), ("a", "b", "c", "d", "e", "f", "g")]
    row_path, output = tmp_path / "row.json", tmp_path / "election.json"
    row_path.write_text(json.dumps({"rate_scale": 1, "price": "on-demand", "placements": placements}))
    monkeypatch.setattr(E.K, "load_row", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(E.K, "deployment", lambda row, budget: [tuple(p) for p in row["placements"]])
    regions = dict(zip("abcdefg", ["us-east-1", "us-east-1", "us-east-2", "us-east-2", "us-west-2", "us-west-1",
                                   "us-west-2"]))
    monkeypatch.setattr(E.K, "machines", lambda *args: {m: SimpleNamespace(node_config=SimpleNamespace(region=r))
                                                        for m, r in regions.items()})
    monkeypatch.setattr(E.K, "placement_seed", lambda p: len(p))
    calls = []

    def fake_mc(nodes, **kwargs):
        calls.append((len(nodes), kwargs["proto"]))
        return SimpleNamespace(mean=1.0, se=0.0, elections_mean=1.0)

    monkeypatch.setattr(E.K, "mc_stats", fake_mc)
    assert E.main(["--row", str(row_path), "--output", str(output), "--timeouts-s", "2", "0.005",
                   "--stall-rates-per-h", "0", "1", "--packet-loss", "0", "--runs", "2", "--threads", "1"]) == 0
    for n, proto in calls:
        T = 2.0 if proto.election_time_dist_for(n).mean > 1 else 0.005
        assert proto.election_time_dist_for(n).mean == pytest.approx(
            float(E.scaled_election_law(T, n)[0] @ E.scaled_election_law(T, n)[1]))
    doc = json.loads(output.read_text())
    assert doc["schema_version"] == 3 and doc["election_model"]["name"] == "measured-scaled"
    assert doc["election_model"]["rsm_size_to_profile"] == {"5": 5, "7": 7}
    assert doc["vote_round_s"] == E.TWO_RTT_S[7]
    rows = {r["timeout_s"]: r for r in doc["deployments"]["1x"]["results"]}
    assert rows[0.005]["below_vote_round"] is True and rows[2.0]["below_vote_round"] is False


# --- lognormal heartbeat jitter (v4) ------------------------------------------------------------
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/figs"))
import heartbeat_jitter as HJ  # noqa: E402


def test_pingmesh_sigma_fits_reproduce_the_quantiles_they_were_fit_to():
    from scipy.stats import norm
    p = HJ.PINGMESH_RTT_S
    assert HJ.JITTER_SIGMAS["body"] == pytest.approx(0.692, abs=1e-3)
    assert HJ.JITTER_SIGMAS["tail"] == pytest.approx(1.446, abs=1e-3)
    assert p["p50"] * math.exp(norm.ppf(.99) * HJ.JITTER_SIGMAS["body"]) == pytest.approx(p["p99"])
    assert p["p50"] * math.exp(norm.ppf(.999) * HJ.JITTER_SIGMAS["tail"]) == pytest.approx(p["p999"])


@pytest.mark.parametrize("fit,T", [("body", 0.005), ("tail", 0.005), ("tail", 0.02)])
def test_link_tail_matches_direct_in_order_delivery_simulation(fit, T):
    med, sigma = HJ.JITTER_MEDIAN_S, HJ.JITTER_SIGMAS[fit]
    analytic = HJ.link_tail(T, med, sigma)
    h, N = T / 5, 4_000_000
    rng = np.random.default_rng(11)
    gaps = np.diff(np.maximum.accumulate(np.arange(N) * h + med * np.exp(sigma * rng.standard_normal(N))))[1000:]
    p = np.mean(gaps > T)
    se = math.sqrt(p * (1 - p) / gaps.size)
    assert abs(analytic["gap_sf_at_T"] - p) < 4 * se
    assert analytic["silence_ge_T"] == pytest.approx(np.sum(np.clip(gaps - T, 0, None)) / (gaps.size * h), rel=0.15)


def test_jitter_election_rate_matches_a_multi_follower_simulation():
    """RF5 (4 followers, quorum 3): count elections only when 2 other followers are silent >= T."""
    from scipy.stats import binom
    med, sigma, T, n = HJ.JITTER_MEDIAN_S, HJ.JITTER_SIGMAS["tail"], 0.005, 5
    h, U, m, q = T / 5, 1.5 * T, 4, 3
    rng = np.random.default_rng(5)
    N = 4_000_000
    arr = [np.maximum.accumulate(np.arange(N) * h + med * np.exp(sigma * rng.standard_normal(N))) for _ in range(m)]
    events, lo, hi = 0, 1.0, N * h - 1.0
    for c in range(m):
        k = np.nonzero(np.diff(arr[c]) > U)[0]
        t = arr[c][k] + U
        t = t[(t > lo) & (t < hi)]
        silent = sum(((t - arr[j][np.searchsorted(arr[j], t, side="right") - 1]) >= T).astype(int)
                     for j in range(m) if j != c)
        events += int(np.sum(silent >= q - 1))
    w, F = HJ._lateness_grid(h, med, sigma)
    mass, mid = np.diff(F, prepend=0.0), np.concatenate(([w[0]], np.sqrt(w[1:] * w[:-1])))
    p_u = float(np.sum(mass * HJ.jitter_sf(mid + U - h, med, sigma)))
    expected = m * p_u / h * float(binom.sf(q - 2, m - 1, HJ.link_tail(T, med, sigma)["silence_ge_T"]))
    assert events > 1000
    assert events / (hi - lo) == pytest.approx(expected, rel=0.06)


def test_jitter_rate_falls_with_T_and_with_quorum_size():
    med, sigma = HJ.JITTER_MEDIAN_S, HJ.JITTER_SIGMAS["tail"]
    rates = [HJ.jitter_elections_per_s(T, 5, med, sigma) for T in (0.005, 0.02, 0.1, 1.0)]
    assert all(a > b for a, b in zip(rates, rates[1:])) and rates[-1] < 1e-12
    assert HJ.jitter_elections_per_s(0.01, 7, med, sigma) < HJ.jitter_elections_per_s(0.01, 5, med, sigma)
    assert HJ.jitter_elections_per_s(0.01, 5, med, HJ.JITTER_SIGMAS["body"]) < \
        HJ.jitter_elections_per_s(0.01, 5, med, sigma)
    with pytest.raises(ValueError):
        HJ.jitter_elections_per_s(0.01, 2, med, sigma)


def test_network_model_adds_jitter_downtime_at_two_rtt_per_election():
    T, n, vote = 0.01, 5, 0.027
    base = E.network_model(T, n, scenario(0.0), p_loss=0.0, vote_s=vote)
    jit = E.network_model(T, n, {**scenario(0.0), "jitter": {"median_s": HJ.JITTER_MEDIAN_S,
                                                            "sigma": HJ.JITTER_SIGMAS["tail"]}},
                          p_loss=0.0, vote_s=vote)
    rate = HJ.jitter_elections_per_s(T, n, HJ.JITTER_MEDIAN_S, HJ.JITTER_SIGMAS["tail"])
    assert base["jitter_spurious_per_day"] == 0 and base["uptime_factor"] == 1
    assert jit["jitter_spurious_per_day"] == pytest.approx(rate * 86400)
    assert jit["uptime_factor"] == pytest.approx(math.exp(-rate * vote))


def _write_prev(tmp_path, placements, *, runs=2, **override):
    from powder.faults.election_profiles import MEASURED_PROFILES
    row = tmp_path / "row.json"
    row.write_text(json.dumps({"rate_scale": 1, "price": "on-demand", "placements": placements}))
    prev = {"runs": runs, "horizon_h": 24.0, "timeouts_s": [0.005, 2.0], "scenario_id": E.K.SCENARIO,
            "catalogue_sha256": hashlib.sha256((E.K.ROOT / E.K.CATALOGUE).read_bytes()).hexdigest(),
            "election_model": {"name": "measured-scaled", "two_rtt_s": {str(k): v for k, v in E.TWO_RTT_S.items()},
                               "profiles": {str(rf): {"profile_sha256": sha} for rf, (_, sha) in MEASURED_PROFILES.items()}},
            "deployments": {"1x": {"row_sha256": hashlib.sha256(row.read_bytes()).hexdigest(), "budget": "0.5",
                                   "per_placement": [{"timeout_s": T, "machines": list(p), "count": 1, "seed": len(p),
                                                      "mean": 0.999, "se": 1e-4, "elections_mean": 0.01}
                                                     for T in (0.005, 2.0) for p in placements]}}}
    prev.update(override)
    path = tmp_path / "prev.json"
    path.write_text(json.dumps(prev))
    return row, path


def test_main_reuses_matching_mc_and_refuses_mismatches(monkeypatch, tmp_path):
    placements = [["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "e", "f", "g"]]
    monkeypatch.setattr(E.K, "load_row", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(E.K, "deployment", lambda row, budget: [tuple(p) for p in row["placements"]])
    monkeypatch.setattr(E.K, "machines", lambda *args: {})
    monkeypatch.setattr(E.K, "placement_seed", lambda p: len(p))
    monkeypatch.setattr(E.K, "mc_stats", lambda *a, **k: pytest.fail("MC must be reused, not rerun"))
    row, prev = _write_prev(tmp_path, placements)
    out = tmp_path / "v4.json"
    args = ["--row", str(row), "--output", str(out), "--timeouts-s", "2", "0.005", "--runs", "2",
            "--threads", "1", "--jitter-sigmas", "body", "tail", "--no-measured-gaps", "--reuse-mc", str(prev)]
    assert E.main(args) == 0
    doc = json.loads(out.read_text())
    assert doc["mc_reused_from"]["sha256"] == hashlib.sha256(prev.read_bytes()).hexdigest()
    assert set(doc["scenarios"]) == {"low", "high", "low+jitter-body", "low+jitter-tail",
                                     "high+jitter-body", "high+jitter-tail"}
    r = {x["timeout_s"]: x for x in doc["deployments"]["1x"]["results"]}
    assert r[0.005]["network"]["high+jitter-tail"]["jitter_spurious_per_day"] > 0
    assert r[2.0]["network"]["high+jitter-tail"]["jitter_spurious_per_day"] < 1e-6
    assert r[0.005]["network"]["high"]["jitter_spurious_per_day"] == 0
    assert r[0.005]["failure_only"]["mean_availability"] == pytest.approx(0.999)
    for bad in ({"runs": 3}, {"horizon_h": 12.0}, {"scenario_id": "other"}):
        _, prev_bad = _write_prev(tmp_path, placements, **bad)
        with pytest.raises(ValueError, match="cannot reuse"):
            E.main(args[:-1] + [str(prev_bad)])


# --- measured heartbeat silences from the 24 h ping-pair run (v5) -------------------------------
import measured_gaps as MG  # noqa: E402


def test_measured_inputs_extracted_from_the_committed_run():
    m = MG.load()
    st, ls, ds = m["leader_stalls"], m["link_silences"], m["disruptions"]
    assert m["days"] == pytest.approx(1.0017, abs=1e-3)
    assert st["per_host"] == {"pp-a": 4, "pp-b": 84} and max(st["durations_s"]) == pytest.approx(0.0313, abs=1e-4)
    assert len(ls["outages_s"]) == 112 and ls["excluded_as_sender_stall"] == 46
    assert ds["count"] == 1 and max(ds["silences_s"]) == pytest.approx(1.5745, abs=1e-3)
    lo, hi = st["rate_ci95_per_host_day"]
    assert lo < st["rate_per_host_day"] < hi


def test_stall_term_matches_the_stall_formula_by_hand():
    d, u, w, vote = [0.004, 0.02], np.array([0.01]), np.array([1.0]), 0.03
    load, elections = MG._stall_terms(d, 86400.0, u, w, vote)        # one event per second
    assert load == pytest.approx(((0.004) + (0.01 + vote)) / 2)        # D if D <= U, else U + vote
    assert elections == pytest.approx(0.5)


def _model(**over):
    base = {"leader_stalls": {"durations_s": [], "rate_per_host_day": 0.0},
            "link_silences": {"outages_s": [], "rate_per_link_day": 0.0},
            "disruptions": {"silences_s": [0.5], "rate_per_region_pair_day": 1.0}}
    base.update(over)
    return base


def test_region_disruption_needs_a_quorum_of_followers_in_one_region():
    T, u, w = 0.1, np.array([0.12]), np.array([1.0])
    spread = MG.overlay(T, ["r1", "r1", "r2", "r2", "r3"], _model(), u, w, 0.03)
    assert spread["measured_disruption_exposed_pairs"] == 0 and spread["measured_unavailability"] == 0
    packed = MG.overlay(T, ["r1", "r2", "r2", "r2", "r3"], _model(), u, w, 0.03)
    # 3 of 5 voters in r2 form a quorum; leaders outside r2 (2 of 5) are exposed to r1->r2 / r3->r2.
    assert packed["measured_disruption_exposed_pairs"] == pytest.approx(2 / 5)
    assert packed["measured_disruption_elections_per_day"] == pytest.approx(2 / 5)
    assert packed["measured_unavailability"] > 0


def test_link_elections_need_enough_cross_region_followers():
    T, u, w = 0.005, np.array([0.006]), np.array([1.0])
    links = _model(link_silences={"outages_s": [0.02] * 10, "rate_per_link_day": 1e4},
                   disruptions={"silences_s": [], "rate_per_region_pair_day": 0.0})
    wide = MG.overlay(T, ["r1", "r2", "r3", "r4", "r5"], links, u, w, 0.03)["measured_link_elections_per_day"]
    narrow = MG.overlay(T, ["r1", "r1", "r1", "r1", "r2"], links, u, w, 0.03)["measured_link_elections_per_day"]
    assert wide > 0 and narrow < wide       # mostly same-Region followers never go silent together
    with pytest.raises(ValueError):
        MG.overlay(T, ["r1", "r2"], links, u, w, 0.03)


def test_main_v5_records_measured_model_and_regions(monkeypatch, tmp_path):
    placements = [["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "e", "f", "g"]]
    regions = dict(zip("abcdefg", ["us-east-1", "us-east-1", "us-east-2", "us-east-2", "us-west-2", "us-west-1",
                                   "us-west-2"]))
    monkeypatch.setattr(E.K, "load_row", lambda p: json.loads(p.read_text()))
    monkeypatch.setattr(E.K, "deployment", lambda row, budget: [tuple(p) for p in row["placements"]])
    monkeypatch.setattr(E.K, "machines", lambda *args: {m: SimpleNamespace(node_config=SimpleNamespace(region=r))
                                                        for m, r in regions.items()})
    monkeypatch.setattr(E.K, "placement_seed", lambda p: len(p))
    monkeypatch.setattr(E.K, "mc_stats", lambda *a, **k: pytest.fail("MC must be reused"))
    row, prev = _write_prev(tmp_path, placements)
    out = tmp_path / "v5.json"
    assert E.main(["--row", str(row), "--output", str(out), "--timeouts-s", "2", "0.005", "--runs", "2",
                   "--threads", "1", "--reuse-mc", str(prev)]) == 0
    doc = json.loads(out.read_text())
    assert set(doc["scenarios"]) == {"low", "high", "low+measured", "high+measured"}
    assert doc["measured_gaps_model"]["leader_stalls"]["n"] == 88
    assert doc["measured_gaps_model"]["placement_regions"]["a|b|c|d|e"] == ["us-east-1", "us-east-1", "us-east-2",
                                                                            "us-east-2", "us-west-2"]
    r = {x["timeout_s"]: x for x in doc["deployments"]["1x"]["results"]}
    assert r[0.005]["network"]["low+measured"]["measured_stall_elections_per_day"] > 1
    assert r[2.0]["network"]["low+measured"]["measured_stall_elections_per_day"] == 0
    assert r[2.0]["network"]["low+measured"]["measured_unavailability"] > 0
    assert r[2.0]["network"]["low"]["measured_unavailability"] == 0
    for t in (0.005, 2.0):
        assert r[t]["network"]["low+measured"]["mean_availability"] < r[t]["network"]["low"]["mean_availability"]


# -- v6: no pre-vote ---------------------------------------------------------------------------------------

def _mg():
    return E.MG


def _events(stalls=(), stall_rate=0.0, outages=(), link_rate=0.0):
    return {"leader_stalls": {"durations_s": list(stalls), "rate_per_host_day": stall_rate},
            "link_silences": {"outages_s": list(outages), "rate_per_link_day": link_rate}}


@pytest.mark.parametrize("T,u,expect_elections", [(1.0, 1.2, 1.0), (0.5, 0.6, 2.0), (2.0, 2.5, 0.0)])
def test_no_prevote_interruption_costs_elections_only(T, u, expect_elections):
    v, r = 0.03, 4.0
    out = _mg().overlay_no_prevote(T, ["a", "b", "c"], _events(), [u], [1.0], v,
                                   interruption={"duration_s": 1.5, "per_day": r})
    assert out["measured_interruption_elections_per_day"] == pytest.approx(r * expect_elections)
    assert out["measured_load"] == pytest.approx(r / 86400 * expect_elections * (u + v))


def test_no_prevote_interruption_every_second_counts_the_freeze_when_no_election_follows():
    out = _mg().overlay_no_prevote(2.0, ["a", "b", "c"], _events(), [2.5], [1.0], 0.03,
                                   interruption={"duration_s": 1.5, "per_day": 1.0}, accounting="every-second")
    assert out["measured_interruption_elections_per_day"] == 0
    assert out["measured_load"] == pytest.approx(1.5 / 86400)


def test_no_prevote_stalls_cost_only_their_elections():
    v, R = 0.03, 86400.0
    ev = _events(stalls=[0.003, 0.02], stall_rate=R)
    out = _mg().overlay_no_prevote(0.01, ["a", "b", "c"], ev, [0.01], [1.0], v)
    assert out["measured_stall_elections_per_day"] == pytest.approx(R * 0.5)
    assert out["measured_load"] == pytest.approx(0.5 * (0.01 + v))
    every = _mg().overlay_no_prevote(0.01, ["a", "b", "c"], ev, [0.01], [1.0], v, accounting="every-second")
    assert every["measured_load"] == pytest.approx((0.003 + 0.01) / 2 + v * 0.5)


def test_no_prevote_any_wan_follower_silence_forces_an_election_without_a_quorum():
    v, rate = 0.03, 10.0
    regions = ["A", "A", "B", "B", "C"]          # WAN followers per leader: 3, 3, 3, 3, 4 -> mean 3.2
    out = _mg().overlay_no_prevote(0.01, regions, _events(outages=[0.05], link_rate=rate), [0.02], [1.0], v)
    assert out["measured_link_elections_per_day"] == pytest.approx(rate * 3.2)
    assert out["measured_load"] == pytest.approx(rate * 3.2 / 86400 * (0.02 + v))
    short = _mg().overlay_no_prevote(1.0, regions, _events(outages=[0.05], link_rate=rate), [1.2], [1.0], v)
    assert short["measured_link_elections_per_day"] == 0


def test_no_prevote_loss_needs_only_one_follower():
    T, n, p = 0.01, 5, 0.2
    scen = {"rate_per_h": 0.0, "x_m": 0.05, "alpha": 1.5}
    u, w = np.array([0.012]), np.array([1.0])         # k = ceil(0.012 / 0.002) = 6
    on = E.network_model(T, n, scen, p_loss=p, vote_s=0.03, detection=u, weights=w)
    off = E.network_model(T, n, scen, p_loss=p, vote_s=0.03, detection=u, weights=w, pre_vote=False)
    any_rate = (1 - (1 - p ** 6) ** 4) / (T / 5)
    assert off["loss_spurious_per_day"] == pytest.approx(any_rate * 86400)
    assert off["loss_spurious_per_day"] > on["loss_spurious_per_day"]
    assert off["loss_unavailability"] == pytest.approx(-math.expm1(-any_rate * (0.012 + 0.03)))


def test_no_prevote_cli_defaults_and_guards():
    a = E.parse_args(["--no-pre-vote"])
    assert a.output == E.NOPREVOTE_OUTPUT and a.measured_gaps == E.LOADED_RUN
    assert (a.interruption_s, a.interruptions_per_day) == (1.5, 1.0)
    for bad in (["--no-pre-vote", "--no-measured-gaps"], ["--no-pre-vote", "--election-model", "uniform"],
                ["--no-pre-vote", "--interruption-s", "0"]):
        with pytest.raises(SystemExit):
            E.parse_args(bad)
    proto = E.scaled_protocol(0.05, pre_vote=False)
    assert proto.pre_vote is False and proto.election_timeout_s == 0.05
