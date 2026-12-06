"""Raft election-timeout what-if: 1x faults and two additional residual-stall rates.

    python scripts/figs/election_timeout.py [--runs 500000] [--horizon-h 24]
    python scripts/figs/render.py election

Election model (default ``measured-scaled``): each RSM's measured TiKV election law at
T = 1 s (data/election_profiles/, selected by RSM size) is extrapolated to timeout T as
x_T = (x - 2RTT) * T + 2RTT for every measured duration x, keeping its weight. The scaled
part T * (x - 2RTT) is the detection time to a campaign; 2RTT (pre-vote + real-vote round,
measured per RF) is held fixed. At T = 1 s this is exactly the measurement. The scaling is an
extrapolation, not a measurement at other timeouts. ``--election-model uniform`` reproduces the
earlier Uniform(T, 2T) + one fixed vote round model (v2 results).

The default sweep is 5 ms--60 s. Rust MC supplies failure-only protocol time
availability for a fixed deployment. An independent analytic overlay adds
leader-local stalls and an independent-heartbeat-loss approximation. BOTH stall
scenarios enter the main availability calculation; every unavailable second is
counted, without applying a request deadline to just one source of downtime.

Stall rates and duration shape are sensitivity ASSUMPTIONS, not measurements.
For D ~ Pareto(x_m, alpha) and detection time U (measured-scaled: the empirical
T * (x - 2RTT); uniform model: Uniform(T, 2T)), a stall blocks service for D if
D <= U, otherwise U + vote_s (2RTT, or the fixed vote round). An already-started
election must finish even if the old leader resumes sooner. The default duration
law is unbounded; --stall-max-s optionally conditions D below an explicit limit.
The overlay represents additional non-crash processing/transport stalls, NOT
baseline restart/reboot, maintenance or regional-failure episodes. No canonical
10 s pause cutoff is assumed. See docs/plans/figs-02-raft-election-spurious.md for
calibration, independence assumptions and the limits of the single-round model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import heartbeat_jitter as HJ  # noqa: E402
import measured_gaps as MG  # noqa: E402

VOTE_S = 0.1
ELECTION_MODELS = ("measured-scaled", "uniform")
# 2RTT (pre-vote round + real-vote round, including vote persistence) per RSM size: median winner
# pre-candidate -> Leader interval over every single-term election in attempt electcal-rf357-batch-h0-t1-20261126b
# (n = 2,792 / 2,847 / 2,609; asynchronous TiKV log times, ms resolution). RF3 quorums often need Oregon;
# RF5/RF7 can form an East-only quorum. Other sizes use the same nearest-size rule as the profiles.
TWO_RTT_S = {3: 0.095, 5: 0.027, 7: 0.028}
DEFAULT_TIMEOUTS_S = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60)
DEFAULT_STALL_RATES_PER_H = (1 / 24, 1.0)
DEFAULT_ROW = K.ROOT / "outputs/figs/deployments/rows/x1-rho1.json"
DEFAULT_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-measured-v3.json"
JITTER_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-measured-jitter-v4.json"
GAPS_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-measured-gaps-v5.json"
NOPREVOTE_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-noprevote-v6.json"
NOPREVOTE_JOINT_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-noprevote-joint-v6.json"
LOADED_RUN = K.ROOT / "outputs/pingpair/pingpair-va-oh-stress-20261202-041658"
LEGACY_OUTPUT = K.ROOT / "outputs/figs/whatif/election_timeout-1x-spurious-v2.json"


def measured_size(n: int) -> int:
    from powder.faults.election_profiles import measured_election_times
    return measured_election_times().size_for(n)


def scaled_election_law(T: float, n: int):
    """(durations, weights) of the measured law for an RSM of ``n`` voters, extrapolated to timeout T."""
    from powder.faults.election_profiles import measured_election_times
    if not math.isfinite(T) or T <= 0:
        raise ValueError("require a positive finite timeout")
    rf = measured_size(n)
    law = measured_election_times().for_size(rf)
    x = np.array([c.value for c in law.components], dtype=float)
    two_rtt = TWO_RTT_S[rf]
    if np.any(x < two_rtt):
        raise ValueError("a measured election is shorter than 2RTT; the scaling would be negative")
    return (x - two_rtt) * T + two_rtt, np.asarray(law.weights, dtype=float), two_rtt


def scaled_protocol(T: float, pre_vote: bool = True):
    """Raft protocol whose per-RSM-size election law is the measured law scaled to timeout T.

    ``pre_vote=False`` makes reconnecting members cut off for their timeout force an election (Rust MC)."""
    from powder.simulation import Constant, ElectionTimesByRSMSize, RaftLikeProtocol
    from powder.simulation.distributions import Mixture
    laws = {}
    for rf in TWO_RTT_S:
        values, weights, _ = scaled_election_law(T, rf)
        laws[rf] = Mixture(weights=list(weights), components=[Constant(float(v)) for v in values])
    return RaftLikeProtocol(election_time_dist=ElectionTimesByRSMSize(laws, fingerprint=f"scaled-T{T!r}"),
                            **({} if pre_vote else {"pre_vote": False, "election_timeout_s": T}))


def election_timing(model: str, T: float, n: int, vote_s: float = VOTE_S):
    """(detection samples, weights or None, vote seconds) for the stall/loss overlay."""
    if model == "uniform":
        return None, None, vote_s
    values, weights, two_rtt = scaled_election_law(T, n)
    return values - two_rtt, weights, two_rtt


def pareto_sf(x, x_m, alpha, max_s=None):
    """P(D > x), optionally conditioned on D < max_s (not capped at max_s)."""
    x = np.asarray(x, dtype=float)
    sf = np.where(x <= x_m, 1.0, (x_m / np.maximum(x, x_m)) ** alpha)
    if max_s is not None:
        tail = (x_m / max_s) ** alpha
        sf = np.where(x >= max_s, 0.0, np.maximum(0.0, sf - tail) / (1 - tail))
    return sf


def pareto_mean_min(c, x_m, alpha, max_s=None):
    """E[min(D, c)] for the same (optionally conditional) Pareto as pareto_sf."""
    c = np.asarray(c, dtype=float)
    if max_s is not None:
        c = np.minimum(c, max_s)
    if math.isclose(alpha, 1.0):
        above = x_m + x_m * np.log(np.maximum(c, x_m) / x_m)
    else:
        above = x_m + x_m ** alpha * (np.maximum(c, x_m) ** (1 - alpha) - x_m ** (1 - alpha)) / (1 - alpha)
    mean = np.where(c <= x_m, c, above)
    if max_s is not None:
        tail = (x_m / max_s) ** alpha
        mean = (mean - tail * c) / (1 - tail)
    return mean


def _uniform_mean(values):
    """Trapezoidal mean on a uniform grid (no endpoint over-weighting)."""
    return float(np.mean((values[:-1] + values[1:]) * 0.5))


def _majority_missed(n: int, k: np.ndarray, p_loss: float) -> np.ndarray:
    """P(a majority of all voters, among the n-1 followers, miss k consecutive heartbeats)."""
    majority = n // 2 + 1
    link = np.power(float(p_loss), np.asarray(k, dtype=float))
    return sum(math.comb(n - 1, j) * link ** j * (1 - link) ** (n - 1 - j) for j in range(majority, n))


def loss_elections_per_s_empirical(T: float, n: int, p_loss: float, detection: np.ndarray,
                                   weights: np.ndarray) -> float:
    """``loss_elections_per_s`` with an empirical detection time U: k = ceil(U / h), h = T/5."""
    h = T / 5
    k = np.maximum(1, np.ceil(detection / h - 1e-9))
    return float(np.sum(weights * _majority_missed(n, k, p_loss))) / h


def loss_elections_per_s(T: float, n: int, p_loss: float) -> float:
    """Rare independent-heartbeat-loss approximation, not a burst-loss model.

    With pre-vote/check-quorum, a lone isolated follower cannot depose the leader:
    a majority of all voters must miss heartbeats. For heartbeat h = T/5 and
    U ~ Uniform(T, 2T), ceil(U/h) is uniformly 6..10, except measure-zero endpoints.
    Sum the binomial majority-loss probability, then allow one attempt per h.
    Overlapping missed-heartbeat windows make this an approximate event-rate bound.
    """
    majority = n // 2 + 1
    prob = 0.0
    for k in range(6, 11):
        link_loss = p_loss ** k
        prob += sum(math.comb(n - 1, j) * link_loss ** j * (1 - link_loss) ** (n - 1 - j)
                    for j in range(majority, n)) / 5
    return prob * 5 / T


def network_model(T: float, n: int, scen: dict, p_loss: float = 1e-3, grid: int = 2001,
                  vote_s: float = VOTE_S, detection=None, weights=None, regions=None, pre_vote: bool = True) -> dict:
    """Additional stall/loss downtime and elections for one otherwise healthy RSM.

    Poisson interval coverage gives A_overlay = exp(-rate * E[blocked]). Combining
    that with MC assumes independence and a stationary residual-stall process;
    this is an analytic overlay, not a joint packet-level simulation.
    """
    if not math.isfinite(T) or T <= 0 or n < 3 or grid < 2:
        raise ValueError("require a positive finite timeout, at least 3 replicas and grid >= 2")
    if not math.isfinite(vote_s) or vote_s < 0 or not 0 <= p_loss <= 1:
        raise ValueError("require a finite nonnegative vote duration and packet loss in [0, 1]")
    rate, x_m, alpha = (float(scen[k]) for k in ("rate_per_h", "x_m", "alpha"))
    max_s = scen.get("max_s")
    if not all(math.isfinite(x) for x in (rate, x_m, alpha)) or rate < 0 or x_m <= 0 or alpha <= 0:
        raise ValueError("require a finite nonnegative stall rate and positive finite Pareto parameters")
    if max_s is not None and (not math.isfinite(max_s) or max_s <= x_m):
        raise ValueError("stall max_s must be finite and greater than x_m")

    if detection is None:
        u = np.linspace(T, 2 * T, grid)
        exceedance = _uniform_mean(pareto_sf(u, x_m, alpha, max_s))
        pre_vote_blocked = _uniform_mean(pareto_mean_min(u, x_m, alpha, max_s))
        loss_rate_s = loss_elections_per_s(T, n, p_loss)
    else:
        u, w = np.asarray(detection, dtype=float), np.asarray(weights, dtype=float)
        if u.shape != w.shape or not np.all(u > 0) or not math.isclose(float(w.sum()), 1.0, rel_tol=1e-9):
            raise ValueError("empirical detection needs positive samples with weights summing to 1")
        exceedance = float(np.sum(w * pareto_sf(u, x_m, alpha, max_s)))
        pre_vote_blocked = float(np.sum(w * pareto_mean_min(u, x_m, alpha, max_s)))
        loss_rate_s = loss_elections_per_s_empirical(T, n, p_loss, u, w)
    blocked = pre_vote_blocked + vote_s * exceedance
    rate_s = rate / 3600
    if not pre_vote:
        # v6: stalls cost availability only through the elections they cause; any one follower that misses
        # k = ceil(U/h) heartbeats campaigns and, once heard, deposes the leader (one full election).
        mu, mw = (u, w) if detection is not None else (np.linspace(T, 2 * T, grid), np.full(grid, 1 / grid))
        election_s = float(np.sum(mw * mu)) + vote_s
        blocked = election_s * exceedance if scen.get("accounting", "elections-only") == "elections-only" else blocked
        k = np.maximum(1, np.ceil(mu / (T / 5) - 1e-9))
        any_missed = 1 - np.power(1 - np.power(float(p_loss), k), n - 1)
        loss_rate_s = float(np.sum(mw * any_missed)) / (T / 5)
    jitter = scen.get("jitter")
    jitter_rate_s = (HJ.jitter_elections_per_s(T, n, jitter["median_s"], jitter["sigma"]) if jitter else 0.0)
    jitter_load = jitter_rate_s * vote_s
    measured = {"measured_stall_elections_per_day": 0.0, "measured_link_elections_per_day": 0.0,
                "measured_disruption_elections_per_day": 0.0, "measured_unavailability": 0.0, "measured_load": 0.0}
    if scen.get("measured"):
        if regions is None or len(regions) != n:
            raise ValueError("the measured-gap model needs each voter's Region")
        mu, mw = (u, w) if detection is not None else (np.linspace(T, 2 * T, grid), np.full(grid, 1 / grid))
        if pre_vote:
            measured = MG.overlay(T, list(regions), MG.load(scen["measured"]["run"]), mu, mw, vote_s)
            measured.pop("measured_disruption_exposed_pairs", None)
        else:
            measured = MG.overlay_no_prevote(T, list(regions), MG.load(scen["measured"]["run"]), mu, mw, vote_s,
                                             interruption=scen.get("interruption"),
                                             accounting=scen.get("accounting", "elections-only"))
    stall_load = rate_s * blocked
    loss_load = loss_rate_s * (vote_s if pre_vote else election_s)
    return {
        "spurious_per_day": rate_s * exceedance * K.DAY_S,
        "loss_spurious_per_day": loss_rate_s * K.DAY_S,
        "timeout_exceedance_probability": exceedance,
        "mean_blocked_s_per_stall": blocked,
        "mean_vote_s_per_stall": vote_s * exceedance,
        "jitter_spurious_per_day": jitter_rate_s * K.DAY_S,
        **{k: v for k, v in measured.items() if k != "measured_load"},
        "stall_unavailability": -math.expm1(-stall_load),
        "loss_unavailability": -math.expm1(-loss_load),
        "jitter_unavailability": -math.expm1(-jitter_load),
        "spurious_unavailability": -math.expm1(-stall_load - loss_load - jitter_load - measured["measured_load"]),
        "uptime_factor": math.exp(-stall_load - loss_load - jitter_load - measured["measured_load"]),
    }


def availability_summary(mean: float, se: float) -> dict:
    """Conditional normal-approximation MC CI; None denotes unbounded nines."""
    mean = min(1.0, max(0.0, mean))
    lo, hi = max(mean - 1.96 * se, 0.0), min(mean + 1.96 * se, 1.0)

    def nines(a):
        return K.nines(a) if a < 1 else None

    return {"mean_availability": mean, "downtime_s_per_day": (1 - mean) * K.DAY_S,
            "se": se, "nines": nines(mean),
            "availability_ci95": [lo, hi], "nines_ci95": [nines(lo), nines(hi)]}


def aggregate_timeout(T: float, counts: Counter, stats: dict, scenarios: dict, *, horizon_h: float,
                      vote_s: float = VOTE_S, p_loss: float = 1e-3, election_model: str = "uniform",
                      regions: dict | None = None, pre_vote: bool = True, joint_se: float | None = None) -> dict:
    """Weight repeated placements, applying each placement's overlay before averaging.

    Repeated placements share an MC estimate, so their SE coefficient is their
    multiplicity (not its square root). Overlay uncertainty is NOT in these CIs.
    """
    n_rsm = sum(counts.values())
    mean = sum(c * stats[(T, p)].mean for p, c in counts.items()) / n_rsm
    se = math.sqrt(sum((c * stats[(T, p)].se) ** 2 for p, c in counts.items())) / n_rsm
    if joint_se is not None:   # joint MC: one deployment-level s.e. from the per-run spread (RSMs share faults)
        se = joint_se
    elections = sum(c * stats[(T, p)].elections_mean for p, c in counts.items()) / n_rsm * 24 / horizon_h
    network = {}
    timing = {p: election_timing(election_model, T, len(p), vote_s) for p in counts}
    for name, scenario in scenarios.items():
        per = [(c, stats[(T, p)], network_model(T, len(p), scenario, p_loss=p_loss, vote_s=timing[p][2],
                                                 detection=timing[p][0], weights=timing[p][1],
                                                 **({} if pre_vote else {"pre_vote": False}),
                                                 **({"regions": regions[p]} if regions else {})))
               for p, c in counts.items()]
        diagnostics = {key: sum(c * model[key] for c, _, model in per) / n_rsm for key in per[0][2]}
        combined = sum(c * st.mean * model["uptime_factor"] for c, st, model in per) / n_rsm
        combined_se = math.sqrt(sum((c * st.se * model["uptime_factor"]) ** 2 for c, st, model in per)) / n_rsm
        if joint_se is not None:   # the overlay factors are deterministic; scale the joint s.e. by their mean
            combined_se = joint_se * sum(c * model["uptime_factor"] for c, _, model in per) / n_rsm
        network[name] = {
            **diagnostics, **availability_summary(combined, combined_se),
            "total_elections_per_rsm_day": elections + diagnostics["spurious_per_day"]
            + diagnostics["loss_spurious_per_day"] + diagnostics["jitter_spurious_per_day"]
            + diagnostics.get("measured_stall_elections_per_day", 0.0)
            + diagnostics.get("measured_link_elections_per_day", 0.0)
            + diagnostics.get("measured_disruption_elections_per_day", 0.0)
            + diagnostics.get("measured_interruption_elections_per_day", 0.0),
        }
    # Idealized region: the timeout is no longer than the vote rounds it must precede.
    vote_max = max(t[2] for t in timing.values())
    return {"timeout_s": T, "below_vote_round": T <= vote_max, "vote_round_s": vote_max,
            "failure_only": availability_summary(mean, se), "failure_elections_per_rsm_day": elections,
            "network": network}


def write_csv(path: Path, rows: list[dict], scenarios: dict) -> None:
    fields = ["timeout_s", "scenario", "stall_rate_per_h", "failure_only_availability", "failure_only_nines",
              "mean_availability", "downtime_s_per_day", "se", "nines", "nines_ci95_low", "nines_ci95_high", "stall_unavailability",
              "loss_unavailability", "jitter_unavailability", "failure_elections_per_rsm_day", "spurious_per_day",
              "loss_spurious_per_day", "jitter_spurious_per_day", "jitter_sigma", "measured_unavailability",
              "measured_stall_elections_per_day", "measured_link_elections_per_day",
              "measured_disruption_elections_per_day", "measured_interruption_elections_per_day",
              "total_elections_per_rsm_day", "below_vote_round"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for name, scenario in scenarios.items():
                model = row["network"][name]
                writer.writerow({
                    "timeout_s": row["timeout_s"], "scenario": name, "stall_rate_per_h": scenario["rate_per_h"],
                    "failure_only_availability": row["failure_only"]["mean_availability"],
                    "failure_only_nines": row["failure_only"]["nines"],
                    **{k: model[k] for k in ("mean_availability", "downtime_s_per_day", "se", "nines", "stall_unavailability",
                                            "loss_unavailability", "jitter_unavailability", "spurious_per_day",
                                            "loss_spurious_per_day", "jitter_spurious_per_day",
                                            "total_elections_per_rsm_day")},
                    "jitter_sigma": (scenario.get("jitter") or {}).get("sigma"),
                    **{k: model.get(k, 0.0) for k in ("measured_unavailability", "measured_stall_elections_per_day",
                                                       "measured_link_elections_per_day",
                                                       "measured_disruption_elections_per_day",
                                                       "measured_interruption_elections_per_day")},
                    "nines_ci95_low": model["nines_ci95"][0], "nines_ci95_high": model["nines_ci95"][1],
                    "failure_elections_per_rsm_day": row["failure_elections_per_rsm_day"],
                    "below_vote_round": row["below_vote_round"],
                })


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=Path, default=DEFAULT_ROW, help="saved 1x fleet deployment")
    ap.add_argument("--budget", default="0.5")
    ap.add_argument("--timeouts-s", type=float, nargs="+", default=list(DEFAULT_TIMEOUTS_S))
    ap.add_argument("--stall-rates-per-h", type=float, nargs=2, default=list(DEFAULT_STALL_RATES_PER_H),
                    metavar=("LOW", "HIGH"), help="two additional residual-stall arrival rates, not election rates")
    ap.add_argument("--stall-min-s", type=float, default=0.05)
    ap.add_argument("--stall-max-s", type=float, default=None,
                    help="optional conditional duration cutoff; default unbounded (no canonical 10 s cutoff)")
    ap.add_argument("--stall-alpha", type=float, default=1.5)
    ap.add_argument("--election-model", choices=ELECTION_MODELS, default="measured-scaled",
                    help="measured-scaled (default): measured T=1s law per RSM size, scaled to T; "
                         "uniform: legacy Uniform(T,2T) + --vote-round-s")
    ap.add_argument("--vote-round-s", type=float, default=VOTE_S, help="uniform model only")
    ap.add_argument("--packet-loss", type=float, default=1e-3, help="independent per-heartbeat loss assumption")
    ap.add_argument("--jitter-sigmas", nargs="*", choices=sorted(HJ.JITTER_SIGMAS), default=[],
                    help="legacy v4 lognormal heartbeat-jitter scenarios from Pingmesh (body and/or tail); off by default")
    ap.add_argument("--measured-gaps", type=Path, default=MG.DEFAULT_RUN,
                    help="ping-pair run whose measured stalls/gaps/disruptions replace the lognormal (v5)")
    ap.add_argument("--no-measured-gaps", action="store_true", help="omit the measured-gap scenarios")
    ap.add_argument("--jitter-median-s", type=float, default=HJ.JITTER_MEDIAN_S)
    ap.add_argument("--reuse-mc", type=Path, default=None,
                    help="reuse failure-only MC per-placement results from a previous run with identical inputs")
    ap.add_argument("--no-pre-vote", action="store_true",
                    help="v6: Raft without pre-vote (MC and overlay); loaded-run events plus a daily interruption")
    ap.add_argument("--interruption-s", type=float, default=1.5, help="--no-pre-vote: leader cut-off duration")
    ap.add_argument("--interruptions-per-day", type=float, default=1.0, help="--no-pre-vote: per RSM-day")
    ap.add_argument("--joint-runs", type=int, default=0,
                    help="re-estimate failure availability with the joint deployment MC (all RSMs on shared fault "
                         "timelines; powder.faults.joint_mc), this many runs per timeout; election counts stay from "
                         "the per-placement MC (--reuse-mc or a fresh run)")
    ap.add_argument("--joint-seed", type=int, default=2 * 10**9)
    ap.add_argument("--runs", type=int, default=500_000)
    ap.add_argument("--horizon-h", type=float, default=24.0)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--output", type=Path, default=None,
                    help=f"default {DEFAULT_OUTPUT.name} (measured-scaled) or {LEGACY_OUTPUT.name} (uniform)")
    a = ap.parse_args(argv)
    if a.no_pre_vote:
        if a.election_model != "measured-scaled" or a.no_measured_gaps or a.jitter_sigmas:
            ap.error("--no-pre-vote needs the measured-scaled law and measured gaps, without jitter scenarios")
        if not (math.isfinite(a.interruption_s) and a.interruption_s > 0 and math.isfinite(a.interruptions_per_day)
                and a.interruptions_per_day >= 0):
            ap.error("interruption duration must be positive and its rate nonnegative")
        if a.measured_gaps == MG.DEFAULT_RUN:
            a.measured_gaps = LOADED_RUN
    if a.joint_runs < 0 or (a.joint_runs and a.joint_runs < 2):
        ap.error("--joint-runs must be 0 (off) or >= 2")
    if a.output is None and a.no_pre_vote:
        a.output = NOPREVOTE_JOINT_OUTPUT if a.joint_runs else NOPREVOTE_OUTPUT
    if a.output is None:
        a.output = (LEGACY_OUTPUT if a.election_model == "uniform" else JITTER_OUTPUT if a.jitter_sigmas
                    else DEFAULT_OUTPUT if a.no_measured_gaps else GAPS_OUTPUT)
    if a.jitter_sigmas and (not math.isfinite(a.jitter_median_s) or a.jitter_median_s <= 0):
        ap.error("jitter median must be positive and finite")
    if a.runs < 2 or a.threads < 1 or not math.isfinite(a.horizon_h) or a.horizon_h <= 0:
        ap.error("require runs >= 2, threads >= 1 and a positive finite horizon")
    if not all(math.isfinite(t) and t > 0 for t in a.timeouts_s) or len(set(a.timeouts_s)) != len(a.timeouts_s):
        ap.error("timeouts must be distinct, finite and positive")
    a.timeouts_s.sort()
    low, high = a.stall_rates_per_h
    if not math.isfinite(low) or not math.isfinite(high) or not 0 <= low < high:
        ap.error("stall rates must be finite and satisfy 0 <= LOW < HIGH")
    scenario = {"rate_per_h": high, "x_m": a.stall_min_s, "alpha": a.stall_alpha, "max_s": a.stall_max_s}
    try:
        network_model(a.timeouts_s[0], 3, scenario, p_loss=a.packet_loss, vote_s=a.vote_round_s)
    except ValueError as e:
        ap.error(str(e))
    return a


def reuse_mc(a, counts: Counter, *, row_sha: str):
    """Load failure-only MC results from a previous run, refusing any input mismatch."""
    prev_path = a.reuse_mc
    prev = json.loads(prev_path.read_text())
    dep = prev["deployments"]["1x"]
    model = prev.get("election_model")
    checks = {
        "runs": prev["runs"] == a.runs, "horizon": prev["horizon_h"] == a.horizon_h,
        "timeouts": set(a.timeouts_s) <= set(prev["timeouts_s"]),
        "row": dep["row_sha256"] == row_sha, "budget": dep["budget"] == a.budget,
        "catalogue": prev["catalogue_sha256"] == hashlib.sha256((K.ROOT / K.CATALOGUE).read_bytes()).hexdigest(),
        "scenario": prev["scenario_id"] == K.SCENARIO,
        "pre_vote": prev.get("pre_vote", True) == (not a.no_pre_vote),
        "election_model": (isinstance(model, dict) and model.get("name") == a.election_model) if a.election_model
        == "measured-scaled" else model == "effective timeout Uniform(T, 2T), then one successful vote round",
    }
    if a.election_model == "measured-scaled":
        from powder.faults.election_profiles import MEASURED_PROFILES
        checks["profiles"] = all(model["profiles"][str(rf)]["profile_sha256"] == sha
                                 for rf, (_, sha) in MEASURED_PROFILES.items())
        checks["two_rtt"] = model["two_rtt_s"] == {str(k): v for k, v in TWO_RTT_S.items()}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise ValueError(f"cannot reuse MC from {prev_path}: mismatched {bad}")
    stats = {}
    for r in dep["per_placement"]:
        p = tuple(r["machines"])
        if r["timeout_s"] in a.timeouts_s:
            if p not in counts or r["count"] != counts[p] or r["seed"] != K.placement_seed(p):
                raise ValueError(f"cannot reuse MC from {prev_path}: placement/seed mismatch")
            stats[(r["timeout_s"], p)] = SimpleNamespace(mean=r["mean"], se=r["se"], elections_mean=r["elections_mean"])
    if len(stats) != len(a.timeouts_s) * len(counts):
        raise ValueError(f"cannot reuse MC from {prev_path}: incomplete placement-timeout results")
    return stats, {"path": str(prev_path.relative_to(K.ROOT)) if prev_path.is_relative_to(K.ROOT) else str(prev_path),
                   "sha256": hashlib.sha256(prev_path.read_bytes()).hexdigest()}


def main(argv=None) -> int:
    a = parse_args(argv)
    t0 = time.time()
    scenarios = {}
    if a.no_pre_vote:
        run = {"run": str(a.measured_gaps.resolve())}
        cut = {"duration_s": a.interruption_s, "per_day": a.interruptions_per_day}
        none = {"rate_per_h": 0.0, "x_m": a.stall_min_s, "alpha": a.stall_alpha, "max_s": a.stall_max_s}
        scenarios = {"loaded+interruption": {**none, "measured": run, "interruption": cut},
                     "loaded": {**none, "measured": run},
                     "loaded+interruption every-second": {**none, "measured": run, "interruption": cut,
                                                          "accounting": "every-second"}}
    for name, rate in zip(("low", "high"), a.stall_rates_per_h if not a.no_pre_vote else ()):
        stall = {"rate_per_h": rate, "x_m": a.stall_min_s, "alpha": a.stall_alpha, "max_s": a.stall_max_s}
        scenarios[name] = stall
        for jname in a.jitter_sigmas:
            scenarios[f"{name}+jitter-{jname}"] = {**stall, "jitter": {
                "median_s": a.jitter_median_s, "sigma": HJ.JITTER_SIGMAS[jname], "fit": jname}}
        if not a.no_measured_gaps:
            scenarios[f"{name}+measured"] = {**stall, "measured": {"run": str(a.measured_gaps.resolve())}}
    row = K.load_row(a.row)
    scale, price = float(row["rate_scale"]), row["price"]
    if scale != 1.0:
        raise ValueError("this study holds fault rates at 1x; supply a saved 1x deployment")
    dep = K.deployment(row, a.budget)
    if not dep:
        raise ValueError("deployment has no placements")
    counts = Counter(dep)
    by = K.machines(scale, price)
    print(f"[1x] {len(dep)} RSMs, {len(counts)} unique placements, {len(a.timeouts_s)} timeouts; "
          f"extra stalls {a.stall_rates_per_h} per leader-hour (ASSUMED)", flush=True)
    vote_floor = max(TWO_RTT_S[measured_size(n)] for n in map(len, counts)) \
        if a.election_model == "measured-scaled" else a.vote_round_s
    if min(a.timeouts_s) <= vote_floor:
        print(f"WARNING: T <= {vote_floor:g}s is idealized: the timeout is shorter than the vote rounds.", flush=True)
    jobs = [(T, p) for T in a.timeouts_s for p in counts]
    protocols = {T: scaled_protocol(T, pre_vote=not a.no_pre_vote) if a.election_model == "measured-scaled" else K.protocol(T, a.vote_round_s)
                 for T in a.timeouts_s}

    def run(job):
        T, p = job
        return job, K.mc_stats([by[m].node_config for m in p], timeout_s=600, horizon_s=a.horizon_h * 3600,
                               runs=a.runs, seed=K.placement_seed(p), proto=protocols[T])

    stats, reused = {}, None
    if a.reuse_mc is not None:
        stats, reused = reuse_mc(a, counts, row_sha=hashlib.sha256(a.row.read_bytes()).hexdigest())
        print(f"[1x] reused {len(stats)} placement-timeout MC results from {a.reuse_mc}", flush=True)
    else:
        with ThreadPoolExecutor(a.threads) as pool:
            for i, (job, st) in enumerate(pool.map(run, jobs), 1):
                stats[job] = st
                if i % len(counts) == 0:
                    print(f"[1x] {i}/{len(jobs)} placement-timeouts, {time.time() - t0:.0f}s", flush=True)
    joint = {}
    if a.joint_runs:
        from powder.faults.joint_mc import joint_availability
        for T in a.timeouts_s:
            t1 = time.time()
            jr = joint_availability(dep, [], by, protocols[T], K.strategy(600), a.horizon_h * 3600, K.network(),
                                    runs=a.joint_runs, threads=a.threads, seed=a.joint_seed)
            per_p = {}
            for placement, av in zip(dep, jr["per_user_joint_availability"]):
                per_p.setdefault(tuple(placement), []).append(av)
            for p in counts:   # failure availability from the joint runs; elections from the per-placement MC
                old = stats[(T, p)]
                stats[(T, p)] = SimpleNamespace(mean=sum(per_p[p]) / len(per_p[p]), se=0.0,
                                                elections_mean=old.elections_mean)
            joint[T] = {k: jr[k] for k in ("mean_availability", "se", "nines", "nines_ci95", "user_availability",
                                           "all_users_up", "all_users_up_se", "runs", "seed")}
            print(f"[joint] T={T:g}s: {jr['nines']:.3f} nines (+-{1.96 * jr['se']:.2e}), all RSMs up "
                  f"{jr['all_users_up']:.6f}, {time.time() - t1:.0f}s", flush=True)
    regions = {p: [by[m].node_config.region for m in p] for p in counts} if not a.no_measured_gaps else None
    rows = [aggregate_timeout(T, counts, stats, scenarios, horizon_h=a.horizon_h, vote_s=a.vote_round_s,
                              p_loss=a.packet_loss, election_model=a.election_model, regions=regions,
                              pre_vote=not a.no_pre_vote, joint_se=joint[T]["se"] if joint else None)
            for T in a.timeouts_s]
    for r in rows:
        values = []
        for name, model in r["network"].items():
            nines = "unbounded" if model["nines"] is None else f"{model['nines']:.3f}"
            values.append(f"{name} {nines} nines, {model['spurious_per_day']:.4g} stall + "
                          f"{model['jitter_spurious_per_day'] + model.get('measured_stall_elections_per_day', 0) + model.get('measured_link_elections_per_day', 0):.4g} measured/jitter elections/day")
        print(f"[1x] T={r['timeout_s']:g}s: {', '.join(values)}", flush=True)
    measured = a.election_model == "measured-scaled"
    if measured:
        from powder.faults.election_profiles import MEASURED_PROFILES
        election_model = {
            "name": "measured-scaled",
            "description": "x_T = (x - 2RTT) * T + 2RTT for each measured T=1s duration x of the RSM's size, weights kept",
            "two_rtt_s": {str(k): v for k, v in TWO_RTT_S.items()},
            "profiles": {str(rf): {"file": f"data/election_profiles/{name}", "profile_sha256": sha}
                         for rf, (name, sha) in MEASURED_PROFILES.items()},
            "rsm_size_to_profile": {str(n): measured_size(n) for n in sorted(set(map(len, counts)))},
            "detection_for_stalls": "U = T * (x - 2RTT) (empirical); vote = 2RTT",
        }
        limitations = [
            "the T-scaling is an extrapolation of one T = 1 s measurement: split-vote odds, tick granularity and "
            "heartbeat phase are assumed to scale with T; only T = 1 s is measured",
            "2RTT is a per-RF median from asynchronous TiKV log times, held fixed for every T",
            "T <= 2RTT is idealized: the timeout is no longer than the vote rounds it precedes",
            "measured laws: TiKV 8.5.8, hibernation off, Virginia/Ohio/Oregon, low load, peer-network blackhole faults",
            "stationary independent residual stalls; no correlated host stalls or load-induced election feedback",
            "independent heartbeat-loss rare-event approximation; not TCP or correlated burst loss",
            "residual non-crash stalls only; exclude baseline restart/reboot, maintenance and regional-failure episodes",
            "heartbeat interval T/5 co-varies with T; not a sweep of only one TiKV configuration option",
            "protocol time availability is not request-success probability with retries and deadlines",
        ]
    else:
        election_model = "effective timeout Uniform(T, 2T), then one successful vote round"
        limitations = [
            "T <= vote round is idealized: split votes, retries and ordinary heartbeat RTT/jitter are not simulated",
            "effective single randomized timer, not the joint timers of all followers",
            "stationary independent residual stalls; no correlated host stalls or load-induced election feedback",
            "independent heartbeat-loss rare-event approximation; not TCP or correlated burst loss",
            "residual non-crash stalls only; exclude baseline restart/reboot, maintenance and regional-failure episodes",
            "heartbeat interval T/5 co-varies with T; not a sweep of only one TiKV configuration option",
            "protocol time availability is not request-success probability with retries and deadlines",
        ]
    out = {
        "schema_version": 3 if measured else 2, "timeouts_s": a.timeouts_s, "runs": a.runs, "horizon_h": a.horizon_h,
        "scenario_id": K.SCENARIO, "catalogue": K.CATALOGUE, "pre_vote": not a.no_pre_vote,
        "catalogue_sha256": hashlib.sha256((K.ROOT / K.CATALOGUE).read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "vote_round_s": vote_floor, "client_slo_s": 0.0, "packet_loss_probability": a.packet_loss,
        "availability_metric": "protocol time availability; every unavailable second counted for failures and stalls",
        "election_model": election_model,
        "stall_model": "D if D <= U, otherwise U + vote; Pareto (optionally conditioned on D < max_s)",
        "arrival_model": "Poisson stall onsets; exponential inter-arrival times; rate per otherwise healthy leader",
        "composition": "per-placement A_MC * exp(-stall_rate * E[blocked] - loss_election_rate * vote)",
        "scenarios": scenarios,
        "scenario_note": ("stall rates, tail shape and packet loss are sensitivity assumptions, not measurements"
                          + ("; election law measured at T = 1 s and scaled" if measured else "; vote RTT assumed")),
        "ci_note": "95% normal MC intervals conditional on fixed overlay parameters; exclude stall-model uncertainty",
        "limitations": limitations,
        "deployments": {"1x": {
            "row": str(a.row.relative_to(K.ROOT)) if a.row.is_relative_to(K.ROOT) else str(a.row),
            "row_sha256": hashlib.sha256(a.row.read_bytes()).hexdigest(),
            "budget": a.budget, "rate_scale": scale, "price": price, "num_rsms": len(dep),
            "rf_counts": dict(sorted(Counter(map(len, dep)).items())), "unique_placements": len(counts),
            "results": rows,
            "per_placement": [{"timeout_s": T, "machines": list(p), "count": counts[p],
                               "seed": K.placement_seed(p), "mean": st.mean, "se": st.se,
                               "elections_mean": st.elections_mean}
                              for (T, p), st in stats.items()],
        }},
        "seconds": time.time() - t0,
    }
    if a.jitter_sigmas:
        out["jitter_model"] = {
            "source": "Pingmesh (Guo et al., SIGCOMM 2015), DC1 inter-pod TCP RTT on a normal day",
            "pingmesh_rtt_s": HJ.PINGMESH_RTT_S, "median_s": a.jitter_median_s,
            "sigmas": {k: HJ.JITTER_SIGMAS[k] for k in a.jitter_sigmas},
            "description": ("per-heartbeat one-way delay = fixed propagation + lognormal jitter (Pingmesh RTT "
                            "distribution used as one message's jitter, a conservative choice), independent per "
                            "message and link, delivered in order (TCP); heartbeats every T/5; candidate threshold "
                            "Uniform(T, 2T); an election needs q-1 other followers silent >= T (pre-vote/lease); "
                            "each costs 2RTT of downtime"),
            "limitations": [
                "jitter independent across links; leader-side host pauses stay in the stall scenarios",
                "lognormal fits bracket, but do not reproduce, Pingmesh's heavier-than-lognormal tail",
                "datacenter jitter applied to inter-Region links; WAN backbone jitter not added",
                "TiKV tick quantization (100 ms at T = 1 s) ignored in the silence threshold",
            ],
        }
    if not a.no_measured_gaps:
        m = MG.load(str(a.measured_gaps.resolve()))
        out["measured_gaps_model"] = {
            "source_run": m["run"], "days": m["days"], "event_files_sha256": m["event_files_sha256"],
            "leader_stalls": {k: m["leader_stalls"][k] for k in ("per_host", "rate_per_host_day", "rate_ci95_per_host_day")}
            | {"n": len(m["leader_stalls"]["durations_s"]), "max_s": max(m["leader_stalls"]["durations_s"])},
            "link_silences": {k: m["link_silences"][k] for k in ("rate_per_link_day", "rate_ci95_per_link_day",
                                                                 "excluded_as_sender_stall")}
            | {"n": len(m["link_silences"]["outages_s"]), "max_s": max(m["link_silences"]["outages_s"])},
            "disruptions": {k: m["disruptions"][k] for k in ("count", "rate_per_region_pair_day",
                                                             "rate_ci95_per_region_pair_day", "window_utc")}
            | {"max_silence_s": max(m["disruptions"]["silences_s"]) if m["disruptions"]["silences_s"] else None},
            "description": MG.__doc__.strip().split("\n\n")[0],
            "placement_regions": {"|".join(p): r for p, r in regions.items()},
        }
    if a.no_pre_vote:
        out["no_pre_vote_model"] = {
            "interruption": {"duration_s": a.interruption_s, "per_rsm_day": a.interruptions_per_day,
                             "what": "the leader is cut off from every follower (user-chosen, not a measured rate)"},
            "monte_carlo": "a network outage that cut off a live member forces one election when it ends if it "
                           "outlasted the earliest campaign: T(1 + min U) (followers), T(2 + U) (cut-off leader)",
            "overlay": MG.overlay_no_prevote.__doc__.strip(),
            "stall_accounting": "elections-only (headline): stalls cost availability only via the elections they "
                                "cause (user decision 2026-12-04); every-second shown as sensitivity",
        }
        out["stall_model"] = "no pre-vote: every silence outlasting some member's timeout costs one election"
        out["composition"] = "per-placement A_MC * exp(-election load from measured events and interruption)"
        out["scenario_note"] = ("measured: loaded 1 h ping-pair events; interruption duration and rate user-chosen; "
                                "election law measured at T = 1 s with pre-vote on and scaled")
    if joint:
        out["joint_model"] = {
            "estimator": "powder.faults.joint_mc.joint_availability: all 50 RSMs per run on shared fault timelines "
                         "(machines, regions, AZs); deployment mean over RSMs; no gate RSMs in this row",
            "runs_per_timeout": a.joint_runs, "seed": a.joint_seed,
            "composition": "per-RSM joint failure availability x that placement's overlay uptime factor, averaged; "
                           "s.e. = joint per-run s.e. x mean factor; elections from the per-placement MC",
            "per_timeout": {str(T): v for T, v in joint.items()},
        }
    if reused is not None:
        out["mc_reused_from"] = reused
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    write_csv(a.output.with_suffix(".csv"), rows, scenarios)
    print(f"wrote {a.output} and {a.output.with_suffix('.csv')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
