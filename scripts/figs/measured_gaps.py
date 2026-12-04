"""Measured heartbeat-silence model from the 24 h Virginia-Ohio ping-pair run (v5 of the election-timeout what-if).

Replaces the assumed lognormal jitter (v4) with three measured event types (docs/plans/pingpair-va-oh-24h.md):

1. Leader-host stalls: incidents where both of a host's 1 kHz senders fired >= 2 ms late together (within 20 ms).
   They silence every follower of a leader on that host at once and freeze commits, so they enter like the stall
   scenarios: blocked = D if D <= U, else U + 2RTT (an election), with U the measured-scaled detection time.
   Rate per host-day pooled over both hosts.
2. Independent per-link silences: steady-state TCP heartbeat gaps >= 5 ms at a receiver that no stall on the sending
   host explains (mostly one-segment retransmissions, ~15-20 ms, plus receive-side descheduling). Outage
   D = gap - 1 ms (the 1 kHz send interval). With heartbeats every h = T/5 a follower's silence is D + phi,
   phi ~ U(0, h). An election needs the candidate's silence to pass its threshold Uniform(T, 2T) while at least
   q - 1 other followers are silent >= T (pre-vote, leases); links fail independently, so the others' silence
   is a binomial with the per-link fraction of time silent. Only inter-Region links carry these events.
   Each election costs 2RTT. Rate per directed link-day pooled over both directions.
3. Directional Region-pair disruptions: one observed (Virginia -> Ohio, ~16:40 UTC): every link in that direction
   stalled together, giving TCP heartbeat gaps up to 1.57 s. It silences a quorum only if at least q followers sit
   in one other Region than the leader (then: blocked and elected like a stall, using every TCP gap >= 5 ms of the
   episode as a correlated silence). Rate = observed events per directed Region-pair-day, applied to every ordered
   Region pair (an assumption: only one pair was measured).

Limits: one 24 h run on one Region pair and two hosts; the leader-stall rate is dominated by one host with
hypervisor steal on one physical core; TCP recovery measured at 1 kHz (sparser Raft traffic recovers lost segments
more slowly); intra-Region links assumed event-free; same-Region followers assumed not silenced by WAN events.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import binom, chi2

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "outputs/pingpair/pingpair-va-oh-20261201-013343"
HOSTS = {"pp-a": "us-east-1", "pp-b": "us-east-2"}
STALL_MIN_NS, STALL_CLUSTER_NS, GAP_MIN_NS, SEND_INTERVAL_S = 2e6, 20e6, 5e6, 1e-3
DISRUPTION_WINDOW_UTC = ("2026-12-01T16:40:00+00:00", "2026-12-01T16:43:00+00:00")


def _rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f]


def _events(run: Path, host: str):
    d = run / "data" / host
    p = d / "events.jsonl.gz" if (d / "events.jsonl.gz").exists() else d / "events.jsonl"
    return _rows(p), p


def _poisson_ci(k: int, exposure: float):
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    return lo / exposure, chi2.ppf(0.975, 2 * k + 2) / 2 / exposure


@lru_cache(maxsize=None)
def load(run: str = str(DEFAULT_RUN)) -> dict:
    """Extract the three measured event types from a collected ping-pair run."""
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    days = (dt.datetime.fromisoformat(manifest["finished_at"]) -
            dt.datetime.fromisoformat(manifest["measuring_since"])).total_seconds() / 86400
    lo, hi = (dt.datetime.fromisoformat(t).timestamp() * 1e9 for t in DISRUPTION_WINDOW_UTC)
    events, hashes = {}, {}
    for h in HOSTS:
        events[h], path = _events(run, h)
        hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = \
            hashlib.sha256(path.read_bytes()).hexdigest()
    stalls = {}
    for h, rows in events.items():
        late = sorted((e["wall_ns"], e["late_ns"]) for e in rows
                      if e["stream"].endswith("send_lateness") and e["late_ns"] >= STALL_MIN_NS)
        inc = []
        for t, v in late:
            if inc and t - inc[-1][0] <= STALL_CLUSTER_NS:
                inc[-1] = (inc[-1][0], max(inc[-1][1], v))
            else:
                inc.append((t, v))
        stalls[h] = inc
    peer = {"pp-a": "pp-b", "pp-b": "pp-a"}
    link_gaps, episode_gaps, explained = [], [], 0
    for h, rows in events.items():
        stall_t = np.array([t for t, _ in stalls[peer[h]]], dtype=float)
        for e in rows:
            if e["stream"] != "tcp_in_gap" or e["gap_ns"] < GAP_MIN_NS:
                continue
            t, g = e["wall_ns"], e["gap_ns"]
            if lo <= t <= hi:
                episode_gaps.append(g / 1e9)
            elif stall_t.size and np.min(np.abs(stall_t - t)) <= g + STALL_CLUSTER_NS:
                explained += 1          # the sending host stalled: counted as a leader-host stall instead
            else:
                link_gaps.append(g / 1e9)
    stall_d = sorted(v / 1e9 for h in stalls for _, v in stalls[h])
    host_days, link_days = len(HOSTS) * days, 2 * days                # two hosts; two directed links
    n_disruptions = 1 if episode_gaps else 0
    return {
        "run": run.name, "days": days, "event_files_sha256": hashes,
        "leader_stalls": {"durations_s": stall_d, "per_host": {h: len(v) for h, v in stalls.items()},
                          "rate_per_host_day": len(stall_d) / host_days,
                          "rate_ci95_per_host_day": _poisson_ci(len(stall_d), host_days)},
        "link_silences": {"outages_s": sorted(max(0.0, g - SEND_INTERVAL_S) for g in link_gaps),
                          "rate_per_link_day": len(link_gaps) / link_days,
                          "rate_ci95_per_link_day": _poisson_ci(len(link_gaps), link_days),
                          "excluded_as_sender_stall": explained},
        "disruptions": {"count": n_disruptions, "silences_s": sorted(episode_gaps),
                        "rate_per_region_pair_day": n_disruptions / link_days,
                        "rate_ci95_per_region_pair_day": _poisson_ci(n_disruptions, link_days),
                        "window_utc": list(DISRUPTION_WINDOW_UTC)},
    }


def _stall_terms(durations, rate_per_day, detection, weights, vote_s):
    """Blocked seconds per second and elections per second for correlated stalls (stall-scenario formula)."""
    if not durations or rate_per_day <= 0:
        return 0.0, 0.0
    d = np.asarray(durations)[:, None]
    u, w = np.asarray(detection)[None, :], np.asarray(weights)[None, :]
    exceed = (w * (d > u)).sum(axis=1)                                  # P(D > U) per event
    blocked = (w * np.minimum(d, u)).sum(axis=1) + vote_s * exceed
    rate_s = rate_per_day / 86400
    return rate_s * float(blocked.mean()), rate_s * float(exceed.mean())


def _link_terms(outages, rate_per_day, T, h):
    """Per-link candidate-crossing rate (per s, averaged over U ~ Uniform(T, 2T)) and fraction of time silent >= T."""
    if not outages or rate_per_day <= 0:
        return 0.0, 0.0
    d = np.asarray(outages)[:, None]
    phi = np.linspace(0, h, 65)[None, :]                                 # last heartbeat before the outage
    silence = d + phi                                                    # (events, phase)
    u = np.linspace(T, 2 * T, 129)
    cross = np.mean([(silence >= x).mean() for x in u])                  # P(silence >= U) per event
    frac = np.clip(silence - T, 0, None).mean()                          # seconds silent >= T per event
    rate_s = rate_per_day / 86400
    return rate_s * cross, rate_s * float(frac)


def overlay(T: float, regions: list[str], model: dict, detection, weights, vote_s: float) -> dict:
    """Measured-event downtime and elections for one RSM whose members sit in ``regions`` (one entry per voter)."""
    n = len(regions)
    if n < 3:
        raise ValueError("require at least 3 voters")
    q, h = n // 2 + 1, T / 5
    per_region = Counter(regions)
    st = model["leader_stalls"]
    stall_load, stall_elections = _stall_terms(st["durations_s"], st["rate_per_host_day"], detection, weights, vote_s)
    ls = model["link_silences"]
    cross_s, frac = _link_terms(ls["outages_s"], ls["rate_per_link_day"], T, h)
    link_elections = 0.0
    for leader_region in regions:                                       # each member equally likely to lead
        wan = n - per_region[leader_region]                              # followers in other Regions
        if wan >= 1 and q - 1 <= wan - 1:
            link_elections += wan * cross_s * float(binom.sf(q - 2, wan - 1, min(1.0, frac))) / n
    ds = model["disruptions"]
    exposed = sum(1 for leader_region in regions for r, k in per_region.items()
                  if r != leader_region and k >= q) / n                # ordered pairs that can silence a quorum
    dis_load, dis_elections = _stall_terms(ds["silences_s"], ds["rate_per_region_pair_day"] * exposed,
                                           detection, weights, vote_s)
    load = stall_load + dis_load + link_elections * vote_s
    return {"measured_stall_elections_per_day": stall_elections * 86400,
            "measured_link_elections_per_day": link_elections * 86400,
            "measured_disruption_elections_per_day": dis_elections * 86400,
            "measured_disruption_exposed_pairs": exposed,
            "measured_unavailability": -math.expm1(-load), "measured_load": load}


def overlay_no_prevote(T: float, regions: list[str], model: dict, detection, weights, vote_s: float, *,
                       interruption: dict | None = None, accounting: str = "elections-only") -> dict:
    """Measured-event downtime and elections for one RSM when Raft runs WITHOUT pre-vote (v6).

    Without pre-vote any member whose randomized timeout expires campaigns at a higher term; once its link is
    back the leader steps down, so every silence outlasting some member's timeout costs one election (a draw of
    the measured-scaled law: detection U + vote_s), with no quorum condition.

    - Leader-host stalls (duration D) silence every follower: election iff D > U.
    - Per-link silences (outage + heartbeat phase): one election per WAN follower whose silence reaches its own U.
    - ``interruption`` = {"duration_s": D, "per_day": r}: the leader is cut off for D, r times per RSM-day; election
      iff U < D, plus a second one at reconnect when the cut-off old leader campaigned, i.e. D >= T (2 + V),
      V ~ U(0, 1) (check-quorum step-down, then its own timeout).

    ``accounting="elections-only"`` (the v6 rule, user decision 2026-12-04): stalls cost availability only through
    the elections they cause. ``"every-second"`` also counts a stall's frozen time (v5 rule: min(D, U) instead of
    U for the first election; D when no election follows).
    """
    if accounting not in ("elections-only", "every-second"):
        raise ValueError("accounting must be 'elections-only' or 'every-second'")
    n = len(regions)
    if n < 3:
        raise ValueError("require at least 3 voters")
    u, w = np.asarray(detection, dtype=float), np.asarray(weights, dtype=float)
    election_s = float(np.sum(w * u)) + vote_s                          # mean cost of one election
    per_region = Counter(regions)

    def stall_terms(durations, rate_per_day):
        if len(durations) == 0 or rate_per_day <= 0:
            return 0.0, 0.0
        d = np.asarray(durations, dtype=float)[:, None]
        hit = d > u[None, :]
        p = (w * hit).sum(axis=1)
        if accounting == "elections-only":
            cost = (w * hit * (u + vote_s)[None, :]).sum(axis=1)
        else:
            cost = (w * np.minimum(d, u[None, :])).sum(axis=1) + vote_s * p
        return rate_per_day / 86400 * float(cost.mean()), rate_per_day / 86400 * float(p.mean())

    st = model["leader_stalls"]
    stall_load, stall_el = stall_terms(st["durations_s"], st["rate_per_host_day"])

    ls = model["link_silences"]
    link_el = 0.0
    if ls["outages_s"] and ls["rate_per_link_day"] > 0:
        silence = np.asarray(ls["outages_s"], dtype=float)[:, None] + np.linspace(0, T / 5, 65)[None, :]
        cross = float(sum(wj * (silence >= uj).mean() for uj, wj in zip(u, w)))   # P(silence >= own U)
        wan = sum(n - per_region[r] for r in regions) / n                         # WAN followers, mean over leaders
        link_el = ls["rate_per_link_day"] / 86400 * cross * wan
    link_load = link_el * election_s

    int_load = int_el = 0.0
    if interruption:
        D, r = float(interruption["duration_s"]), float(interruption["per_day"]) / 86400
        first = u < D
        p1 = float(np.sum(w * first))
        p2 = float(np.clip(D / T - 2, 0.0, 1.0))                        # old leader campaigned before reconnect
        if accounting == "elections-only":
            c1 = float(np.sum(w * first * (u + vote_s)))
        else:
            c1 = float(np.sum(w * np.where(first, u + vote_s, D)))
        int_el, int_load = r * (p1 + p2), r * (c1 + p2 * election_s)

    load = stall_load + link_load + int_load
    return {"measured_stall_elections_per_day": stall_el * 86400,
            "measured_link_elections_per_day": link_el * 86400,
            "measured_disruption_elections_per_day": 0.0,
            "measured_interruption_elections_per_day": int_el * 86400,
            "measured_unavailability": -math.expm1(-load), "measured_load": load}
