"""Spurious Raft elections caused by lognormal heartbeat-delivery jitter.

Model (docs/plans/figs-02-raft-election-spurious.md, v4):
- The leader sends a heartbeat to each follower every h = T/5. Each message's one-way delay is a
  fixed propagation term plus jitter J ~ lognormal(median, sigma), independent per message and per
  link. Messages on a link are delivered in order (TCP): A_k = max(A_{k-1}, k*h + J_k). The fixed
  propagation shifts every arrival equally, so it does not change gaps and is not needed here.
- A follower campaigns when its silence (time since the last heartbeat arrived) exceeds its
  randomized threshold U ~ Uniform(T, 2T) (TiKV's 10-19 election ticks; tick quantization ignored).
- With pre-vote and leader leases, another follower grants a vote only once its own silence is at
  least T, and the healthy leader never grants. The election therefore succeeds only if, when the
  candidate's silence crosses U, at least q-1 of the other m-1 followers (m = n-1, q = n//2+1) are
  also silent for at least T. Links are independent, so those events are independent.

Exact stationary single-link results (no simulation needed):
  lateness W_k = A_k - k*h satisfies W_k = max(W_{k-1} - h, J_k), so F_W(w) = prod_i F_J(w + i*h);
  a gap exceeds u iff J_k > W_{k-1} + u - h, so P(G > u) = E_W[P(J > W + u - h)];
  fraction of time silent >= T: S(T) = (1/h) * integral_T^inf P(G > x) dx   (renewal reward).
Rate of jitter-caused elections per RSM:
  m * E_U[P(G > U)] / h * P(Binomial(m-1, S(T)) >= q-1).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom, norm

# Pingmesh (Guo et al., SIGCOMM 2015), DC1 inter-pod TCP SYN/SYN-ACK RTT on a normal working day.
PINGMESH_RTT_S = {"p50": 268e-6, "p99": 1.34e-3, "p999": 23.35e-3, "p9999": 1397.63e-3}
JITTER_MEDIAN_S = PINGMESH_RTT_S["p50"]
# Lognormal sigma fitted through P50-P99 (the body) and through P50-P99.9 (the tail).
JITTER_SIGMAS = {
    "body": math.log(PINGMESH_RTT_S["p99"] / PINGMESH_RTT_S["p50"]) / norm.ppf(0.99),
    "tail": math.log(PINGMESH_RTT_S["p999"] / PINGMESH_RTT_S["p50"]) / norm.ppf(0.999),
}


def jitter_sf(x, median: float, sigma: float):
    """P(J > x) for J ~ lognormal(median, sigma); 1 for x <= 0."""
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    pos = x > 0
    out[pos] = ndtr(-(np.log(x[pos] / median)) / sigma)
    return out


def _lateness_grid(h: float, median: float, sigma: float, points: int = 4000):
    """Geometric w grid and the stationary lateness CDF F_W on it (log-sum for accuracy)."""
    hi = median * math.exp(sigma * 9.0) + 10 * h          # P(J > hi) ~ 1e-19
    w = np.geomspace(median * math.exp(-sigma * 9.0), hi, points)
    log_f = np.zeros_like(w)
    i = 0
    while True:
        sf = jitter_sf(w + i * h, median, sigma)
        if sf[0] < 1e-18:                                 # remaining factors are ~1 everywhere
            break
        log_f += np.log1p(-np.minimum(sf, 1 - 1e-16))  # sf == 1 only where F_W is ~0 anyway
        i += 1
    return w, np.exp(log_f)


@lru_cache(maxsize=None)
def link_tail(T: float, median: float, sigma: float, u_points: int = 201) -> dict:
    """Per-link gap tail over the candidate threshold range and the silence fraction S(T)."""
    if not all(math.isfinite(v) and v > 0 for v in (T, median, sigma)):
        raise ValueError("require positive finite T, jitter median and sigma")
    h = T / 5
    w, F = _lateness_grid(h, median, sigma)
    mass = np.diff(F, prepend=0.0)                        # P(W in each cell); mass below w[0] ~ 0
    mid = np.concatenate(([w[0]], np.sqrt(w[1:] * w[:-1])))

    def gap_sf(u):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        return np.array([float(np.sum(mass * jitter_sf(mid + x - h, median, sigma))) for x in u])

    u = np.linspace(T, 2 * T, u_points)
    p_cross = float(np.mean((gap_sf(u)[:-1] + gap_sf(u)[1:]) * 0.5))      # E_U[P(G > U)]
    x = np.concatenate((np.linspace(T, 2 * T, 64), np.geomspace(2 * T, 2 * T + median * math.exp(sigma * 9.0)
                                                                 + 10 * h, 400)[1:]))
    tail = gap_sf(x)
    silence = float(np.trapezoid(tail, x)) / h                              # S(T)
    return {"h_s": h, "p_gap_exceeds_threshold": p_cross, "silence_ge_T": min(1.0, silence),
            "gap_sf_at_T": float(gap_sf([T])[0])}


def jitter_elections_per_s(T: float, n: int, median: float, sigma: float) -> float:
    """Rate of jitter-caused (spurious) elections for one RSM of n voters with a healthy leader."""
    if n < 3:
        raise ValueError("require at least 3 voters")
    link = link_tail(float(T), float(median), float(sigma))
    m, q = n - 1, n // 2 + 1
    others = float(binom.sf(q - 2, m - 1, link["silence_ge_T"]))           # P(at least q-1 of m-1)
    return m * link["p_gap_exceeds_threshold"] / link["h_s"] * others
