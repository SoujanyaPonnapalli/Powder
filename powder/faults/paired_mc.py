"""Conservative paired Monte Carlo comparisons for a bounded replacement menu.

For each candidate, sample the same run seeds in the same order. Each paired
availability difference lies in [-1, 1]. An empirical-Bernstein interval with a
Bonferroni allowance for every pair and every possible batch inspection bounds
the chance of declaring an incorrect winner (under independent runs). A tie or
an under-sampled candidate remains undecided; no candidate is selected on a
zero-variance, all-healthy batch alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RaceConfig:
    confidence: float = 0.99
    min_runs: int = 100_000
    batch_runs: int = 100_000
    max_runs: int = 2_000_000
    max_candidates: int = 8
    min_gain: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.confidence < 1 or not 0 <= self.min_gain < 1:
            raise ValueError("confidence and min_gain must be valid probabilities")
        if (self.min_runs < 2 or self.batch_runs < 2 or self.min_runs % self.batch_runs
                or self.max_runs < self.min_runs or self.max_candidates < 2):
            raise ValueError("invalid run or candidate limits")


@dataclass(frozen=True)
class PairInterval:
    first: str
    second: str
    runs: int
    mean_gain: float
    sample_std: float
    low: float
    high: float


class PairedRace:
    def __init__(self, config: RaceConfig):
        self.config = config
        self.samples: dict[str, np.ndarray] = {}

    def add(self, candidate: str, samples: np.ndarray) -> None:
        if not candidate or (candidate not in self.samples and len(self.samples) == self.config.max_candidates):
            raise ValueError("invalid or excess candidate")
        batch = np.asarray(samples, dtype=float)
        if (batch.ndim != 1 or len(batch) < 2 or not np.all(np.isfinite(batch))
                or np.any((batch < 0) | (batch > 1))):
            raise ValueError("batch must contain finite per-run availabilities in [0, 1]")
        old = self.samples.get(candidate)
        total = (0 if old is None else len(old)) + len(batch)
        if total > self.config.max_runs:
            raise ValueError("candidate exceeds max_runs")
        if len(batch) % self.config.batch_runs and total != self.config.max_runs:
            raise ValueError("only configured batch looks or a final capped batch are allowed")
        self.samples[candidate] = batch.copy() if old is None else np.concatenate((old, batch))

    def interval(self, first: str, second: str) -> PairInterval | None:
        if first not in self.samples or second not in self.samples or first == second:
            raise ValueError("two distinct sampled candidates are required")
        n = min(len(self.samples[first]), len(self.samples[second]))
        if n < self.config.min_runs:
            return None
        paired = self.samples[first][:n] - self.samples[second][:n]
        mean = float(np.mean(paired))
        variance = float(np.var(paired, ddof=1))
        pairs = self.config.max_candidates * (self.config.max_candidates - 1) // 2
        looks = math.ceil(self.config.max_runs / self.config.batch_runs)
        log_term = math.log(4 * pairs * looks / (1 - self.config.confidence))
        # Scale the [0, 1] empirical-Bernstein bound to differences in [-1, 1].
        half = math.sqrt(2 * variance * log_term / n) + 14 * log_term / (3 * (n - 1))
        return PairInterval(first, second, n, mean, math.sqrt(variance),
                            max(-1.0, mean - half), min(1.0, mean + half))

    def winner(self) -> str | None:
        if len(self.samples) < 2 or any(len(x) < self.config.min_runs for x in self.samples.values()):
            return None
        for candidate in sorted(self.samples, key=lambda c: (-float(np.mean(self.samples[c])), c)):
            if all(self.interval(candidate, rival).low > self.config.min_gain
                   for rival in self.samples if rival != candidate):
                return candidate
        return None

    def diagnostics(self) -> dict:
        pairs = [self.interval(a, b) for i, a in enumerate(self.samples)
                 for b in list(self.samples)[i + 1:]]
        return {"winner": self.winner(), "runs": {c: len(s) for c, s in self.samples.items()},
                "availability": {c: float(np.mean(s)) for c, s in self.samples.items()},
                "pairs": [vars(p) for p in pairs if p is not None]}
