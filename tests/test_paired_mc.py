"""Bounded, paired candidate comparisons and conditional menu expansion."""

import numpy as np
import pytest

from powder.faults.paired_mc import PairedRace, RaceConfig
from scripts.bench_reactive_four_stores import race_stores


def test_four_way_clear_winner_and_zero_variance_tie():
    config = RaceConfig(min_runs=1000, batch_runs=1000, max_runs=2000)
    race = PairedRace(config)
    for name, availability in [("a", 0.9), ("b", 0.8), ("c", 0.7), ("d", 0.6)]:
        race.add(name, np.full(1000, availability))
    assert race.winner() == "a"
    assert race.interval("a", "b").low > 0
    tied = PairedRace(config)
    for name in "abcd":
        tied.add(name, np.ones(1000))
    assert tied.winner() is None
    assert tied.interval("a", "b").low < 0 < tied.interval("a", "b").high


def test_rare_event_gap_is_not_certified_at_100k_runs():
    race = PairedRace(RaceConfig())
    for name in "abcd":
        samples = np.ones(100_000)
        if name != "a":
            samples[:10] = 0.0
        race.add(name, samples)
    assert race.winner() is None
    assert race.interval("a", "b").low < 0
    assert race.interval("a", "b").runs == 100_000


def test_pair_uses_matching_seed_prefix_on_expansion():
    race = PairedRace(RaceConfig(min_runs=1000, batch_runs=1000, max_runs=3000))
    race.add("a", np.full(2000, 0.9))
    race.add("b", np.full(1000, 0.6))
    assert race.interval("a", "b").runs == 1000
    race.add("b", np.full(1000, 0.6))
    assert race.interval("a", "b").runs == 2000
    with pytest.raises(ValueError, match="max_runs"):
        race.add("a", np.ones(2000))


def test_invalid_sampling_limits_are_rejected():
    with pytest.raises(ValueError, match="run or candidate"):
        RaceConfig(min_runs=1001, batch_runs=1000)
    race = PairedRace(RaceConfig(min_runs=1000, batch_runs=1000, max_runs=2000))
    with pytest.raises(ValueError, match="max_runs"):
        race.add("a", np.ones(2001))
    with pytest.raises(ValueError, match="finite"):
        race.add("a", np.array([1.0, float("nan")]))
    with pytest.raises(ValueError, match="batch looks"):
        race.add("a", np.ones(999))


def test_expand_only_after_four_way_winner():
    config = RaceConfig(min_runs=1000, batch_runs=1000, max_runs=2000)
    scores = {name: 0.9 - i * 0.1 for i, name in enumerate("abcdefgh")}
    calls = []

    def sample(name, count, offset, seed):
        calls.append((name, count, offset, seed))
        return np.full(count, scores[name])

    result = race_stores(sample, list(scores), config, seed=42, budget_s=60)
    assert result["initial_winner"] == "a"
    assert result["winner"] == "a"
    assert result["stop"] == "confident_winner"
    assert result["active"] == list(scores)
    assert all((n, count, offset, seed) == (n, 1000, 0, 42) for n, count, offset, seed in calls)


def test_undecided_four_way_does_not_expand():
    config = RaceConfig(min_runs=1000, batch_runs=1000, max_runs=2000)
    result = race_stores(lambda name, count, offset, seed: np.ones(count), list("abcdefgh"),
                         config, seed=42, budget_s=60)
    assert result["stop"] == "max_runs_undecided"
    assert result["active"] == list("abcd")
    assert result["winner"] is None
    assert result["race"]["runs"] == {c: 2000 for c in "abcd"}
