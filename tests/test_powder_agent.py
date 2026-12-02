"""The Powder agent loop and its inputs (live plan §4-§5)."""

from __future__ import annotations

import json

import pytest

from powder.deploy.powder_agent import load_targets, run_agent


def test_agent_polls_both_and_survives_errors():
    calls, logs = [], []

    class Updater:
        def poll_once(self):
            calls.append("u")
            if calls.count("u") == 1:
                raise RuntimeError("pd unreachable")

    class Worker:
        def start(self):
            calls.append("start")

        def poll(self):
            calls.append("w")

    rounds = iter([False, False, True])
    run_agent(Updater(), Worker(), stop=lambda: next(rounds), sleep=lambda s: None, log=logs.append)
    assert calls == ["start", "u", "w", "u", "w"]
    assert "pd unreachable" in logs[0]


def test_targets_file(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"capacity": 4, "budget": 2.5, "max_unavailability_ppm": 60}))
    t = load_targets(path)
    assert t.capacity == 4 and t.max_unavailability_ppm == 60
    path.write_text(json.dumps({"capacity": 4, "budget": None, "nines": 5}))
    with pytest.raises(ValueError, match="unknown"):
        load_targets(path)
