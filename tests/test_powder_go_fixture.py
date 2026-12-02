"""The gradient-table fixture shared with PD's Go scorer still matches the Python ranking (cross-language check)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from powder.deploy.pd_gradients import GradientTable

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "powder"


def test_python_ranking_matches_the_shared_fixture():
    table = GradientTable.from_dict(json.loads((FIXTURE / "gradient_table.json").read_text()))
    for case in json.loads((FIXTURE / "expected_rankings.json").read_text())["cases"]:
        scores = {int(k): v for k, v in case["region_scores"].items()}
        ranked, _, reason = table.rank(case["survivors"], case["old"] or None, scores)
        assert reason == case["reason"]
        assert [s for s, _, _ in ranked] == [e["store_id"] for e in case["expected"]]
        for (_, score, tie), e in zip(ranked, case["expected"]):
            assert score == pytest.approx(e["score"], rel=1e-12) and tie == e["tie"]
