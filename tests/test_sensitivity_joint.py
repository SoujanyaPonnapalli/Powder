"""Selection loop of scripts/figs/sensitivity_joint.py with a stub joint estimator (no engine)."""

import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "scripts/figs/sensitivity_joint.py"
_spec = importlib.util.spec_from_file_location("sensitivity_joint", _path)
SJ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SJ)


def dep(cost, validated, believed=None, joint=None):
    return {"feasible": True, "placements": [["m1", "m2", "m3"]], "cost_per_hour": cost,
            "nines": believed if believed is not None else validated, "validated": {"nines": validated},
            "_joint": joint}


def row(**deps):
    return {"rate_scale": 1.0, "new_ilp": deps}


def stub(r):
    return {"nines": r["_joint"], "nines_ci95": [r["_joint"] - 0.1, r["_joint"] + 0.1]}


def test_cheapest_passing_candidate_accepted():
    sel = SJ.select(row(a=dep(3.0, 5.2, joint=5.1), b=dep(2.0, 5.1, joint=5.05), c=dep(1.0, 4.8, joint=6)), 5.0, stub)
    assert sel["accepted"][0] == "b" and sel["rejected"] == []


def test_violation_then_next_cheapest():
    sel = SJ.select(row(a=dep(2.0, 5.1, joint=4.9), b=dep(3.0, 5.3, joint=5.2)), 5.0, stub)
    assert sel["accepted"][0] == "b"
    assert [x["budget"] for x in sel["rejected"]] == ["a"] and sel["rejected"][0]["joint_nines"] == 4.9


def test_none_pass_requests_rerun():
    sel = SJ.select(row(a=dep(2.0, 5.1, joint=4.9), b=dep(3.0, 5.3, joint=4.95)), 5.0, stub)
    assert sel["accepted"] is None and len(sel["rejected"]) == 2


def test_validated_below_sla_is_never_scored():
    calls = []
    SJ.select(row(a=dep(1.0, 4.99, believed=5.5, joint=9), b=dep(2.0, 5.0, joint=5.0)), 5.0,
              lambda r: calls.append(r["cost_per_hour"]) or stub(r))
    assert calls == [2.0]


def test_rows_without_validation_rejected():
    r = row(a=dep(1.0, 5.1))
    del r["new_ilp"]["a"]["validated"]
    with pytest.raises(ValueError):
        SJ.candidates(r, 5.0)


def test_seeds_disjoint():
    # optimizer batches start at the placement hash (< 2^48 ~ 2.8e14) + b x runs; offsets must differ pairwise
    offsets = {10**9, 2 * 10**9, SJ.JOINT_SEED_M, SJ.JOINT_SEED_TRUTH, SJ.TRUTH_SEED_OFFSET}
    assert len(offsets) == 5
