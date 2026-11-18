"""Synthetic clock/capture records only; no measured elections."""
import pytest

from powder.deploy.election_timing import LeaderCapture, clock_step_error, election_duration, parse_captures


WALL = 1_800_000_000_000_000_000


def fault(**extra):
    return {"event": "isolated", "dry_run": False, "wall_before_ns": WALL,
            "wall_after_ns": WALL + 2_000_000, "mono_before_ns": 5_000_000_000,
            "mono_after_ns": 5_002_000_000, **extra}


def capture():
    return LeaderCapture(7, 8, WALL + 1_201_000_000, 6_201_000_000, 6_201_000_100)


def test_exact_large_integer_timestamps_and_complete_chunk_parsing():
    row = f"7,8,{WALL + 1_201_000_000},6201000000,6201000100\n"
    assert parse_captures("peer_id,term,wall_ns,mono_before_ns,mono_after_ns\n" + row) == [capture()]
    assert parse_captures(row) == [capture()]
    assert parse_captures("") == []
    assert capture().as_dict()["wall_ns"] == WALL + 1_201_000_000


def test_duration_subtracts_fault_once_and_keeps_clock_uncertainty():
    result = election_duration(capture(), fault(), old_clock_error_s=.0001, winner_clock_error_s=.0002)
    assert result["election_s"] == pytest.approx(1.2)
    assert result["clock_uncertainty_s"] == pytest.approx(.0013001)
    assert result["election_interval_s"] == pytest.approx([1.1986999, 1.2013001])


@pytest.mark.parametrize("row", ["1,2,3,4,5", "1,2,3,4\n", "1,2,3,5,4\n", "0,2,3,4,5\n",
                                 "1,2,nan,4,5\n", "1,2,1e9,4,5\n", "1,2,-3,4,5\n",
                                 f"1,2,{2**64},4,5\n"])
def test_refuses_partial_or_malformed_events(row):
    with pytest.raises(ValueError):
        parse_captures(row)


def test_rejects_dry_fault_clock_steps_and_bad_precision():
    for bad in (fault(dry_run=True), fault(event="applying"),
                fault(wall_after_ns=WALL + 100_000_000), fault(wall_after_ns=WALL - 1)):
        with pytest.raises(ValueError):
            election_duration(capture(), bad, old_clock_error_s=.0001, winner_clock_error_s=.0001)
    with pytest.raises(ValueError, match="uncertainty"):
        election_duration(capture(), fault(), old_clock_error_s=.01, winner_clock_error_s=.01)
    with pytest.raises(ValueError):
        election_duration(capture(), fault(), old_clock_error_s=float('nan'), winner_clock_error_s=.001)


def test_monotonic_comparison_detects_a_same_host_clock_step():
    before = {"wall_ns": WALL, "mono_before_ns": 5_000_000_000, "mono_after_ns": 5_000_000_100}
    assert clock_step_error(capture(), before) == 0
    shifted = LeaderCapture(7, 8, capture().wall_ns + 100_000_000,
                            capture().mono_before_ns, capture().mono_after_ns)
    assert clock_step_error(shifted, before) == pytest.approx(.1)
