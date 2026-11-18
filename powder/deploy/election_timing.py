"""Parse capture-at-source election records; never use async log-print time."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass

HEADER = ["peer_id", "term", "wall_ns", "mono_before_ns", "mono_after_ns"]


@dataclass(frozen=True)
class LeaderCapture:
    peer_id: int
    term: int
    wall_ns: int
    mono_before_ns: int
    mono_after_ns: int

    @property
    def capture_span_s(self):
        return (self.mono_after_ns - self.mono_before_ns) / 1e9

    def as_dict(self):
        return {key: getattr(self, key) for key in HEADER}


def parse_captures(text: str) -> list[LeaderCapture]:
    """Accept complete CSV chunks, optionally including the exact header."""
    if text and not text.endswith("\n"):
        raise ValueError("partial capture record")
    out = []
    for row in csv.reader(io.StringIO(text)):
        if row == HEADER:
            continue
        if len(row) != len(HEADER) or any(not value.isascii() or not value.isdecimal() for value in row):
            raise ValueError("invalid capture record")
        values = [int(value) for value in row]
        if any(value <= 0 or value >= 2**64 for value in values):
            raise ValueError("capture fields must be positive u64 values")
        event = LeaderCapture(*values)
        if event.mono_after_ns < event.mono_before_ns:
            raise ValueError("backwards monotonic capture bracket")
        out.append(event)
    return out


def election_duration(event: LeaderCapture, fault: dict, *, old_clock_error_s: float,
                      winner_clock_error_s: float, max_uncertainty_s: float = 0.005) -> dict:
    """Midpoint estimate + explicit error interval; full failure-to-Leader time.

    Cross-host subtraction uses synchronized REALTIME. The monotonic bracket
    bounds local capture sequencing, not synchronization between machines.
    """
    import math
    errors = (old_clock_error_s, winner_clock_error_s, max_uncertainty_s)
    if any(not math.isfinite(x) or x < 0 for x in errors) or max_uncertainty_s == 0:
        raise ValueError("invalid clock/uncertainty bounds")
    if fault.get("dry_run") or fault.get("event") != "isolated":
        raise ValueError("not a confirmed live isolation")
    a, b = int(fault["wall_before_ns"]), int(fault["wall_after_ns"])
    ml, mh = int(fault["mono_before_ns"]), int(fault["mono_after_ns"])
    if min(a, ml) <= 0 or b < a or mh < ml:
        raise ValueError("invalid fault timestamp bracket")
    if abs((b - a) - (mh - ml)) / 1e9 > max_uncertainty_s:
        raise ValueError("wall clock changed during fault application")
    midpoint = a + (b - a) // 2
    estimate = (event.wall_ns - midpoint) / 1e9
    uncertainty = (b - a) / 2e9 + old_clock_error_s + winner_clock_error_s + event.capture_span_s
    if uncertainty > max_uncertainty_s:
        raise ValueError(f"timing uncertainty {uncertainty:.6g}s exceeds {max_uncertainty_s:g}s")
    if estimate - uncertainty <= 0:
        raise ValueError("transition does not unambiguously follow the isolation")
    return {"election_s": estimate, "election_interval_s": [estimate - uncertainty, estimate + uncertainty],
            "clock_uncertainty_s": uncertainty}


def clock_step_error(event: LeaderCapture, before: dict) -> float:
    """Same-host REALTIME minus MONOTONIC drift since the pre-trial snapshot."""
    mono_delta = ((event.mono_before_ns + event.mono_after_ns)
                  - (before["mono_before_ns"] + before["mono_after_ns"])) / 2
    return abs((event.wall_ns - before["wall_ns"]) - mono_delta) / 1e9
