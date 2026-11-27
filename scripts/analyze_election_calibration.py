#!/usr/bin/env python3
"""Audit completed source-timed cohorts and export exact empirical profiles.

No cloud calls and no fabricated measurements. Refuses partial/censored runs.
Does not promote new simulator defaults unless a separate reviewed registry update
is made; profiles initially stay next to their retained measurement evidence.
"""
from __future__ import annotations
import argparse
from bisect import bisect_left
from collections import Counter
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powder.deploy.election_timing import LeaderCapture, election_duration, parse_captures
from powder.faults.election_profiles import create_election_profile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    text = path.read_text()
    if text and not text.endswith("\n"):
        raise ValueError(f"truncated observation file: {path}")
    return [json.loads(s) for s in text.splitlines()]


def quantile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(p * len(values)) - 1)]


def statistics_for(values):
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("durations must be positive finite measurements")
    return {"n": len(values), "mean_s": statistics.fmean(values), "std_s": statistics.stdev(values),
            "min_s": min(values), "p50_s": quantile(values, .5), "p90_s": quantile(values, .9),
            "p95_s": quantile(values, .95), "p99_s": quantile(values, .99), "max_s": max(values)}


def first_source_replacement(events, times, *, after_term, exclude_peer_id, not_before_ns):
    index = bisect_left(times, not_before_ns)
    while index < len(events):
        event = events[index]
        if event.term > after_term and event.peer_id != exclude_peer_id:
            return event
        index += 1
    return None


def audit_cohort(run, rf, meta, cohort):
    directory = run / "cohorts" / f"rf{rf}"
    result = directory / "results"
    path = result / "trials.jsonl"
    rows = read_lines(path)
    attempts = read_lines(result / "attempts.jsonl")
    cycles = read_lines(result / "cycle-times.jsonl")
    if len(rows) != 3000 or len(attempts) != 3000 or len(cycles) != 3000:
        raise ValueError(f"RF{rf}: require exactly 3000 complete physical trials and reset cycles")
    if (meta["plan"]["hibernate_regions"] is not False
            or meta["plan"]["grpc_keepalive_timeout_s"] != 3):
        raise ValueError("this profile requires explicit hibernation-off/3s transport mode")
    if len({r["trial_id"] for r in rows}) != 3000:
        raise ValueError("duplicate physical trial")
    if {r["trial_id"] for r in rows} != {r["trial_id"] for r in attempts} or {
        r["trial_id"] for r in rows} != {r["trial_id"] for r in cycles}:
        raise ValueError("trial/attempt/reset accounting mismatch")
    target = json.loads((result / "target-region.json").read_text())
    region = target["region"]
    peer_by_store = {p["store_id"]: p["id"] for p in region["peers"]}
    topology = {"voters": [], "routing": "private inter-Region VPC peering", "management": "one healthy PD/controller, never faulted"}
    events, audits, hashes = {}, {}, {"raw_trials": digest(path), "attempts": digest(result / "attempts.jsonl"),
                                     "reset_cycles": digest(result / "cycle-times.jsonl"),
                                     "measurement_manifest": digest(run / "manifest.json"),
                                     "target_region": digest(result / "target-region.json")}
    for node in cohort["nodes"]:
        store = target["stores"][node["addr"]]["id"]
        topology["voters"].append({"store_id": store, "region": node["region"], "az": node["az"],
                                    "az_id": node["az_id"], "peer_id": peer_by_store[store]})
        traces = sorted((directory / node["name"] / "powder-election").glob("leader-*.csv"))
        if len(traces) != 1 or traces[0].name != f"leader-{node['pid']}.csv":
            raise ValueError("missing trace or process restart in measurement")
        captured = parse_captures(traces[0].read_text())
        events[store] = {(e.peer_id, e.term, e.wall_ns): e for e in captured}
        audit_path = directory / node["name"] / "fault-audit.jsonl"
        audits[store] = read_lines(audit_path)
        hashes[node["name"] + "_trace"] = digest(traces[0])
        hashes[node["name"] + "_fault_audit"] = digest(audit_path)
    target_peers = set(peer_by_store.values())
    ordered_events = sorted((event for group in events.values() for event in group.values()
                             if event.peer_id in target_peers), key=lambda event: event.wall_ns)
    if any(count > 1 for count in Counter(event.term for event in ordered_events).values()):
        raise ValueError("multiple target leaders in the same term")
    event_times = [event.wall_ns for event in ordered_events]
    values = []
    for index, r in enumerate(rows):
        if r.get("status") != "ok" or r.get("censored") or r["rf"] != rf or r["index"] != index:
            raise ValueError("partial, censored or reordered measurement cohort")
        old, new = r["old_leader"], r["new_leader"]
        if old["peer_id"] == new["peer_id"] or r["source_event"]["term"] <= r["old_source_event"]["term"]:
            raise ValueError("not a higher-term replacement leader")
        e = LeaderCapture(**r["source_event"])
        if (e.peer_id, e.term, e.wall_ns) not in events[new["store_id"]]:
            raise ValueError("trial result not supported by retained source capture")
        if e != events[new["store_id"]][(e.peer_id, e.term, e.wall_ns)]:
            raise ValueError("source record mismatch")
        fault = r["fault"]
        if (old["peer_id"] != peer_by_store[old["store_id"]]
                or new["peer_id"] != peer_by_store[new["store_id"]]
                or e.peer_id != new["peer_id"] or r["region_id"] != region["id"]):
            raise ValueError("target Region/peer identity mismatch")
        first = first_source_replacement(ordered_events, event_times, after_term=r["old_source_event"]["term"],
                                         exclude_peer_id=old["peer_id"], not_before_ns=fault["wall_before_ns"])
        if e != first:
            raise ValueError("selected result is not the first retained post-fault target Leader")
        evidence = [a for a in audits[old["store_id"]] if a.get("trial_id") == r["trial_id"]]
        if not any(a == fault for a in evidence) or not any(a.get("event") == "healed" for a in evidence):
            raise ValueError("physical isolation/restore audit missing")
        errors = {node["name"]: max(r["clocks"][when][node["name"]]["chrony_error_s"]
                                   for when in ("pre", "post")) for node in (old, new)}
        checked = election_duration(e, fault, old_clock_error_s=errors[old["name"]],
                                    winner_clock_error_s=errors[new["name"]])
        if abs(checked["election_s"] - r["election_s"]) > 1e-12 or abs(
                checked["clock_uncertainty_s"] - r["clock_uncertainty_s"]) > 1e-12:
            raise ValueError("recorded estimate/uncertainty does not match raw clocks")
        if r["clock_step_error_s"] > .0015 or r["diagnostics"]["rawput"].get("ok") is not True:
            raise ValueError("clock step or unconfirmed replacement write")
        values.append(r["election_s"])
    leader_counts = Counter(row["old_leader"]["store_id"] for row in rows)
    if len(leader_counts) != rf or max(leader_counts.values()) - min(leader_counts.values()) > 1:
        raise ValueError("pre-fault leader schedule is not balanced across all voters")
    stats = statistics_for(values)
    stats["max_clock_uncertainty_s"] = max(r["clock_uncertainty_s"] for r in rows)
    stats["mean_reset_cycle_s"] = statistics.fmean(r["cycle_s"] for r in cycles)
    # Descriptive held-out chronology check, not a claim of universal IID tails.
    stats["first_2400"] = statistics_for(values[:2400])
    stats["last_600"] = statistics_for(values[2400:])
    profile = create_election_profile(values, profile_id=f"election/tikv8.5.8-hibernate-off-grpc3s-rf{rf}-t1-va-oh-or@v1",
        rf=rf, timeout_s=1.0, regions=["us-east-1", "us-east-2", "us-west-2"], topology=topology,
        configuration={"tikv_version": "8.5.8", "binary_sha256": meta["artifact"]["binary_sha256"],
                       "measurement_source_commit": meta["source_commit"], "base_tick_s": .1,
                       "heartbeat_ticks": 2, "election_ticks": 10, "max_leader_lease_s": .9, "pre_vote": True,
                       "hibernate_regions": meta["plan"]["hibernate_regions"],
                       "grpc_keepalive_time_s": meta["plan"]["grpc_keepalive_time_s"],
                       "grpc_keepalive_timeout_s": meta["plan"]["grpc_keepalive_timeout_s"],
                       "observer_mode": meta["plan"].get("observer_mode", "legacy"),
                       "endpoint": "file capture immediately after Leader assignment",
                       "instrumentation_patch_sha256": meta["artifact"]["patch_sha256"]},
        workload={"mode": "active low load", "target_writes_per_s": 10, "client": "direct nonretrying RawPut",
                  "bootstrap_regions": target["bootstrap_regions"], "quiet_heartbeat_periods": 5},
        failure={"kind": "bidirectional leader-peer network isolation", "surviving_quorum": True,
                 "max_lease_s": 15, "old_leader_selection": "seeded balanced per store"},
        source_hashes=hashes, observation_counts={"attempted": 3000, "successful": 3000, "censored": 0, "invalid": 0},
        validated=True, conditional_on_success=False, clock_uncertainty_s=stats["max_clock_uncertainty_s"])
    return rows, stats, profile


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    a = ap.parse_args(argv)
    run = a.run.resolve()
    meta = json.loads((run / "manifest.json").read_text())
    cleanup = json.loads((run / "cleanup.json").read_text())
    if meta.get("status") != "measurement_completed" or cleanup.get("verified") is not True:
        ap.error("require completed measurements and independently verified teardown; no partial-law promotion")
    cohorts = {x["rf"]: x for x in json.loads((run / "cohorts.json").read_text())}
    out = run / "analysis"
    out.mkdir(exist_ok=True)
    summary = {"run": run.name, "status": "audited", "endpoint": "disconnect_to_leader", "profiles": {},
               "note": "Conditional active low-load T=1s deployment profiles; not a universal AWS tail law."}
    # Audit every cohort before writing any profile; one failed RF must not
    # leave apparently complete exports from an otherwise unaudited study.
    audited = {rf: audit_cohort(run, rf, meta, cohorts[rf]) for rf in (3, 5, 7)}
    all_rows = []
    for rf in (3, 5, 7):
        rows, stats, profile = audited[rf]
        path = out / f"election-rf{rf}@v1.json"
        if path.exists() and json.loads(path.read_text()) != profile:
            raise ValueError("immutable profile already exists with different content; use a new version")
        path.write_text(json.dumps(profile, indent=2, allow_nan=False) + "\n")
        summary["profiles"][str(rf)] = {"path": path.name, "profile_sha256": profile["profile_sha256"], **stats}
        all_rows.extend({"rf": rf, "index": r["index"], "trial_id": r["trial_id"], "election_s": r["election_s"],
                         "uncertainty_s": r["clock_uncertainty_s"], "old_region": r["old_leader"]["region"],
                         "new_region": r["new_leader"]["region"]} for r in rows)
    with (out / "elections.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(all_rows)
    with (out / "quantiles.csv").open("w", newline="") as f:
        fields = ["rf", "n", "mean_s", "std_s", "min_s", "p50_s", "p90_s", "p95_s", "p99_s", "max_s", "max_clock_uncertainty_s"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for rf, stats in summary["profiles"].items():
            writer.writerow({"rf": rf, **{k: stats[k] for k in fields if k != "rf"}})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
