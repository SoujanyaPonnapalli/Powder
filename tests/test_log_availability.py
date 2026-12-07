"""RSM availability from TiKV logs + the fault log (docs/plans/log-availability.md), on synthetic logs."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from powder.deploy import log_availability as LA
from powder.deploy.regionmap import Region, RegionMap, RegionMapSeries, StoreInfo

T0 = 1_800_000_000.0
NODES = {"tikv-1": 1, "tikv-2": 2, "tikv-3": 3}
DESC = "id: 9 start_key: 7480 region_epoch {{ conf_ver: {cv} version: 5 }} {peers}"


def ts(t: float) -> str:
    d = datetime.fromtimestamp(T0 + t, timezone.utc)
    return d.strftime("%Y/%m/%d %H:%M:%S.") + f"{d.microsecond // 1000:03d} +00:00"


def line(t, msg, **f):
    return f'[{ts(t)}] [INFO] [x.rs:1] ["{msg}"] ' + " ".join(
        f'[{k}={v if isinstance(v, int) else chr(34) + v + chr(34)}]' for k, v in f.items())


def peers(*items):
    return " ".join(f"peers {{ id: {pid} store_id: {sid}" + (f" role: {role}" if role else "") + " }"
                    for pid, sid, role in items)


def base(node):
    sid = NODES[node]
    return [line(-100, "Welcome to TiKV"), line(-99, "start raft store thread", store_id=sid),
            line(-98, "TiKV is ready to serve")]


def series(voters=(1, 2, 3), leader=1, conf_ver=5):
    stores = {s: StoreInfo(s, host=n) for n, s in NODES.items()}
    r = Region(9, b"", b"", tuple(voters), leader=leader, conf_ver=conf_ver)
    return RegionMapSeries([RegionMap(T0 - 50, [r], stores)])


def run(logs, applied=(), window=(0, 100), **kw):
    parsed = {n: LA.parse_tikv_log(base(n) + extra) for n, extra in logs.items()}
    inp = LA.Inputs(parsed, [dict(a, t_applied=T0 + a["t_applied"]) for a in applied], kw.get("series", series()),
                    (T0 + window[0], T0 + window[1]))
    out = LA.compute(inp)
    return out["rsms"]["9"], out


def fault(t, node, action):
    return {"t_applied": t, "node": node, "label": f"emulator:{action}"}


def segs(r):
    return [(round(s - T0, 3), round(e - T0, 3), c) for s, e, c in r["intervals"]]


def leader_at(t, node, term):
    return line(t, f"became leader at term {term}", term=term, raft_id=100 + NODES[node], region_id=9)


def test_healthy_rsm_is_available():
    r, out = run({n: [] for n in NODES})
    assert r["unavailable_s"] == 0 and r["present_s"] == pytest.approx(100) and not out["warnings"]


def test_leader_crash_is_unavailable_until_a_new_leader_is_elected():
    logs = {"tikv-1": [line(50, "Welcome to TiKV"), line(51, "TiKV is ready to serve"),
                       line(52, "became follower at term 8", from_role="Follower", term=8, raft_id=101, region_id=9)],
            "tikv-2": [leader_at(20, "tikv-2", 8)], "tikv-3": []}
    r, _ = run(logs, [fault(10, "tikv-1", "stop"), fault(49, "tikv-1", "start")])
    assert segs(r) == [(10, 20, "no_leader")]                 # quorum (2 of 3) stays up: an election


def test_two_of_three_down_is_quorum_loss_then_an_election():
    logs = {"tikv-1": [], "tikv-2": [line(40, "Welcome to TiKV"), line(42, "TiKV is ready to serve")],
            "tikv-3": [leader_at(47, "tikv-3", 9)]}
    r, _ = run(logs, [fault(10, "tikv-1", "stop"), fault(10, "tikv-2", "stop"), fault(39, "tikv-2", "start")])
    # tikv-2 serves at 42: a quorum again, but the old leader (tikv-1) is down until tikv-3 wins at 47
    assert segs(r) == [(10, 42, "quorum_lost"), (42, 47, "no_leader")]
    assert r["by_cause"] == pytest.approx({"quorum_lost": 32, "no_leader": 5})


def test_a_voter_waiting_for_a_snapshot_does_not_count():
    logs = {"tikv-1": [line(30, "requesting snapshot", request_peer=103, request_index=0, peer_id=101, region_id=9)],
            "tikv-2": [],
            "tikv-3": [line(60, "apply snapshot with state ok", region=DESC.format(cv=5, peers=peers(
                (101, 1, ""), (102, 2, ""), (103, 3, ""))), peer_id=103, region_id=9)]}
    r, _ = run(logs, [fault(40, "tikv-2", "stop")])
    # 30-40: tikv-3 receives a snapshot but 1 and 2 are a quorum; 40-60: only 1 and the snapshot receiver 3;
    # after the snapshot tikv-1 (leader) + tikv-3 are a quorum again
    assert segs(r) == [(40, 60, "snapshot_catch_up")]


def test_isolated_leader_counts_as_lost():
    logs = {"tikv-1": [], "tikv-2": [leader_at(25, "tikv-2", 8)], "tikv-3": []}
    r, _ = run(logs, [fault(10, "tikv-1", "isolate"), fault(70, "tikv-1", "unisolate")])
    assert segs(r) == [(10, 25, "no_leader")]


def test_joint_consensus_needs_both_majorities():
    # replace store 3 by store 4: joint state {1,2,4} incoming / {1,2,3} outgoing; stores 2 and 3 down
    joint = DESC.format(cv=6, peers=peers((101, 1, ""), (102, 2, ""), (103, 3, "DemotingVoter"),
                                          (104, 4, "IncomingVoter")))
    nodes = dict(NODES, **{"tikv-4": 4})
    logs = {"tikv-1": [line(5, "conf change successfully", current_region=joint, peer_id=101, region_id=9)],
            "tikv-2": [], "tikv-3": [], "tikv-4": []}
    parsed = {n: LA.parse_tikv_log([line(-99, "start raft store thread", store_id=nodes[n])] + extra)
              for n, extra in logs.items()}
    applied = [dict(fault(10, n, "stop"), t_applied=T0 + 10) for n in ("tikv-2", "tikv-3")]
    out = LA.compute(LA.Inputs(parsed, applied, series(), (T0, T0 + 100)))
    # incoming {1,2,4}: 1 and 4 up (majority); outgoing {1,2,3}: only 1 up -> no quorum
    assert segs(out["rsms"]["9"]) == [(10, 100, "quorum_lost")]
    mem = parsed["tikv-1"].members[0][2]
    assert mem.incoming == {1, 2, 4} and mem.outgoing == {1, 2, 3} and mem.conf_ver == 6


def test_permanent_failure_stays_down_and_an_unplanned_restart_is_detected():
    logs = {"tikv-1": [], "tikv-2": [line(30, "some line"), line(35, "Welcome to TiKV"),
                                     line(38, "TiKV is ready to serve")],
            "tikv-3": [leader_at(15, "tikv-3", 8)]}
    r, out = run(logs, [fault(10, "tikv-1", "fail")])
    # tikv-1 is gone for good; tikv-2 crashed on its own (down from its last line at 30 until ready at 38)
    assert segs(r) == [(10, 15, "no_leader"), (30, 38, "quorum_lost")]
    assert any("unplanned" in w for w in out["warnings"])


def test_selftest_commands_are_classified_without_emulator_labels():
    stop = {"command": "sudo systemctl kill --signal=SIGKILL tikv-20160; sudo systemctl stop tikv-20160"}
    assert LA.classify_action(stop) == "stop"
    assert LA.classify_action({"command": "sudo systemctl start tikv-20160"}) == "start"
    assert LA.classify_action({"label": "emulator:fail:disk", "command": "x"}) == "fail"
    assert LA.classify_action({"command": "echo hi"}) is None


def test_partitions_follow_the_region_holding_their_probe_key():
    from powder.deploy.regionmap import row_key
    split = row_key(114, 500)
    stores = {s: StoreInfo(s, host=n) for n, s in NODES.items()}
    regions = [Region(9, b"", split, (1, 2, 3), leader=1, conf_ver=5),
               Region(10, split, b"", (1, 2, 3), leader=2, conf_ver=5)]
    sr = RegionMapSeries([RegionMap(T0 - 50, regions, stores)])
    logs = {"tikv-1": [], "tikv-2": [leader_at(30, "tikv-2", 8)], "tikv-3": []}
    parsed = {n: LA.parse_tikv_log(base(n) + extra) for n, extra in logs.items()}
    out = LA.compute(LA.Inputs(parsed, [dict(fault(10, "tikv-1", "stop"), t_applied=T0 + 10)], sr, (T0, T0 + 100),
                               table_id=114, keys=1000, buckets=2))
    # Region 9 (bucket 0) had its leader on the killed store; Region 10's leader (store 2) was untouched
    assert out["partitions"]["0"]["unavailable_s"] == pytest.approx(20)
    assert out["partitions"]["1"]["unavailable_s"] == 0
    assert out["overall"]["any_user_rsm_unavailable_s"] == pytest.approx(20)


def test_intervals_are_clipped_to_the_regions_lifetime():
    # Region 9 leaves the PD maps at t=40 (merged away); its leader's store died at 10 and nobody re-elected
    stores = {s: StoreInfo(s, host=n) for n, s in NODES.items()}
    r9 = Region(9, b"", b"", (1, 2, 3), leader=1, conf_ver=5)
    other = Region(10, b"", b"", (1, 2, 3), leader=2, conf_ver=5)
    sr = RegionMapSeries([RegionMap(T0 - 50, [r9], stores), RegionMap(T0 + 40, [other], stores)])
    parsed = {n: LA.parse_tikv_log(base(n)) for n in NODES}
    out = LA.compute(LA.Inputs(parsed, [dict(fault(10, "tikv-1", "stop"), t_applied=T0 + 10)], sr, (T0, T0 + 100)))
    r = out["rsms"]["9"]
    assert r["present_s"] == pytest.approx(40) and r["unavailable_s"] == pytest.approx(30)
    assert segs(r) == [(10, 40, "no_leader")]
