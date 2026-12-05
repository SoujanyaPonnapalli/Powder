"""RSM availability from machine logs (docs/plans/log-availability.md).

An RSM (a TiKV Region: one Raft group) is **available** at time t when

* it has a leader: the latest ``became leader at term T`` peer, not superseded by a later leader, not stepped down
  (``became follower/candidate/pre-candidate`` on that store) or destroyed there, whose store is up and not isolated
  and which is a voter; and
* that leader has a quorum: a majority of the voters (counting the leader) are **usable** -- store up, not isolated,
  not waiting for a snapshot. During a membership change (joint consensus) the incoming and the outgoing voter sets
  each need a majority.

The leader is up to date by Raft's election restriction; for followers "up to date" is the log proxy above (a
restarted follower counts once its TiKV serves). Unavailable time gets a cause: ``quorum_lost`` (fewer than a
majority usable even counting snapshot receivers), ``snapshot_catch_up`` (a majority only with peers still receiving a
snapshot), ``no_leader`` (a quorum is up but no leader: an election), ``unknown_membership``.

Inputs: each TiKV node's log lines, the fault log (``faults/applied.jsonl``) and PD's Region-map snapshots (which
Region holds each key partition, membership and leaders before the logs say otherwise).
"""

from __future__ import annotations

import bisect
import glob
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .pdlog import _FIELD, _HEADER, _unquote, parse_header_ts
from .regionmap import RegionMapSeries, row_key

_ROLE = re.compile(r"^became (leader|follower|candidate|pre-candidate) at term (\d+)$")
_PEER = re.compile(r"peers \{ ([^}]*) \}")
_CONF = re.compile(r"conf_ver: (\d+)")
_RID = re.compile(r"^id: (\d+)")
DESCRIPTOR_MESSAGES = {"conf change successfully": "current_region", "insert new region": "region",
                       "apply snapshot with state ok": "region", "split region": "region"}
CAUSES = ("quorum_lost", "snapshot_catch_up", "no_leader", "unknown_membership")
MAX_INTERVALS = 200


# ------------------------------------------------------------------------------------------------ TiKV logs
@dataclass
class Membership:
    conf_ver: int
    incoming: frozenset[int]          # store ids
    outgoing: frozenset[int]          # == incoming outside joint consensus


def parse_descriptor(text: str) -> tuple[int | None, Membership | None, dict[int, int]]:
    """A Region descriptor (``id: 2 start_key: ... region_epoch { conf_ver: 5 version: 5 } peers { id: 3 store_id:
    1 } ...``) -> (region id, voter membership, {peer id: store id})."""
    m = _RID.match(text.strip())
    rid = int(m.group(1)) if m else None
    c = _CONF.search(text)
    peers, inc, out = {}, set(), set()
    for body in _PEER.findall(text):
        f = dict(re.findall(r"(\w+): (\w+)", body))
        if "id" not in f or "store_id" not in f:
            continue
        pid, sid, role = int(f["id"]), int(f["store_id"]), f.get("role", "Voter")
        peers[pid] = sid
        if role in ("Voter", "IncomingVoter"):
            inc.add(sid)
        if role in ("Voter", "DemotingVoter"):
            out.add(sid)
    mem = Membership(int(c.group(1)), frozenset(inc), frozenset(out)) if c and peers else None
    return rid, mem, peers


@dataclass
class TikvLog:
    """Events from one store's TiKV log (all of its files)."""
    store: int | None = None
    roles: list[tuple[float, int, str, int]] = field(default_factory=list)       # ts, region, role, term
    members: list[tuple[float, int, Membership]] = field(default_factory=list)
    peers: dict[int, int] = field(default_factory=dict)                           # peer id -> store id
    snap_requested: list[tuple[float, int, int]] = field(default_factory=list)    # ts, region, peer
    snap_applied: list[tuple[float, int, int]] = field(default_factory=list)
    destroyed: list[tuple[float, int]] = field(default_factory=list)              # ts, region
    ready: list[float] = field(default_factory=list)                              # "TiKV is ready to serve"
    starts: list[tuple[float, float | None]] = field(default_factory=list)        # (Welcome ts, previous line ts)
    first_ts: float | None = None
    last_ts: float | None = None
    lines: int = 0


def parse_tikv_log(lines: Iterable[str], store_hint: int | None = None) -> TikvLog:
    log, prev = TikvLog(store=store_hint), None
    for line in lines:
        h = _HEADER.match(line)
        if not h:
            continue
        ts = parse_header_ts(h.group(1), h.group(2))
        msg = _unquote('"' + h.group(5) + '"')
        log.lines += 1
        log.first_ts = ts if log.first_ts is None else log.first_ts
        log.last_ts = ts
        rest = line[h.end():]
        if msg == "Welcome to TiKV":
            log.starts.append((ts, prev))
        prev = ts
        if not (msg.startswith(("became ", "requesting snapshot", "apply snapshot", "peer destroy", "TiKV is ready",
                                "start raft store")) or msg in DESCRIPTOR_MESSAGES):
            continue
        f = {k: _unquote(v) for k, v in _FIELD.findall(rest)}
        rid = int(f["region_id"]) if f.get("region_id", "").isdigit() else None
        if msg == "TiKV is ready to serve":
            log.ready.append(ts)
        elif msg == "start raft store thread" and f.get("store_id", "").isdigit():
            log.store = int(f["store_id"])
        elif (m := _ROLE.match(msg)) and rid is not None:
            log.roles.append((ts, rid, m.group(1), int(m.group(2))))
        elif msg == "requesting snapshot" and rid is not None and f.get("request_peer", "").isdigit():
            log.snap_requested.append((ts, rid, int(f["request_peer"])))
        elif msg == "peer destroy itself" and rid is not None:
            log.destroyed.append((ts, rid))
        if msg == "apply snapshot with state ok" and rid is not None and f.get("peer_id", "").isdigit():
            log.snap_applied.append((ts, rid, int(f["peer_id"])))
        if msg in DESCRIPTOR_MESSAGES and DESCRIPTOR_MESSAGES[msg] in f:
            drid, mem, peers = parse_descriptor(f[DESCRIPTOR_MESSAGES[msg]])
            log.peers.update(peers)
            if drid is not None and mem is not None:
                log.members.append((ts, drid, mem))
        if msg == "insert new region" and f.get("store_id", "").isdigit():
            log.store = int(f["store_id"])
    return log


def read_lines(paths: Iterable[Path | str]) -> list[str]:
    out = []
    for p in sorted(map(str, paths)):
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", errors="replace") as fh:
            out += fh.read().splitlines()
    out.sort(key=lambda l: l[:30])        # rotated files: the header timestamp sorts lexically
    return out


# ------------------------------------------------------------------------------------------------ faults
def classify_action(row: dict) -> str | None:
    label = row.get("label", "")
    if label.startswith("emulator:"):
        return label.split(":")[1]
    cmd = row.get("command", "")
    if "systemctl kill" in cmd:
        return "fail" if "-delete" in cmd else "stop"
    if "systemctl start" in cmd:
        return "start"
    if "iptables -I" in cmd:
        return "isolate"
    if "iptables -D" in cmd:
        return "unisolate"
    return None


Intervals = list[tuple[float, float]]


def _contains(iv: Intervals, t: float) -> bool:
    i = bisect.bisect_right(iv, (t, float("inf"))) - 1
    return i >= 0 and iv[i][0] <= t < iv[i][1]


@dataclass
class StoreTimeline:
    down: dict[int, Intervals]
    isolated: dict[int, Intervals]
    warnings: list[str]

    def usable(self, store: int, t: float) -> bool:
        return not _contains(self.down.get(store, []), t) and not _contains(self.isolated.get(store, []), t)

    def boundaries(self) -> list[float]:
        return sorted({x for d in (self.down, self.isolated) for iv in d.values() for a, b in iv for x in (a, b)})


def store_timeline(applied: list[dict], logs: dict[str, TikvLog], end: float,
                   window: tuple[float, float] | None = None) -> StoreTimeline:
    """Down and isolated intervals per store id from the fault log, restarts ending at ``TiKV is ready to serve``;
    a TiKV start the fault log does not explain is an unplanned crash (down from the previous log line)."""
    inf = float("inf")
    down: dict[int, Intervals] = defaultdict(list)
    iso: dict[int, Intervals] = defaultdict(list)
    warnings = []
    by_node = defaultdict(list)
    for row in applied:
        a = classify_action(row)
        if a:
            by_node[row["node"]].append((float(row["t_applied"]), a, float(row.get("t_done", row["t_applied"]))))
    for node, log in logs.items():
        if log.store is None:
            warnings.append(f"{node}: store id not found in its TiKV log")
            continue
        sid, t_down, t_iso = log.store, None, None
        for t, a, t_done in sorted(by_node.get(node, [])):
            if a in ("stop", "fail") and t_down is None:
                t_down = t
            if a == "fail":
                down[sid].append((t_down, inf))
                t_down = None
                break
            if a == "start" and t_down is not None:
                up = next((r for r in log.ready if r >= t), None)
                if up is None:
                    warnings.append(f"{node}: started at {t:.0f} but its log never says it is ready to serve")
                down[sid].append((t_down, up if up is not None else inf))
                t_down = None
            if a == "isolate" and t_iso is None:
                t_iso = t
            if a == "unisolate" and t_iso is not None:
                iso[sid].append((t_iso, t))
                t_iso = None
        if t_down is not None:
            down[sid].append((t_down, max(end, t_down) + 1e9))
        if t_iso is not None:
            iso[sid].append((t_iso, max(end, t_iso) + 1e9))
        for w, prev in log.starts:
            if prev is None or any(a <= w <= b for a, b in down[sid]):
                continue
            up = next((r for r in log.ready if r >= w), inf)
            down[sid].append((prev, up))
            if window is None or window[0] <= w <= window[1]:
                warnings.append(f"{node}: unplanned TiKV restart at {w:.0f} (down from {prev:.0f})")
    return StoreTimeline({s: sorted(v) for s, v in down.items()}, {s: sorted(v) for s, v in iso.items()}, warnings)


# ------------------------------------------------------------------------------------------------ evaluation
def _majority(voters: frozenset[int], ok) -> bool:
    return sum(1 for s in voters if ok(s)) >= len(voters) // 2 + 1


def evaluate_region(rid: int, events: list[tuple], stores: StoreTimeline, peers: dict[int, int], t0: float,
                    t1: float) -> list[tuple[float, float, str]]:
    """Unavailable (start, end, cause) segments of Region ``rid`` within [t0, t1). ``events`` are (ts, order, kind,
    data) tuples for this Region (log and snapshot), any time order."""
    points = sorted(set([t0] + [b for b in stores.boundaries() if t0 < b < t1] + [e[0] for e in events if t0 < e[0] < t1]))
    evs = sorted(events, key=lambda e: (e[0], e[1]))
    leader: tuple[int, int] | None = None            # (store, term)
    term, log_leader_seen = -1, False
    best: tuple[tuple[int, int], Membership] | None = None
    pending: set[int] = set()
    out: list[tuple[float, float, str]] = []
    i = 0
    for k, p in enumerate(points):
        while i < len(evs) and evs[i][0] <= p:
            ts, _, kind, d = evs[i]
            i += 1
            if kind == "member":
                key = (d[0].conf_ver, d[1])
                if best is None or key >= best[0]:
                    best = (key, d[0])
            elif kind == "role":
                store, role, t = d
                if role == "leader":
                    log_leader_seen = True
                    if t >= term:
                        leader, term = (store, t), t
                elif leader is not None and store == leader[0] and t >= leader[1]:
                    leader = None
                term = max(term, t)
            elif kind == "snapleader":
                if not log_leader_seen and d is not None:
                    leader = (d, -1)
            elif kind == "snap_req":
                pending.add(d)
            elif kind == "snap_ok":
                pending.discard(d)
            elif kind == "destroy":
                if leader is not None and leader[0] == d:
                    leader = None
                pending -= {pp for pp in pending if peers.get(pp) == d}
        end = points[k + 1] if k + 1 < len(points) else t1
        if end <= p:
            continue
        cause = None
        if best is None:
            cause = "unknown_membership"
        else:
            mem = best[1]
            waiting = {peers[pp] for pp in pending if pp in peers}
            up = lambda s: stores.usable(s, p)  # noqa: E731
            usable = lambda s: up(s) and s not in waiting  # noqa: E731
            sets = {mem.incoming, mem.outgoing}
            if not all(_majority(v, up) for v in sets):
                cause = "quorum_lost"
            elif not all(_majority(v, usable) for v in sets):
                cause = "snapshot_catch_up"
            elif leader is None or not up(leader[0]) or leader[0] not in mem.incoming:
                cause = "no_leader"
        if cause:
            if out and out[-1][1] == p and out[-1][2] == cause:
                out[-1] = (out[-1][0], end, cause)
            else:
                out.append((p, end, cause))
    return out


def _overlap(segs, a: float, b: float) -> Counter:
    c = Counter()
    for s, e, cause in segs:
        lo, hi = max(s, a), min(e, b)
        if hi > lo:
            c[cause] += hi - lo
    return c


@dataclass
class Inputs:
    logs: dict[str, TikvLog]                 # node -> parsed TiKV log
    applied: list[dict]                      # faults/applied.jsonl rows
    series: RegionMapSeries
    window: tuple[float, float]
    table_id: int | None = None
    keys: int = 0
    buckets: int = 0


def compute(inp: Inputs) -> dict:
    t0, t1 = inp.window
    stores = store_timeline(inp.applied, inp.logs, t1, inp.window)
    peers: dict[int, int] = {}
    events: dict[int, list[tuple]] = defaultdict(list)
    for log in inp.logs.values():
        peers.update(log.peers)
    for log in inp.logs.values():
        s = log.store
        for ts, rid, mem in log.members:
            events[rid].append((ts, 0, "member", (mem, 1)))
        for ts, rid, role, term in log.roles:
            events[rid].append((ts, 1, "role", (s, role, term)))
        for ts, rid, peer in log.snap_requested:
            events[rid].append((ts, 2, "snap_req", peer))
        for ts, rid, peer in log.snap_applied:
            events[rid].append((ts, 3, "snap_ok", peer))
        for ts, rid in log.destroyed:
            events[rid].append((ts, 4, "destroy", s))
    maps = inp.series.maps
    presence: dict[int, Intervals] = defaultdict(list)
    for j, m in enumerate(maps):
        a = max(m.ts, t0) if j else t0
        b = min(maps[j + 1].ts, t1) if j + 1 < len(maps) else t1
        for r in m.regions:
            v = frozenset(r.voters)
            events[r.id].append((m.ts, 0, "member", (Membership(r.conf_ver, v, v), 0)))
            events[r.id].append((m.ts, 1, "snapleader", r.leader))
            if b > a:
                iv = presence[r.id]
                if iv and abs(iv[-1][1] - a) < 1e-6:
                    iv[-1] = (iv[-1][0], b)
                else:
                    iv.append((a, b))
    klass = {}
    store_info = maps[-1].stores
    for m in maps:
        for r in m.regions:
            klass[r.id] = ("system" if r.voters and all(store_info.get(s) and store_info[s].machine_class == "system"
                                                        for s in r.voters) else "user")
    rsms, segs_of = {}, {}
    for rid, iv in presence.items():
        segs = evaluate_region(rid, events[rid], stores, peers, t0, t1)
        segs = [(s, e, c) for s, e, c in segs if any(a < e and s < b for a, b in iv)]
        inside = Counter()
        for a, b in iv:
            inside += _overlap(segs, a, b)
        segs_of[rid] = segs
        present = sum(b - a for a, b in iv)
        rsms[str(rid)] = {"class": klass.get(rid, "user"), "present_s": present,
                          "unavailable_s": sum(inside.values()), "by_cause": dict(inside),
                          "unavailability": sum(inside.values()) / present if present else None,
                          # clipped to the Region's lifetime (a merged-away Region otherwise ran on to the window end)
                          "intervals": [[max(s, a), min(e, b), c] for s, e, c in segs for a, b in iv
                                        if min(e, b) > max(s, a)][:MAX_INTERVALS]}
    user = [v for v in rsms.values() if v["class"] == "user"]
    any_user: Intervals = []
    for rid, v in rsms.items():
        if v["class"] == "user":
            for a, b in presence[int(rid)]:
                any_user += [(max(s, a), min(e, b)) for s, e, _ in segs_of[int(rid)] if min(e, b) > max(s, a)]
    any_user.sort()
    union, cur = 0.0, None
    for s, e in any_user:
        if cur is None or s > cur[1]:
            union += (cur[1] - cur[0]) if cur else 0.0
            cur = [s, e]
        else:
            cur[1] = max(cur[1], e)
    union += (cur[1] - cur[0]) if cur else 0.0
    res = {
        "window": {"start": t0, "end": t1, "seconds": t1 - t0},
        "rsms": rsms,
        "overall": {
            "user_rsms": len(user),
            "user_rsm_time_unavailability": (sum(v["unavailable_s"] for v in user) /
                                             sum(v["present_s"] for v in user)) if user else None,
            "user_unavailable_s_by_cause": dict(sum((Counter(v["by_cause"]) for v in user), Counter())),
            "any_user_rsm_unavailable_s": union,
            "elections_in_window": sum(1 for log in inp.logs.values() for ts, _, role, _ in log.roles
                                       if role == "leader" and t0 <= ts < t1),
        },
        "stores": {"down": {str(s): iv for s, iv in stores.down.items()},
                   "isolated": {str(s): iv for s, iv in stores.isolated.items()}},
        "warnings": stores.warnings,
        "partitions": None,
    }
    if inp.table_id is not None and inp.buckets:
        parts = {}
        for b in range(inp.buckets):
            key = row_key(inp.table_id, int((b + 0.5) * inp.keys / inp.buckets))
            c, iv = Counter(), []
            for j, m in enumerate(maps):
                a = max(m.ts, t0) if j else t0
                e = min(maps[j + 1].ts, t1) if j + 1 < len(maps) else t1
                r = m.find(key)
                if e > a and r is not None:
                    c += _overlap(segs_of.get(r.id, []), a, e)
                    for s0, e0, cause in segs_of.get(r.id, []):
                        lo, hi = max(s0, a), min(e0, e)
                        if hi > lo:
                            if iv and abs(iv[-1][1] - lo) < 1e-6 and iv[-1][2] == cause:
                                iv[-1][1] = hi
                            else:
                                iv.append([lo, hi, cause])
            u = sum(c.values())
            parts[str(b)] = {"unavailable_s": u, "unavailability": u / (t1 - t0), "by_cause": dict(c),
                             "intervals": iv[:MAX_INTERVALS]}
        res["partitions"] = parts
        ua = [p["unavailability"] for p in parts.values()]
        res["overall"]["mean_partition_unavailability"] = sum(ua) / len(ua)
        res["overall"]["worst_partition_unavailability"] = max(ua)
    return res


def from_experiment(exp: Path, series: RegionMapSeries, window: tuple[float, float], table_id: int | None,
                    keys: int, buckets: int) -> dict | None:
    """Log availability for a collected experiment directory (``logs/<node>/tikv-*/log/tikv*.log``)."""
    logs = {}
    hosts = {s.host: sid for sid, s in series.maps[-1].stores.items() if s.host}
    for node_dir in sorted(p for p in (exp / "logs").glob("*") if p.is_dir()):
        files = [f for f in glob.glob(str(node_dir / "tikv-*" / "log" / "tikv*.log*")) if "stderr" not in f]
        if files:
            logs[node_dir.name] = parse_tikv_log(read_lines(files), hosts.get(node_dir.name))
    if not logs:
        return None
    applied_p = exp / "faults" / "applied.jsonl"
    applied = [json.loads(l) for l in applied_p.read_text().splitlines()] if applied_p.exists() else []
    return compute(Inputs(logs, applied, series, window, table_id, keys, buckets))
