#!/usr/bin/env python3
"""Local end-to-end check of the failure emulator (docs/plans/exec-08-failure-emulator.md §2). No AWS.

    python3 infra/tidb/local_fault_check.py [--keep] [--horizon-s 2700] [--rate-scale 500]

Runs the local v8.5.8 cluster of ``local_powder_check.py`` (3 PD, 1 TiDB, 7 user + 3 system TiKV, each TiKV a
catalogue machine, stock PD, 1-minute repair timers), builds the emulator schedules for its spec with the production
code (:func:`powder.deploy.fault_injection.spec_schedules`) and executes them. Local stand-ins for the TiUP commands:
``stop`` = SIGKILL the TiKV, ``start`` = start it again on its data, ``fail`` = SIGKILL and delete its data directory
(never restarted), ``isolate``/``unisolate`` = SIGSTOP/SIGCONT (a node that answers nobody).

Hazards are multiplied by ``--rate-scale`` so a short run has faults; the run seed is the first one (from 1) whose
schedule has one permanent failure on a user store, at least two transient stop/start pairs that finish in the
horizon, at least one fault on a system store, at most two stores down at once, and no other store down during the
first five minutes after the permanent failure (the checks are about the emulator, not about availability). The search is deterministic, so the run is reproducible.

Checks: schedules reproduce byte for byte from their headers; every action applied on time; PD sees each stopped
store leave Up and each restarted store return; the failed store stays down with its data gone and PD moves all its
Regions elsewhere; restore brings every other store back; isolation makes PD lose a store and unisolate returns it;
RSM availability computed from the TiKV logs and the fault log (powder.deploy.log_availability) agrees with
per-partition probes (one write per partition per second, 5 s timeout).
Results: outputs/tidb/local-faults-<stamp>/summary.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_powder_check import (CATALOGUE, LABELS, PD_PORTS, Cluster, log, pick_machines, sql,  # noqa: E402
                                wait)

from powder.deploy import fault_injection as FI  # noqa: E402
from powder.deploy import spec as S  # noqa: E402
from powder.deploy.placement import MAX_SYSTEM_ID_SQL, placement_problems, rule_bundles, user_range  # noqa: E402
from powder.deploy.remote import Result  # noqa: E402
from powder.deploy import log_availability as LA  # noqa: E402
from powder.deploy.regionmap import RegionMapSeries  # noqa: E402
from powder.faults import FaultLibrary, emulation  # noqa: E402

SCENARIO = "scenario/canonical-central-az-aware@v3"
SEED_SEARCH = 2000
REPAIR_QUIET_S = 300.0


_BASE: list[S.ClusterSpec] = []


def make_spec(seed: int) -> S.ClusterSpec:
    """The local cluster's spec with run seed ``seed`` (parsed once: it loads the catalogue)."""
    import copy
    if not _BASE:
        _BASE.append(_parse_spec())
    sp = copy.deepcopy(_BASE[0])
    sp.seed = seed
    return sp


def _parse_spec() -> S.ClusterSpec:
    user, system = pick_machines()
    return S.parse_spec({
        "handle": "LocalFaults", "replication_factor": 3, "catalogue": CATALOGUE, "scenario": SCENARIO, "seed": 1,
        "control_plane": {"region": "us-east-1", "pd": 3, "tidb_per_region": 1, "loadgen_per_region": 1,
                          "system_tikv_per_region": 0},
        "slots": {f"tikv-{i + 1}": {"machine": m} for i, m in enumerate(user)},
        "system_slots": {f"systikv-{i + 1}": {"machine": m} for i, m in enumerate(system)}})


def down_intervals(sched: dict, horizon: float) -> list[tuple[float, float]]:
    out, t0 = [], None
    for a in sched["actions"]:
        if a["action"] in ("stop", "fail") and t0 is None:
            t0 = a["t"]
        if a["action"] == "start" and t0 is not None:
            out.append((t0, a["t"]))
            t0 = None
        if a["action"] == "fail":
            out.append((t0, horizon))
            t0 = None
    if t0 is not None:
        out.append((t0, horizon))
    return out


def max_concurrent(intervals) -> int:
    edges = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals], key=lambda x: (x[0], x[1]))
    n = best = 0
    for _, d in edges:
        n += d
        best = max(best, n)
    return best


def acceptable(schedules: dict, horizon: float) -> bool:
    stores = {n: s for n, s in schedules.items() if s["header"]["machine"]}
    fails = [n for n, s in stores.items() for a in s["actions"] if a["action"] == "fail"]
    pairs = sum(1 for s in stores.values() for a in s["actions"] if a["action"] == "start")
    on_sys = any(s["actions"] for n, s in stores.items() if n.startswith("systikv"))
    if len(fails) != 1 or not fails[0].startswith("tikv-") or pairs < 2 or not on_sys:
        return False
    if any(s["actions"] for s in schedules.values() if not s["header"]["machine"]):
        return False                                               # no outages (isolation is checked separately)
    t_fail = next(a["t"] for a in stores[fails[0]]["actions"] if a["action"] == "fail")
    others = [i for n, s in stores.items() if n != fails[0] for i in down_intervals(s, horizon)]
    if any(s < t_fail + REPAIR_QUIET_S and e > t_fail for s, e in others):
        return False                                               # PD repairs the failed store undisturbed
    return max_concurrent([i for s in stores.values() for i in down_intervals(s, horizon)]) <= 2


def choose_seed(horizon: float, scale: float, lib, cat) -> tuple[int, dict]:
    for seed in range(1, SEED_SEARCH + 1):
        sch = FI.spec_schedules(make_spec(seed), horizon, rate_scale=scale, lib=lib, cat=cat)
        if acceptable(sch, horizon):
            return seed, sch
    raise RuntimeError(f"no seed in 1..{SEED_SEARCH} gives an acceptable schedule at rate scale {scale}")


def compare_with_probes(la: dict, records, t0: float, t1: float, slack_s: float = 3.0, timeout_s: float = 5.0,
                        min_outage_s: float = 5.0) -> dict:
    """A probe scheduled at s fails when its partition is unavailable somewhere in [s, s + timeout]; allow ``slack_s``
    for TiDB's own backoff and clock skew. Precision: failed ticks near a log interval; recall: log intervals of at
    least ``min_outage_s`` with a failed tick inside."""
    failed = [(t, b) for t, b, ok in records if not ok and t0 <= t <= t1 - timeout_s]
    iv = {int(b): p["intervals"] for b, p in (la["partitions"] or {}).items()}
    explained = sum(1 for t, b in failed if any(s - slack_s <= t + timeout_s and t <= e + slack_s
                                                for s, e, _ in iv.get(b, [])))
    outages = [(b, s, e) for b, lst in iv.items() for s, e, _ in lst if e - s >= min_outage_s]
    seen = sum(1 for b, s, e in outages if any(bb == b and s - timeout_s <= t <= e for t, bb in failed))
    return {"failed_ticks": len(failed), "failed_ticks_explained": explained, "outages": len(outages),
            "outages_seen": seen, "precision": explained / len(failed) if failed else 1.0,
            "recall": seen / len(outages) if outages else 1.0,
            "probe_failed_s_by_bucket": dict(sorted(collections.Counter(b for _, b in failed).items())),
            "log_unavailable_s_by_bucket": {b: round(p["unavailable_s"], 1)
                                            for b, p in (la["partitions"] or {}).items()}}


class LocalFaultRunner:
    """Interprets ``ctl <node> <action>`` against the local cluster's processes."""

    def __init__(self, cluster: Cluster):
        self.cluster = cluster
        self.lock = threading.Lock()

    def proc(self, node: str):
        return self.cluster.procs.get("tidb" if node.startswith("tidb-") else node)

    def run(self, node, command, timeout=600, check=True):
        _, name, action = command.split()
        c = self.cluster
        with self.lock:
            try:
                if action == "stop":
                    c.stop(name, signal.SIGKILL, wait=10)
                elif action == "start":
                    if name not in c.procs:
                        c.start_tikv(name)
                elif action == "fail":
                    c.stop(name, signal.SIGKILL, wait=10)
                    shutil.rmtree(c.d(name) / "data", ignore_errors=True)
                elif action in ("isolate", "unisolate"):
                    p = self.proc(name)
                    if p is not None:
                        os.killpg(p.pid, signal.SIGSTOP if action == "isolate" else signal.SIGCONT)
                else:
                    return Result(2, "", f"unknown action {action}")
            except Exception as e:  # noqa: BLE001
                return Result(1, "", str(e))
        return Result(0, "", "")


class StoreWatcher(threading.Thread):
    """PD's view of each store (by host label) every 2 s."""

    def __init__(self, cluster: Cluster):
        super().__init__(daemon=True)
        self.cluster, self.stop_ev, self.samples, self.maps = cluster, threading.Event(), [], []
        self._last_map = 0.0

    def run(self):
        while not self.stop_ev.is_set():
            try:
                if time.time() - self._last_map >= 10:          # Region map, as the experiment snapshotter does
                    self._last_map = time.time()
                    self.maps.append(self.cluster.region_map())
                stores = self.cluster.api("/pd/api/v1/stores", timeout=5)["stores"]
                now = time.time()
                for s in stores:
                    host = dict((l["key"], l["value"]) for l in s["store"].get("labels", [])).get("host")
                    self.samples.append((now, host, s["store"].get("state_name"),
                                         s.get("status", {}).get("region_count", 0)))
            except Exception:  # noqa: BLE001
                pass
            self.stop_ev.wait(2)

    def states(self, host: str, t0: float, t1: float) -> list[str]:
        return [st for t, h, st, _ in self.samples if h == host and t0 <= t <= t1]


class Prober:
    """Every second, one write per key partition (the row in the middle of each of ``buckets`` equal slices of the
    table), 5 s client timeout, never retried: (scheduled ts, bucket, ok)."""

    def __init__(self, keys: int = 40000, buckets: int = 24, timeout_s: int = 5):
        self.keys, self.buckets, self.timeout_s = keys, buckets, timeout_s
        self.stop_ev, self.records, self.lock = threading.Event(), [], threading.Lock()
        self.threads = [threading.Thread(target=self._loop, args=(b,), daemon=True) for b in range(buckets)]

    @property
    def ok(self):
        return sum(r[2] for r in self.records)

    @property
    def fail(self):
        return sum(not r[2] for r in self.records)

    def start(self):
        for t in self.threads:
            t.start()

    def _connect(self):
        import pymysql
        return pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True, connect_timeout=self.timeout_s,
                               read_timeout=self.timeout_s, write_timeout=self.timeout_s)

    def _loop(self, b: int):
        row = int((b + 0.5) * self.keys / self.buckets)
        conn, nxt = None, float(int(time.time()) + 1)
        while not self.stop_ev.is_set():
            self.stop_ev.wait(max(0.0, nxt - time.time()))
            sched, nxt = nxt, nxt + 1
            ok = False
            try:
                conn = conn or self._connect()
                with conn.cursor() as cur:
                    cur.execute(f"REPLACE INTO powder.t VALUES ({row}, 'p')")
                ok = time.time() - sched <= self.timeout_s
            except Exception:  # noqa: BLE001
                try:
                    conn and conn.close()
                except Exception:  # noqa: BLE001
                    pass
                conn = None
            with self.lock:
                self.records.append((sched, b, ok))
            if time.time() > nxt:                      # a slow probe: skip the ticks it covered
                nxt = float(int(time.time()) + 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--horizon-s", type=float, default=2700)
    ap.add_argument("--rate-scale", type=float, default=500)
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = Path.home() / "powder-local" / f"faults-{stamp}"
    out = ROOT / "outputs" / "tidb" / f"local-faults-{stamp}"
    out.mkdir(parents=True)
    lib = FaultLibrary.load()
    sp0 = make_spec(1)
    cat = S.load_catalogue(sp0.catalogue)[0]
    results: dict = {"stamp": stamp, "work": str(work), "horizon_s": a.horizon_s, "rate_scale": a.rate_scale}
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        log(f"  {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))

    def save() -> None:
        results["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
        (out / "summary.json").write_text(json.dumps(results, indent=1, default=str) + "\n")

    # ---- F0: schedules
    log("F0 choosing the run seed and building the schedules")
    seed, schedules = choose_seed(a.horizon_s, a.rate_scale, lib, cat)
    spec = make_spec(seed)
    FI.write_schedules(out / "schedules", schedules)
    texts = {p.stem: p.read_text() for p in (out / "schedules").glob("*.json")}
    again = FI.spec_schedules(make_spec(seed), a.horizon_s, rate_scale=a.rate_scale, lib=lib, cat=cat)
    check("F0 schedules reproduce byte for byte from their headers",
          all(emulation.verify(t, lib, cat) for t in texts.values()) and
          all(emulation.dumps(again[n]) == t for n, t in texts.items()), f"run seed {seed}, {len(texts)} nodes")
    results["run_seed"], results["faults"] = seed, FI.summary(schedules)
    for n, s in sorted(schedules.items()):
        if s["actions"]:
            log(f"  {n} ({s['header']['machine']}, node seed {s['header']['node_seed']}): " +
                ", ".join(f"{x['action']}@{x['t']:.0f}" for x in s["actions"]))
    save()

    cluster = Cluster(work, spec)
    results["machines"] = {n.name: n.machine for n in cluster.tikv}
    watcher, prober = StoreWatcher(cluster), Prober()
    try:
        # ---- F1: cluster (as local_powder_check S0)
        log("F1 starting the cluster (official PD)")
        for name in PD_PORTS:
            cluster.start_pd(name)
        wait(lambda: cluster.leader(), "PD leader", 120, 2)
        for n in cluster.tikv:
            cluster.start_tikv(n.name)
        wait(lambda: sum(s["store"].get("state_name") == "Up" for s in cluster.api("/pd/api/v1/stores")["stores"])
             == len(cluster.tikv), "all TiKV Up", 300)
        cluster.start_tidb()
        wait(lambda: sql(["SELECT 1"], fetch=True), "TiDB", 300)
        first_user = int(sql([MAX_SYSTEM_ID_SQL], fetch=True)[-1][0]) + 1
        sql(["CREATE DATABASE IF NOT EXISTS powder",
             "CREATE TABLE IF NOT EXISTS powder.t (id BIGINT PRIMARY KEY, v VARBINARY(1024))",
             "SPLIT TABLE powder.t BETWEEN (0) AND (40000) REGIONS 24"])
        import pymysql
        conn = pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True)
        with conn.cursor() as cur:
            for start in range(0, 40000, 500):
                cur.execute("INSERT INTO powder.t VALUES " + ",".join(f"({i}, REPEAT('x', 512))"
                                                                     for i in range(start, start + 500)))
        conn.close()
        cluster.api("/pd/api/v1/config/placement-rule", rule_bundles(first_user, 3, LABELS, data_isolation=""))
        t_rules = time.monotonic()

        def placed():
            problems = placement_problems(cluster.region_map(), first_user, 3)
            if problems and any("straddles" in p for p in problems) and time.monotonic() - t_rules > 120:
                cluster.api("/pd/api/v1/regions/split", {"split_keys": [k.hex() for k in user_range(first_user)],
                                                         "retry_limit": 5})
            return not problems
        wait(placed, "system-data placement", 900, 15)
        cluster.api("/pd/api/v1/config/placement-rule", rule_bundles(first_user, 3, LABELS, data_isolation="region"))
        results["regions"] = len(cluster.region_map().regions)
        tid = int(sql(["SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE TABLE_SCHEMA='powder' AND "
                       "TABLE_NAME='t'"], fetch=True)[0][0])
        save()

        # ---- F2: run the schedules
        runner = LocalFaultRunner(cluster)
        actions = FI.to_actions(spec, schedules, FI.ScriptCommands("ctl"))
        log(f"F2 running {len(actions)} action(s) over {a.horizon_s:.0f}s")
        watcher.start()
        prober.start()
        t_start = time.time()
        applied = FI.run_actions(actions, runner, log=log)
        rest = t_start + a.horizon_s - time.time()
        if rest > 0:
            time.sleep(rest)
        (out / "applied.jsonl").write_text(FI.dump_jsonl(applied))
        late = max((x["t_applied"] - x["t_planned"] for x in applied), default=0.0)
        check("F2 every action applied, on time", all(x["returncode"] == 0 for x in applied) and late < 2.0,
              f"{len(applied)} actions, max lateness {late:.2f}s")
        stores = {n.name for n in cluster.tikv}
        by_label = {}
        for x in applied:
            by_label.setdefault((x["node"], x["label"].split(":")[1]), []).append(x["t_applied"])
        gone, back = [], []
        for (node, act), ts in by_label.items():
            if node not in stores:
                continue
            for t in ts:
                window = watcher.states(node, t, t + (60 if act in ("stop", "fail") else 120))
                if act in ("stop", "fail"):
                    gone.append(any(st != "Up" for st in window))
                elif act == "start":
                    back.append(bool(window) and window[-1] == "Up")
        check("F2 PD sees every stopped store leave Up within 60s", all(gone) and gone, f"{sum(gone)}/{len(gone)}")
        check("F2 PD sees every restarted store Up again within 120s", all(back) and back, f"{sum(back)}/{len(back)}")

        # ---- F3: the permanently failed store
        failed = results["faults"]["failed"][0]
        sid = cluster.store_id(failed)
        data_gone = not (cluster.work / failed / "data").exists()

        def repaired():
            m = cluster.region_map()
            on_failed = [r for r in m.regions if sid in r.voters]
            return not on_failed and m
        try:
            wait(repaired, f"repair of {failed}", 1200, 10)
            ok_repair = True
        except TimeoutError:
            ok_repair = False
        states = watcher.states(failed, t_start, time.time())
        check(f"F3 {failed} stays down after its permanent failure, data deleted, PD moves its Regions away",
              data_gone and ok_repair and failed not in cluster.procs and "Up" not in states[-30:],
              f"store {sid}, data_deleted={data_gone}, repaired={ok_repair}")

        # ---- F4: restore
        restore = FI.restore_commands(spec, schedules, FI.ScriptCommands("ctl"), None)
        for node, cmd in restore:
            runner.run(node, cmd)
        results["restored"] = [n for n, _ in restore]

        def all_up():
            st = {dict((l["key"], l["value"]) for l in s["store"].get("labels", [])).get("host"):
                  s["store"].get("state_name") for s in cluster.api("/pd/api/v1/stores")["stores"]}
            return all(st.get(n) == "Up" for n in stores - {failed})
        try:
            wait(all_up, "every non-failed store Up", 300, 5)
            check("F4 restore brings every other store back Up", True, f"restored {results['restored']}")
        except TimeoutError as e:
            check("F4 restore brings every other store back Up", False, str(e))

        # ---- F5: isolation (no outage at this rate scale and horizon; exercised directly)
        victim = next(n for n in sorted(stores) if n != failed)
        t0 = time.time()
        runner.run(victim, f"ctl {victim} isolate")
        try:
            wait(lambda: cluster.api("/pd/api/v1/store/%d" % cluster.store_id(victim))["store"]["state_name"] != "Up",
                 f"{victim} lost", 120, 3)
            lost = True
        except TimeoutError:
            lost = False
        t1 = time.time()
        runner.run(victim, f"ctl {victim} unisolate")
        try:
            wait(lambda: cluster.api("/pd/api/v1/store/%d" % cluster.store_id(victim))["store"]["state_name"] == "Up",
                 f"{victim} back", 180, 3)
            returned = True
        except TimeoutError:
            returned = False
        check("F5 isolate makes PD lose the store, unisolate returns it", lost and returned,
              f"lost after {t1 - t0:.0f}s")
        results["probe"] = {"ok": prober.ok, "fail": prober.fail}
        log(f"  SQL probe: {prober.ok} ok, {prober.fail} failed")

        # ---- F6: availability from the logs vs the probes
        t_end = time.time() - 6                         # the last probes' outcomes are known
        applied_all = applied + [{"node": victim, "label": "emulator:isolate", "t_applied": t0},
                                 {"node": victim, "label": "emulator:unisolate", "t_applied": t1}]
        logs = {n.name: LA.parse_tikv_log(LA.read_lines([cluster.work / n.name / "tikv.log"])) for n in cluster.tikv}
        la = LA.compute(LA.Inputs(logs, applied_all, RegionMapSeries(watcher.maps), (t_start, t_end), tid,
                                  prober.keys, prober.buckets))
        (out / "log_availability.json").write_text(json.dumps(la, indent=1) + "\n")
        (out / "probes.jsonl").write_text(FI.dump_jsonl({"ts": t, "bucket": b, "ok": ok}
                                                        for t, b, ok in prober.records))
        cmp = compare_with_probes(la, prober.records, t_start, t_end)
        results["log_vs_probe"] = cmp
        log(f"  log availability: {la['overall']}")
        check("F6 failed probes fall inside log-derived unavailability", cmp["precision"] >= 0.9,
              f"{cmp['failed_ticks_explained']}/{cmp['failed_ticks']} failed probe ticks explained")
        check("F6 log-derived outages of >= 5 s are seen by the probes", cmp["recall"] >= 0.9,
              f"{cmp['outages_seen']}/{cmp['outages']} outages")
    finally:
        watcher.stop_ev.set()
        prober.stop_ev.set()
        save()
        (out / "store_states.jsonl").write_text(FI.dump_jsonl(
            {"t": t, "host": h, "state": st, "regions": rc} for t, h, st, rc in watcher.samples))
        cluster.stop_all()
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    passed = sum(ok for _, ok, _ in checks)
    log(f"{passed}/{len(checks)} checks passed; {out / 'summary.json'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
