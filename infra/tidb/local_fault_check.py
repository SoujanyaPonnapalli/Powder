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
Regions elsewhere; restore brings every other store back; isolation makes PD lose a store and unisolate returns it.
Results: outputs/tidb/local-faults-<stamp>/summary.json.
"""

from __future__ import annotations

import argparse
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
        self.cluster, self.stop_ev, self.samples = cluster, threading.Event(), []

    def run(self):
        while not self.stop_ev.is_set():
            try:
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


class Prober(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop_ev, self.ok, self.fail = threading.Event(), 0, 0

    def run(self):
        i = 0
        while not self.stop_ev.is_set():
            try:
                sql([f"REPLACE INTO powder.t VALUES ({i % 40000}, 'p')"])
                self.ok += 1
            except Exception:  # noqa: BLE001
                self.fail += 1
            i += 7919
            self.stop_ev.wait(1)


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
