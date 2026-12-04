#!/usr/bin/env python3
"""Local check of deploying a per-partition placement plan (docs/plans/exec-09-live-ilp.md). No AWS.

    python3 infra/tidb/local_placement_check.py [--keep]

The local v8.5.8 cluster of local_powder_check.py (3 PD, 1 TiDB, 7 user + 3 system TiKV as catalogue machines, 1-min
repair timers) with an 8-partition table and a mixed RF 3 / RF 5 plan that keeps the majority rule:

P1 stock PD, balance-region removed: ``ilp_placement.apply`` (pinned rules, then counts only) reaches the plan;
   it still holds 3 minutes after the pins are dropped.
P2 stock repair: kill a store used by RF 3 and RF 5 partitions; every partition gets back to its RF on live stores.
P3 Powder mode at fault_rate_scale 60: rolling restart on the patched PD, install_powder (gradient table at 60x rates,
   mixed RF placements); the plan is re-applied.
P4 Powder repair: kill a store; every partition gets back to its RF, with Powder choices, and the majority rule holds.
Results: outputs/tidb/local-placement-<stamp>/summary.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from local_powder_check import (LABELS, PD_PORTS, Cluster, LocalControllerRunner, choices_since, log,  # noqa: E402
                                make_spec, majority_violations, sql, wait)

from powder.deploy import ilp_placement as IP  # noqa: E402
from powder.deploy.placement import MAX_SYSTEM_ID_SQL, placement_problems, rule_bundles, user_range  # noqa: E402
from powder.deploy.rundir import RunDir  # noqa: E402

KEYS, BUCKETS = 40000, 8


class LocalApi:
    def __init__(self, cluster):
        self.c = cluster

    def get(self, path):
        return self.c.api(path)

    def post(self, path, body):
        return self.c.api(path, body)


def make_plan(spec) -> dict:
    """RF 3 on one store per region; RF 5 on two/two/one -- both keep the majority rule (<= (RF-1)/2 per region)."""
    by_region: dict[str, list[str]] = {}
    for s in spec.slots:
        by_region.setdefault(s.region, []).append(s.name)
    e1, e2, w2 = (by_region[r] for r in ("us-east-1", "us-east-2", "us-west-2"))
    parts = []
    for b in range(BUCKETS):
        if b % 2 == 0:
            slots = [e1[b // 2 % len(e1)], e2[b // 2 % len(e2)], w2[(b // 2 + 1) % len(w2)]]
        else:
            slots = [e1[0], e1[1 + b // 2 % (len(e1) - 1)], e2[0], e2[1], w2[b // 2 % len(w2)]]
        parts.append({"index": b, "rf": len(slots), "slots": slots})
    return {"format": IP.FORMAT, "name": "local-mixed", "keys": KEYS, "partitions": parts}


def partition_state(cluster, plan, tid):
    m = cluster.region_map()
    up = {sid for sid, s in m.stores.items() if s.state == "Up"}
    out = []
    for p in plan.partitions:
        lo, hi = IP.partition_range(tid, plan.keys, plan.buckets, p.index)
        regs = [r for r in m.regions if r.start >= lo and (r.end != b"" and r.end <= hi)]
        out.append({"index": p.index, "rf": p.rf,
                    "voters": [sorted(r.voters) for r in regs],
                    "ok": bool(regs) and all(len(r.voters) == p.rf and set(r.voters) <= up and not r.pending
                                             for r in regs)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = Path.home() / "powder-local" / f"placement-{stamp}"
    out = ROOT / "outputs" / "tidb" / f"local-placement-{stamp}"
    out.mkdir(parents=True)
    spec = make_spec(work)
    spec.fault_rate_scale = 60.0
    stock = copy.deepcopy(spec)
    stock.oracle_enabled = False
    plan = IP.load_plan(make_plan(spec))
    cluster = Cluster(work, spec)
    api = LocalApi(cluster)
    results: dict = {"stamp": stamp, "plan": plan.doc}
    checks: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        log(f"  {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))

    def save():
        results["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
        (out / "summary.json").write_text(json.dumps(results, indent=1, default=str) + "\n")

    def kill_and_repair(victim, label):
        sid = cluster.store_id(victim)
        t0 = time.time()
        log(f"  killing {victim} (store {sid})")
        cluster.stop(victim, signal.SIGKILL)
        try:
            wait(lambda: all(p["ok"] for p in partition_state(cluster, plan, tid)) and
                 not any(sid in v for p in partition_state(cluster, plan, tid) for v in p["voters"]),
                 f"{label} repair", 1200, 10)
            ok = True
        except TimeoutError:
            ok = False
        st = partition_state(cluster, plan, tid)
        results[label] = {"victim": victim, "seconds": time.time() - t0, "partitions": st}
        cluster.start_tikv(victim)
        wait(lambda: cluster.api(f"/pd/api/v1/store/{sid}")["store"]["state_name"] == "Up", f"{victim} back", 300)
        return ok, st, t0

    try:
        log("P0 cluster")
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
             "CREATE TABLE IF NOT EXISTS powder.kv (id BIGINT PRIMARY KEY, v VARBINARY(1024))",
             f"SPLIT TABLE powder.kv BETWEEN (0) AND ({KEYS}) REGIONS {BUCKETS}"])
        import pymysql
        conn = pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True)
        with conn.cursor() as cur:
            for s0 in range(0, KEYS, 500):
                cur.execute("INSERT INTO powder.kv VALUES " + ",".join(f"({i}, REPEAT('x', 256))"
                                                                      for i in range(s0, s0 + 500)))
        conn.close()
        tid = int(sql(["SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE TABLE_SCHEMA='powder' AND "
                       "TABLE_NAME='kv'"], fetch=True)[0][0])
        cluster.api("/pd/api/v1/config/placement-rule", rule_bundles(first_user, 3, LABELS, data_isolation=""))
        t_rules = time.monotonic()

        def placed():
            problems = placement_problems(cluster.region_map(), first_user, 3)
            if problems and any("straddles" in p for p in problems) and time.monotonic() - t_rules > 120:
                cluster.api("/pd/api/v1/regions/split", {"split_keys": [k.hex() for k in user_range(first_user)],
                                                         "retry_limit": 5})
            return not problems
        wait(placed, "system-data placement", 900, 15)
        rundir = RunDir(out, spec.handle)
        rundir.path.mkdir(parents=True, exist_ok=True)
        rundir.update_manifest(first_user_table_id=first_user)

        # ---- P1
        log("P1 stock PD: remove balance-region, apply the plan")
        cluster.api("/pd/api/v1/schedulers/balance-region-scheduler", method="DELETE")
        names = [s for s in cluster.api("/pd/api/v1/schedulers")]
        check("P1 balance-region-scheduler removed", "balance-region-scheduler" not in names, str(names))
        rec = IP.apply(plan, stock, api, tid, first_user, timeout_s=1200, log=log)
        results["P1"] = rec
        check("P1 plan reached", True, f"{rec['placed_s']:.0f}s")
        time.sleep(180)
        sos = IP.store_of_slot(cluster.api("/pd/api/v1/stores"))
        drift = IP.mismatches(cluster.region_map(), plan, tid, IP.targets(plan, sos))
        check("P1 placement holds 3 min after the host pins are dropped", not drift, "; ".join(drift[:3]))
        save()

        # ---- P2
        log("P2 stock repair")
        ok, st, _ = kill_and_repair(plan.partitions[1].slots[0], "P2")
        check("P2 stock PD restores every partition's RF on live stores", ok,
              f"RFs {[len(p['voters'][0]) if p['voters'] else 0 for p in st]}")
        save()

        # ---- P3
        from powder.deploy.powder_install import install_powder, latest_build
        tarball, info = latest_build()
        log("P3 Powder mode at 60x")
        cluster.pd_binary = tarball.parent / "pd-server"
        for name in PD_PORTS:
            cluster.stop(name)
            cluster.start_pd(name)
            wait(lambda: cluster.leader(), "PD leader", 120, 2)
        runner = LocalControllerRunner(work / "controller-home")
        inst = install_powder(spec, rundir, runner, cluster.hosts, log=log, tarball=tarball)
        results["P3"] = {"model_id": inst.table.model_id,
                         "placement_sizes": sorted({len(e.placement) for e in inst.table.slots})}
        if "balance-region-scheduler" in cluster.api("/pd/api/v1/schedulers"):   # removal persists across restarts
            cluster.api("/pd/api/v1/schedulers/balance-region-scheduler", method="DELETE")
        rec = IP.apply(plan, spec, api, tid, first_user, timeout_s=1200, log=log)
        check("P3 plan re-applied in Powder mode", True, f"{rec['placed_s']:.0f}s")
        save()

        # ---- P4
        log("P4 Powder repair")
        ok, st, t0 = kill_and_repair(plan.partitions[1].slots[2], "P4")
        ch = choices_since(cluster, t0)
        check("P4 Powder PD restores every partition's RF on live stores", ok,
              f"RFs {[len(p['voters'][0]) if p['voters'] else 0 for p in st]}")
        check("P4 Powder scored the repairs", any(c.kind == "placement" for c in ch), f"{len(ch)} choices")
        check("P4 majority rule held", not majority_violations(cluster))
        save()
    finally:
        save()
        cluster.stop_all()
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    passed = sum(ok for _, ok, _ in checks)
    log(f"{passed}/{len(checks)} checks passed; {out / 'summary.json'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
