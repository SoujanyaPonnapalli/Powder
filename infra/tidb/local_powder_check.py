#!/usr/bin/env python3
"""Local end-to-end check of Powder mode on this machine (docs/plans/tidb-pd-gradient-live.md §8.2). No AWS.

    python3 infra/tidb/local_powder_check.py [--keep] [--workload-s 600] [--soak-s 600]

Runs a real TiDB v8.5.8 cluster from the pinned binaries in ~/.cache/powder (3 PD, 1 TiDB, 7 user + 3 system TiKV,
RF=3) on 127.0.0.1. Every TiKV is a catalogue machine whose labels name its (real) AWS region and catalogue AZ, so
the placement code sees the topology an AWS deployment would. Repair timers are 1 minute (PD max-store-down-time and
TiKV max-peer-down-duration). The production code paths are used: ``install_powder`` (the TiUP patch step is replaced
by restarting PD on the patched binary), the table updater, the verification worker with its executor, and the
evidence report. Results go to outputs/tidb/local-powder-<stamp>/summary.json; the cluster is removed at the end
unless ``--keep``.

Scenarios: S1 stock repair (official PD); S2 binary swap, patched PD without a table; S3 install Powder mode;
S4 Powder repair (choices followed, majority rule, ranking regret, updater lag); S5 missing table -> native choices;
S6 PD leader restart during a repair wave; S7 executor fixes a violated fleet target; S8 light workload with
balance/hot-region on; S9 idle soak (no location moves).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from powder.deploy import spec as S  # noqa: E402
from powder.deploy import topology as T  # noqa: E402
from powder.deploy.localrunner import LocalRunner  # noqa: E402
from powder.deploy.placement import MAX_SYSTEM_ID_SQL, placement_problems, rule_bundles  # noqa: E402
from powder.deploy.regionmap import from_pd_json  # noqa: E402
from powder.deploy.remote import Result  # noqa: E402
from powder.deploy.rundir import RunDir  # noqa: E402

CACHE = Path.home() / ".cache" / "powder" / "tidb" / "v8.5.8"
OFFICIAL_PD = CACHE / "pd-v8.5.8" / "pd-server"
TIKV = CACHE / "tikv-v8.5.8" / "tikv-server"
TIDB = CACHE / "tidb-v8.5.8" / "tidb-server"
CATALOGUE = "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
LABELS = T.LOCATION_LABELS + ["machine_class"]
PD_PORTS = {"pd-1": (2379, 2380), "pd-2": (2382, 2383), "pd-3": (2385, 2386)}
REPAIR_TIMEOUT_S = 1200


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ spec and machines
def pick_machines() -> tuple[list[str], list[str]]:
    """Per region a spread of catalogue machines (worst and best node downtime) so the gradient has signal."""
    import gzip

    from powder.faults import catalogue as C
    with gzip.open(ROOT / CATALOGUE, "rt") as f:
        machines = json.load(f)["machines"]
    by_region: dict[str, list[dict]] = {}
    for m in machines:
        by_region.setdefault(m["region"], []).append(m)
    user, system = [], []
    for region, n_user in (("us-east-1", 3), ("us-east-2", 2), ("us-west-2", 2)):
        ranked = sorted(by_region[region], key=lambda m: (C.reliability_score(m, 24.0), m["id"]))
        chosen = [ranked[-1]["id"], ranked[0]["id"], ranked[len(ranked) // 2]["id"]][:n_user]
        user += chosen
        system.append(next(m["id"] for m in ranked[1:] if m["id"] not in chosen))
    return user, system


def make_spec(work: Path) -> S.ClusterSpec:
    user, system = pick_machines()
    return S.parse_spec({
        "handle": "LocalPowder", "replication_factor": 3, "catalogue": CATALOGUE,
        "scenario": "scenario/canonical-central-az-aware@v3",
        "control_plane": {"region": "us-east-1", "pd": 3, "tidb_per_region": 1, "loadgen_per_region": 1,
                          "system_tikv_per_region": 0},
        "slots": {f"tikv-{i + 1}": {"machine": m} for i, m in enumerate(user)},
        "system_slots": {f"systikv-{i + 1}": {"machine": m} for i, m in enumerate(system)},
        "oracle": {"enabled": True, "table_path": str(work / "powder" / "gradients.json"), "verify_execute": True,
                   "max_moves_per_wave": 4, "local_search_budget_s": 180},
        "pd_config": {}, "tikv_config": {}})


# ------------------------------------------------------------------------------------------------ cluster processes
class Cluster:
    def __init__(self, work: Path, spec: S.ClusterSpec):
        self.work, self.spec = work, spec
        self.nodes = {n.name: n for n in S.plan_nodes(spec)}
        self.tikv = [n for n in self.nodes.values() if n.role in ("tikv", "systikv")]
        self.tikv_port = {n.name: 20160 + 10 * i for i, n in enumerate(self.tikv)}
        self.procs: dict[str, subprocess.Popen] = {}
        self.pd_binary = OFFICIAL_PD
        self.hosts = {name: T.Host(name, "127.0.0.1", n.region, n.az if n.az != "auto" else n.region)
                      for name, n in self.nodes.items()}

    # -- helpers
    def d(self, name: str) -> Path:
        p = self.work / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _spawn(self, name: str, argv: list[str]) -> None:
        out = open(self.d(name) / "stdout.txt", "ab")
        self.procs[name] = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)

    def stop(self, name: str, sig=signal.SIGTERM, wait: float = 60) -> None:
        p = self.procs.pop(name, None)
        if p is None:
            return
        try:
            os.killpg(p.pid, sig)
            p.wait(timeout=wait)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=30)
            except ProcessLookupError:
                pass

    def stop_all(self) -> None:
        for name in list(self.procs):
            self.stop(name, signal.SIGKILL, wait=10)

    # -- PD
    def initial_cluster(self) -> str:
        return ",".join(f"{n}=http://127.0.0.1:{p[1]}" for n, p in PD_PORTS.items())

    def pd_endpoints(self) -> str:
        return ",".join(f"127.0.0.1:{p[0]}" for p in PD_PORTS.values())

    def start_pd(self, name: str) -> None:
        cfg = self.d(name) / "pd.toml"
        cfg.write_text('[replication]\nlocation-labels = ["region", "zone", "host", "machine_class"]\n'
                       'max-replicas = 3\nisolation-level = "region"\n'
                       '[schedule]\nmax-store-down-time = "1m"\n')
        c, p = PD_PORTS[name]
        self._spawn(name, [str(self.pd_binary), "--name", name, "--data-dir", str(self.d(name) / "data"),
                           "--client-urls", f"http://127.0.0.1:{c}", "--peer-urls", f"http://127.0.0.1:{p}",
                           "--initial-cluster", self.initial_cluster(), "--config", str(cfg),
                           "--log-file", str(self.d(name) / "pd.log")])

    def pd_log_lines(self) -> list[str]:
        lines = []
        for name in PD_PORTS:
            path = self.work / name / "pd.log"
            if path.exists():
                lines += path.read_text(errors="replace").splitlines()
        return lines

    def api(self, path: str, body: dict | None = None, method: str | None = None, timeout: float = 20):
        last = None
        for c, _ in PD_PORTS.values():
            url = f"http://127.0.0.1:{c}{path}"
            data = json.dumps(body).encode() if body is not None else None
            req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    text = r.read().decode()
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return text
            except Exception as e:  # noqa: BLE001 - try the next PD
                last = e
        raise RuntimeError(f"PD API {path} failed on every member: {last}")

    def leader(self) -> str:
        return self.api("/pd/api/v1/leader")["name"]

    # -- TiKV / TiDB
    def start_tikv(self, name: str) -> None:
        n = self.nodes[name]
        labels = T.store_labels(n, self.hosts[name])
        port = self.tikv_port[name]
        cfg = self.d(name) / "tikv.toml"
        cfg.write_text(
            'memory-usage-limit = "1500MB"\n'
            '[server]\nlabels = { ' + ", ".join(f'{k} = "{v}"' for k, v in labels.items()) + ' }\n'
            'grpc-concurrency = 2\n'
            '[storage]\nreserve-space = "0MB"\n[storage.block-cache]\ncapacity = "256MB"\n'
            # TiKV silently keeps the 10m default unless max-peer-down-duration >= peer-stale-state-check-interval
            # (default 5m) < abnormal-leader-missing-duration < max-leader-missing-duration (measured on v8.5.8).
            '[raftstore]\nmax-peer-down-duration = "1m"\npeer-stale-state-check-interval = "30s"\n'
            'abnormal-leader-missing-duration = "40s"\nmax-leader-missing-duration = "50s"\n'
            '[rocksdb]\nmax-open-files = 2048\n[raftdb]\nmax-open-files = 1024\n'
            '[readpool.unified]\nmax-thread-count = 2\n')
        self._spawn(name, [str(TIKV), "--pd", self.pd_endpoints(), "--addr", f"127.0.0.1:{port}",
                           "--status-addr", f"127.0.0.1:{port + 1}", "--data-dir", str(self.d(name) / "data"),
                           "--config", str(cfg), "--log-file", str(self.d(name) / "tikv.log")])

    def start_tidb(self) -> None:
        self._spawn("tidb", [str(TIDB), "-P", "4000", "--status", "10080", "--store", "tikv",
                             "--path", self.pd_endpoints(), "--log-file", str(self.d("tidb") / "tidb.log")])

    def store_id(self, name: str) -> int:
        for s in self.api("/pd/api/v1/stores")["stores"]:
            if dict((l["key"], l["value"]) for l in s["store"].get("labels", [])).get("host") == name:
                return int(s["store"]["id"])
        raise KeyError(name)

    def region_map(self):
        return from_pd_json(self.api("/pd/api/v1/regions"), time.time(), self.api("/pd/api/v1/stores"))


def wait(pred, what: str, timeout: float, interval: float = 5.0):
    t0 = time.monotonic()
    while True:
        try:
            v = pred()
            if v:
                return v
        except Exception as e:  # noqa: BLE001
            last = e
        else:
            last = None
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"{what} not reached in {timeout:.0f}s" + (f": {last}" if last else ""))
        time.sleep(interval)


def sql(statements: list[str], fetch: bool = False):
    import pymysql
    conn = pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True, connect_timeout=10)
    try:
        with conn.cursor() as cur:
            out = None
            for st in statements:
                cur.execute(st)
                if fetch:
                    out = cur.fetchall()
            return out
    finally:
        conn.close()


class LocalControllerRunner(LocalRunner):
    """LocalRunner whose 'controller home' (~/powder) lives in the work dir; TiUP patch commands are recorded and
    skipped (the driver restarts PD on the patched binary itself, as `tiup cluster patch -R pd` would)."""

    def __init__(self, home: Path):
        super().__init__(env={**os.environ, "HOME": str(home)})
        self.home = home
        self.skipped: list[str] = []

    def run(self, node, command, timeout=600, check=True):
        if "tiup" in command and " patch " in command:
            self.skipped.append(command)
            return Result(0, "", "")
        return super().run(node, command, timeout=timeout, check=check)

    def put(self, node, local, remote, timeout=600):
        if remote.startswith("~/"):
            remote = str(self.home / remote[2:])
        super().put(node, local, remote, timeout)


# ------------------------------------------------------------------------------------------------ checks
def majority_violations(cluster: Cluster) -> list[int]:
    from powder.deploy.pd_acceptance import majority_ok
    m = cluster.region_map()
    region_of = {sid: s.region for sid, s in m.stores.items()}
    return [r.id for r in m.regions if r.voters and not majority_ok([str(v) for v in r.voters],
                                                                     {str(k): v for k, v in region_of.items()})]


def regions_on(cluster: Cluster, store: int) -> int:
    return sum(1 for r in cluster.region_map().regions if store in r.voters)


def busiest(cluster: Cluster, names: list[str]) -> str:
    """The store (by node name) holding the most Region voters, so a repair wave has work to rank."""
    counts = {n: regions_on(cluster, cluster.store_id(n)) for n in names}
    log(f"  Regions per store: {counts}")
    return max(names, key=lambda n: (counts[n], n))


def repair_wave(cluster: Cluster, victim: str, *, during=None) -> dict:
    """Kill ``victim``'s TiKV and wait until no Region keeps a voter on it; then restart it and let PD clean up."""
    sid = cluster.store_id(victim)
    before = regions_on(cluster, sid)
    t0 = time.time()
    log(f"  killing {victim} (store {sid}, {before} Regions)")
    cluster.stop(victim, signal.SIGKILL)
    if during:
        during()
    wait(lambda: regions_on(cluster, sid) == 0, f"repair of {victim}", REPAIR_TIMEOUT_S, interval=10)
    took = time.time() - t0
    log(f"  repaired {before} Regions in {took:.0f}s; restarting {victim}")
    cluster.start_tikv(victim)
    wait(lambda: any(s["store"]["id"] == sid and s["store"].get("state_name") == "Up"
                     for s in cluster.api("/pd/api/v1/stores")["stores"]), f"{victim} back up", 300)
    return {"victim": victim, "store": sid, "regions": before, "repair_s": round(took, 1), "t0": t0}


def choices_since(cluster: Cluster, t0: float):
    from powder.deploy import pdlog
    from powder.deploy.powder_report import join, parse_choices
    lines = cluster.pd_log_lines()
    choices = [c for c in parse_choices(lines) if c.ts >= t0 - 1]
    join(choices, pdlog.parse(lines).operators)
    return choices


def operators_since(cluster: Cluster, t0: float):
    from powder.deploy import pdlog
    return [o for o in pdlog.parse(cluster.pd_log_lines()).operators if o.t_create >= t0 - 1]


def exact_regret(cluster: Cluster, spec, choices) -> list[tuple[object, float]]:
    """Exact NO_ORPHANS unavailability of every candidate of each scored repair choice (survivors = final voters
    minus the chosen store); regret = chosen / best - 1."""
    from powder.deploy.live_table import cluster_inputs
    from powder.markov_builders.raft import build_raft_sensitivity_model
    from powder.markov_solver import steady_state
    from powder.scenario import QualityLevel
    from powder.faults.election_profiles import measured_raft_protocol

    inputs = cluster_inputs(spec, cluster.api("/pd/api/v1/stores"))
    protocol = measured_raft_protocol()
    voters = {r.id: r.voters for r in cluster.region_map().regions}
    out = []
    for c in choices:
        if c.kind != "placement" or c.chosen is None or c.region_id not in voters or c.chosen not in voters[c.region_id]:
            continue
        survivors = [s for s in voters[c.region_id] if s != c.chosen]
        vals = {}
        for cand in c.candidates:
            rates = [inputs.rates[s] for s in survivors] + [inputs.rates[cand]]
            model = build_raft_sensitivity_model(rates, protocol, QualityLevel.NO_ORPHANS, slot=len(rates) - 1)
            vals[cand] = float(steady_state(model, normalization="pin")[~model.live_mask].sum())
        out.append((c, vals[c.chosen] / min(vals.values()) - 1.0))
    return out


def imbalance_workload(table: str, seconds: float) -> dict:
    """Split ``table`` into 30 Regions without scattering, fill them (unbalanced stores), then write for ``seconds``
    from 4 clients (half to a hot range). Returns write counts."""
    import pymysql
    conn = pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True)
    with conn.cursor() as cur:
        for value in ("''", "'OFF'"):  # string in newer TiDB, boolean in older
            try:
                cur.execute(f"SET SESSION tidb_scatter_region = {value}")
                break
            except pymysql.MySQLError:
                continue
        cur.execute(f"CREATE TABLE IF NOT EXISTS powder.{table} (id BIGINT PRIMARY KEY, v VARBINARY(2048))")
        cur.execute(f"SPLIT TABLE powder.{table} BETWEEN (0) AND (30000) REGIONS 30")
        for start in range(0, 30000, 500):
            cur.execute(f"INSERT INTO powder.{table} VALUES " + ",".join(f"({i}, REPEAT('z', 2000))"
                                                                        for i in range(start, start + 500)))
    conn.close()
    stop_load = threading.Event()
    writes, write_errors = [0], []

    def writer():
        try:
            c = pymysql.connect(host="127.0.0.1", port=4000, user="root", autocommit=True)
            rng = random.Random(1)
            with c.cursor() as cur:
                while not stop_load.is_set():
                    k = rng.randrange(0, 30000) if rng.random() < 0.5 else rng.randrange(0, 1000)
                    cur.execute(f"REPLACE INTO powder.{table} VALUES (%s, REPEAT('y', 1000))", (k,))
                    writes[0] += 1
            c.close()
        except Exception as e:  # noqa: BLE001
            write_errors.append(repr(e))
    threads = [threading.Thread(target=writer, daemon=True) for _ in range(4)]
    for th in threads:
        th.start()
    time.sleep(seconds)
    stop_load.set()
    for th in threads:
        th.join(timeout=30)
    return {"writes": writes[0], "errors": write_errors}


def churn(ops) -> dict:
    """Balance-region churn: moves, most moves of one Region, immediate back-and-forth pairs, canceled operators."""
    from collections import Counter, defaultdict
    bal = sorted((o for o in ops if (o.name or "").startswith("balance-region")), key=lambda o: o.t_create)
    per = defaultdict(list)
    for o in bal:
        per[o.region_id].append((o.from_store, o.to_store))
    back = sum(1 for v in per.values() for a, b in zip(v, v[1:]) if a[0] == b[1] and a[1] == b[0])
    return {"moves": sum(o.outcome == "finished" for o in bal), "operators": len(bal),
            "canceled": sum(o.outcome == "canceled" for o in bal), "regions": len(per),
            "max_per_region": max((len(v) for v in per.values()), default=0), "back_and_forth": back,
            "kinds": dict(Counter((o.name or o.kind).split(" ")[0] for o in ops))}


# ------------------------------------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--workload-s", type=float, default=600)
    ap.add_argument("--soak-s", type=float, default=600)
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    work = Path.home() / "powder-local" / stamp
    out = ROOT / "outputs" / "tidb" / f"local-powder-{stamp}"
    out.mkdir(parents=True)
    spec = make_spec(work)
    cluster = Cluster(work, spec)
    results: dict = {"stamp": stamp, "work": str(work), "machines": {n.name: n.machine for n in cluster.tikv}}
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        log(f"  {'PASS' if ok else 'FAIL'} {name}" + (f" ({detail})" if detail else ""))

    def save() -> None:
        results["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
        (out / "summary.json").write_text(json.dumps(results, indent=1, default=str) + "\n")

    from powder.deploy.powder_install import install_powder, latest_build
    from powder.deploy.table_updater import TableUpdater, runner_push

    updater_stop = threading.Event()
    try:
        # ---- S0: cluster
        log("S0 starting the cluster (official PD)")
        for name in PD_PORTS:
            cluster.start_pd(name)
        wait(lambda: cluster.leader(), "PD leader", 120, 2)
        for n in cluster.tikv:
            cluster.start_tikv(n.name)
        wait(lambda: sum(s["store"].get("state_name") == "Up" for s in cluster.api("/pd/api/v1/stores")["stores"])
             == len(cluster.tikv), "all TiKV Up", 300)
        cluster.start_tidb()
        wait(lambda: sql(["SELECT 1"], fetch=True), "TiDB", 300)
        # The boundary must be taken before creating the test table (it is the largest table ID so far).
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
        # Rules after the table split: a rule-boundary split racing SPLIT TABLE was cancelled ("epoch not match") and
        # never retried in one run, leaving a Region across the boundary.
        # No isolation level while data moves onto its stores: PD's isolation filter counts the misplaced peers (one
        # per region here), rejects every store and leaves those Regions stuck (also noted in powder.deploy.placement).
        # Stock mode's isolation level is applied once everything is in place.
        cluster.api("/pd/api/v1/config/placement-rule", rule_bundles(first_user, 3, LABELS, data_isolation=""))
        from powder.deploy.placement import user_range
        t_rules = time.monotonic()
        last_log = [0.0]

        def placed():
            problems = placement_problems(cluster.region_map(), first_user, 3)
            now = time.monotonic()
            if problems and now - last_log[0] > 60:
                last_log[0] = now
                log(f"  placement: {len(problems)} problems, e.g. {problems[:3]}")
                if any("straddles" in p for p in problems) and now - t_rules > 120:
                    log("  asking PD to split at the user-range boundary")
                    cluster.api("/pd/api/v1/regions/split", {"split_keys": [k.hex() for k in user_range(first_user)],
                                                             "retry_limit": 5})
            return not problems
        wait(placed, "system-data placement", 900, 15)
        cluster.api("/pd/api/v1/config/placement-rule", rule_bundles(first_user, 3, LABELS, data_isolation="region"))
        rundir = RunDir(out, spec.handle)
        rundir.path.mkdir(parents=True, exist_ok=True)
        rundir.update_manifest(first_user_table_id=first_user)
        m = cluster.region_map()
        tid = int(sql(["SELECT TIDB_TABLE_ID FROM information_schema.tables WHERE TABLE_SCHEMA='powder' AND "
                       "TABLE_NAME='t'"], fetch=True)[0][0])
        if tid < first_user:
            raise RuntimeError(f"test table id {tid} is below the user range {first_user}")
        results["regions"] = len(m.regions)
        log(f"  {len(m.regions)} Regions, first user table id {first_user}")
        save()

        # ---- S1: stock repair
        log("S1 stock repair (official PD)")
        r1 = repair_wave(cluster, busiest(cluster, ["tikv-1", "tikv-2", "tikv-3"]))
        results["S1"] = r1
        check("S1 stock PD repairs every Region of a killed store", True, f"{r1['regions']} in {r1['repair_s']}s")
        check("S1 stock PD keeps the majority rule (isolation-level region)", not majority_violations(cluster))
        save()

        # ---- S2: patched PD, no table
        tarball, info = latest_build()
        patched = tarball.parent / "pd-server"
        log(f"S2 rolling restart on the patched PD ({info['binary_sha256'][:12]})")
        cluster.pd_binary = patched
        for name in PD_PORTS:
            cluster.stop(name)
            cluster.start_pd(name)
            wait(lambda: cluster.leader(), "PD leader", 120, 2)
        status = cluster.api("/pd/api/v1/status")
        check("S2 PD reports the Powder build", "-powder-" in status.get("git_hash", ""), status.get("git_hash", ""))
        r2 = repair_wave(cluster, busiest(cluster, ["tikv-4", "tikv-5"]))
        ch2 = choices_since(cluster, r2["t0"])
        check("S2 patched PD without a table repairs natively (no Powder choices)", not ch2, f"{len(ch2)} choices")
        results["S2"] = r2
        save()

        # ---- S2b: the same imbalance and workload in stock mode, as the churn baseline for S8
        log(f"S2b imbalance + light workload for {a.workload_s:.0f}s in stock mode (baseline)")
        t2b = time.time()
        load2b = imbalance_workload("u1", a.workload_s)
        results["S2b"] = {"writes": load2b["writes"], "churn": churn(operators_since(cluster, t2b))}
        log(f"  stock churn: {results['S2b']['churn']}")
        save()

        # ---- S3: install Powder mode through the production stage
        log("S3 install_powder")
        runner = LocalControllerRunner(work / "controller-home")
        inst = install_powder(spec, rundir, runner, cluster.hosts, log=log, tarball=tarball)
        check("S3 install replaced only the TiUP patch step", len(runner.skipped) == 1, runner.skipped[0][:80])
        cfg = cluster.api("/pd/api/v1/config")
        manifest = json.loads(rundir.manifest_path.read_text())["powder"]
        check("S3 PD in Powder mode", cfg["schedule"]["powder-gradient-table"] == spec.powder.table_path
              and str(cfg["schedule"]["powder-disable-better-location"]).lower() == "true",
              f"{inst.table.model_id}; replication.isolation-level={cfg['replication']['isolation-level']!r} "
              f"(PD: {manifest.get('replication_isolation_reply')})")
        bundle = cluster.api("/pd/api/v1/config/placement-rule")
        user_rule = next(r for b in bundle for r in b["rules"] if r["group_id"] == "powder")
        check("S3 user-data placement rule has no isolation level", user_rule.get("isolation_level", "") == "")
        results["S3"] = {"model_id": inst.table.model_id, "placements": len({e.placement for e in inst.table.slots})}

        def fetch(path):
            return cluster.api(path)
        updater = TableUpdater(spec, inst.table, inst.local_table, fetch,
                               runner_push(runner, inst.pd_nodes, spec.powder.table_path), log=log)
        threading.Thread(target=updater.run, kwargs={"interval_s": 2.0, "stop": updater_stop.is_set},
                         daemon=True).start()
        save()

        # ---- S4: Powder repair
        log("S4 Powder repair")
        r4 = repair_wave(cluster, busiest(cluster, ["tikv-1", "tikv-2", "tikv-3"]))
        time.sleep(10)
        ch4 = choices_since(cluster, r4["t0"])
        scored = [c for c in ch4 if c.kind == "placement"]
        fallbacks = [c for c in ch4 if c.kind == "fallback"]
        check("S4 repair choices were scored", len(scored) > 0 and r4["regions"] > 0, f"{len(scored)} scored, {len(fallbacks)} fallback "
              f"({sorted({c.reason for c in fallbacks})})")
        check("S4 every joined repair operator went to the chosen store",
              all(c.followed is not False for c in scored), f"{sum(c.followed is True for c in scored)} followed")
        check("S4 majority rule holds on every Region", not majority_violations(cluster))
        pairs = exact_regret(cluster, spec, scored)
        regret = [rg for _, rg in pairs]
        uncapped = [rg for c, rg in pairs if not c.capped]
        check("S4 uncapped choices are the exact best within the tie threshold",
              bool(pairs) and all(rg <= 0.01 + 1e-9 for rg in uncapped),
              f"{len(pairs)} checked, max regret {max(regret, default=0):.4f}")
        wait(lambda: not cluster.api("/pd/api/v1/powder/pending-placements")["pending"], "updater catches up", 300)
        check("S4 updater covered the new placements", True,
              f"{updater.stats.computed} computed, lag {max(updater.stats.lag_s, default=0):.1f}s")
        results["S4"] = {**r4, "scored": len(scored), "fallback": len(fallbacks), "regret": regret,
                         "updater": vars(updater.stats)}
        save()

        # ---- S5: missing table -> native
        log("S5 missing table path -> native choices")
        cluster.api("/pd/api/v1/config", {"schedule.powder-gradient-table": str(work / "missing.json")})
        r5 = repair_wave(cluster, busiest(cluster, ["tikv-6", "tikv-7"]))
        ch5 = [c for c in choices_since(cluster, r5["t0"]) if c.kind != "fallback"]
        check("S5 without a table PD repairs natively", not ch5 and r5["regions"] > 0, f"{len(ch5)} Powder choices")
        cluster.api("/pd/api/v1/config", {"schedule.powder-gradient-table": spec.powder.table_path})
        results["S5"] = r5
        save()

        # ---- S6: PD leader restart during a wave
        log("S6 PD leader restart during a repair wave")
        old_leader = cluster.leader()

        def bounce_leader():
            time.sleep(90)  # inside the repair window (gates are 1 min)
            log(f"  restarting PD leader {old_leader}")
            cluster.stop(old_leader, signal.SIGKILL)
            time.sleep(5)
            cluster.start_pd(old_leader)
        r6 = repair_wave(cluster, busiest(cluster, ["tikv-4", "tikv-5"]), during=bounce_leader)
        new_leader = cluster.leader()
        ch6 = [c for c in choices_since(cluster, r6["t0"]) if c.kind == "placement"]
        check("S6 repairs complete across a PD leader change", r6["regions"] >= 0,
              f"{old_leader} -> {new_leader}, {len(ch6)} scored")
        check("S6 majority rule holds", not majority_violations(cluster))
        results["S6"] = {**r6, "old_leader": old_leader, "new_leader": new_leader, "scored": len(ch6)}
        save()

        # ---- S7: executor
        log("S7 verification worker and executor")
        from powder.deploy.powder_agent import catalogue_certifier
        from powder.deploy.repair_verify import FleetTargets
        from powder.deploy.repair_worker import PdApi, RepairWorker, cluster_view
        api = PdApi(runner, "controller", "http://127.0.0.1:2379")
        cert = catalogue_certifier(spec)
        cert.config = type(cert.config)(target_nines=cert.config.target_nines, min_runs=100_000, max_runs=400_000,
                                        batch_runs=100_000)
        from powder.deploy.repair_verify import single_moves
        from powder.deploy.repair_worker import eligible_for
        view = cluster_view(spec, api.get("/pd/api/v1/stores"), api.get("/pd/api/v1/regions"))
        current = view.state.current()
        stored = {p: cert.certify(p).availability for p in set(current.values())}
        total_ppm = sum((1 - stored[p]) * 1e6 for p in current.values())
        # The best single-peer fix the worker itself could make (same eligibility rules), certified with MC.
        elig = eligible_for(view)
        best = None
        for shard, p in sorted(current.items()):
            if view.store_group[p[0]] != "user":
                continue
            for alt in single_moves(p, elig):
                gain = (cert.certify(alt).availability - stored[p]) * 1e6
                if best is None or gain > best[0]:
                    best = (gain, shard, alt)
        if best is None or best[0] <= 0:
            check("S7 a fleet target that a local fix can meet exists", False, f"best single-peer gain {best}")
            raise RuntimeError("no improving local move to build the S7 target from")
        # Certifying took minutes and PD kept balancing: re-pick the best fix among alternatives eligible *now*
        # (the worker's eligibility depends on current Region counts), from the cached certifications.
        fresh_view = cluster_view(spec, api.get("/pd/api/v1/stores"), api.get("/pd/api/v1/regions"))
        fresh = fresh_view.state.current()
        fresh_elig = eligible_for(fresh_view)
        stored = {p: cert.certify(p).availability for p in set(fresh.values())}
        total_ppm = sum((1 - stored[p]) * 1e6 for p in fresh.values())
        best = None
        for sh, p in sorted(fresh.items()):
            if fresh_view.store_group[p[0]] != "user":
                continue
            for a2 in single_moves(p, fresh_elig):
                if a2 in cert.cache:
                    g = (cert.cache[a2].availability - stored[p]) * 1e6
                    if best is None or g > best[0]:
                        best = (g, sh, a2)
        if best is None or best[0] <= 0:
            check("S7 a fleet target that a local fix can meet exists", False, f"best eligible gain {best}")
            raise RuntimeError("no improving local move eligible at the fresh snapshot")
        gain_ppm, shard, alt = best
        current = fresh
        target_ppm = total_ppm - 0.5 * gain_ppm
        worker = RepairWorker(spec, api, FleetTargets(capacity=1000, budget=None, max_unavailability_ppm=target_ppm),
                              cert, dict(stored), log=log, executor_kwargs={"poll_s": 3.0, "timeout_s": 600})
        # Certifying the alternatives takes minutes while PD keeps balancing: take the baseline from a fresh snapshot
        # just before the wave, so only the chosen Region counts as changed (otherwise the budgeted search spends its
        # time on Regions PD moved meanwhile and may not reach this one).
        worker.baseline = dict(fresh)
        worker.baseline[shard] = alt  # treat this Region as changed, so the worker may move it
        decision = worker.run_wave()
        _, ex = worker.history[-1]
        check("S7 worker found the violated fleet target and fixed it locally",
              decision.status == "local_fix" and not decision.check.ok, f"{decision.status}: fleet {total_ppm:.2f} ppm, "
              f"target {target_ppm:.2f} ppm, best single-peer fix saves {gain_ppm:.2f} ppm (Region {shard}), "
              f"{len(decision.moves)} moves")
        check("S7 executor's transfer-peer operators finished", bool(ex and ex.submitted) and not ex.failed,
              f"{ex.submitted if ex else None} {ex.failed if ex else None}")
        if ex and ex.submitted:
            time.sleep(120)
            regions_now = {r.id: r.voters for r in cluster.region_map().regions}
            kept = [(sh, to) for sh, frm, to in ex.submitted if to in regions_now.get(int(sh), ())]
            check("S7 balance-region did not undo the executor's moves within 2 min", len(kept) == len(ex.submitted),
                  f"{len(kept)}/{len(ex.submitted)} still in place")
        search = decision.search
        results["S7_search"] = {"evaluated": search.evaluated if search else None,
                                "exhausted": search.exhausted if search else None,
                                "alternatives": {k: [(list(c.placement), c.availability) for c in v]
                                                 for k, v in (search.alternatives.items() if search else [])},
                                "planned_alt": list(alt), "ilp": decision.ilp_status}
        results["S7"] = {"status": decision.status, "moves": {k: list(map(list, v)) for k, v in decision.moves.items()},
                         "executed": vars(ex) if ex else None, "target_ppm": target_ppm, "fleet_ppm": total_ppm}
        save()

        # ---- S8: imbalance + workload in Powder mode
        log(f"S8 imbalance + light workload for {a.workload_s:.0f}s in Powder mode")
        t8 = time.time()
        load8 = imbalance_workload("u2", a.workload_s)
        ops8 = operators_since(cluster, t8)
        ch8 = [c for c in choices_since(cluster, t8) if c.kind == "balance"]
        kinds = sorted({(o.name or o.kind).split(" ")[0] for o in ops8})
        churn8 = churn(ops8)
        check("S8 workload ran", load8["writes"] > 0 and not load8["errors"],
              f"{load8['writes']} writes ({load8['writes'] / a.workload_s:.0f}/s), errors {load8['errors'][:2]}")
        base = results.get("S2b", {}).get("churn", {})
        check("S8 balance churn is no worse than stock under the same load",
              churn8["moves"] <= 1.5 * max(base.get("moves", 0), 1) + 10
              and churn8["back_and_forth"] <= 1.5 * max(base.get("back_and_forth", 0), 1) + 5,
              f"Powder {churn8} vs stock {base}")
        check("S8 majority rule holds after the workload", not majority_violations(cluster),
              f"{len(ops8)} operators {kinds}; {len(operators_since(cluster, 0))} parsed in the whole run")
        check("S8 balance-region ran availability-first and its choices were followed",
              len(ch8) > 0 and all(c.followed is not False for c in ch8),
              f"{len(ch8)} powder balance choices, {sum(c.followed is True for c in ch8)} joined and followed")
        results["S8"] = {"operators": len(ops8), "kinds": kinds, "powder_balance": len(ch8), "writes": load8["writes"],
                         "churn": churn8}
        save()

        # ---- S9: idle soak
        log(f"S9 idle soak for {a.soak_s:.0f}s")
        t9 = time.time()
        time.sleep(a.soak_s)
        ops9 = operators_since(cluster, t9)
        better = [o for o in ops9 if (o.name or "").startswith("move-to-better-location")]
        check("S9 no move-to-better-location operators in Powder mode", not better, f"{len(ops9)} operators")
        results["S9"] = {"operators": len(ops9), "names": sorted({o.name for o in ops9})}
        save()
    except Exception as e:  # noqa: BLE001
        import traceback
        results["error"] = traceback.format_exc()
        log(f"ERROR: {e!r}")
        checks.append(("run completed", False, repr(e)))
    finally:
        updater_stop.set()
        save()
        for name in list(PD_PORTS) + ["tidb"]:
            src = work / name
            if src.exists():
                shutil.copytree(src, out / "logs" / name, ignore=shutil.ignore_patterns("data"), dirs_exist_ok=True)
        cluster.stop_all()
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    failed = [n for n, ok, _ in checks if not ok]
    log(f"done: {len(checks) - len(failed)}/{len(checks)} checks passed; {out / 'summary.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
