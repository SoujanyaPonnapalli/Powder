#!/usr/bin/env python3
"""Run/resume one bounded cohort on its private controller; never creates AWS VMs."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from powder.deploy.election_trial import ElectionTrial, Node, TrialConfig, http_json


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def admin(method, url, body=None, timeout=3):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
        return json.load(response)


def write_body(config, node, value, timeout_ms=300):
    return {"addr": node.addr, "region_id": config.region_id, "conf_ver": config.conf_ver,
            "version": config.version, "peer_id": node.peer_id, "store_id": node.store_id,
            "key": config.probe_key, "value": value, "timeout_ms": timeout_ms}


def discover(cfg, output, timeout=180):
    """Resolve bootstrap metadata, then validate the probe's actual key range."""
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        health = {}
        for node in cfg["nodes"]:
            try:
                health[node["name"]] = http_json("GET", node["agent_url"] + "/health",
                    headers={"Authorization": "Bearer " + cfg["token"]}, timeout=2)
            except HTTPError as e:
                try:
                    health[node["name"]] = json.loads(e.read())
                except Exception:
                    health[node["name"]] = {"error": "HTTP" + str(e.code)}
            except Exception as e:
                health[node["name"]] = {"error": type(e).__name__}
        (output / "bootstrap-health.json").write_text(json.dumps(health, indent=2) + "\n")
        if any(h.get("process_alive") is False or h.get("trace_directory_exists") is False for h in health.values()):
            raise RuntimeError("voter process or trace directory disappeared during startup; see bootstrap-health.json")
        stores = admin("GET", cfg["pd_url"] + "/pd/api/v1/stores")
        by_addr = {s["store"]["address"]: s["store"] for s in stores.get("stores", [])}
        doc = admin("GET", cfg["pd_url"] + "/pd/api/v1/regions")
        regions = doc.get("regions", [])
        (output / "bootstrap-stores.json").write_text(json.dumps(stores, indent=2) + "\n")
        (output / "bootstrap-regions.json").write_text(json.dumps(doc, indent=2) + "\n")
        if (len(by_addr) == cfg["rf"] and regions and all(
            len(r.get("peers", [])) == cfg["rf"] and r.get("leader")
            and not r.get("pending_peers") and not r.get("down_peers")
            and all(p.get("role_name") == "Voter" for p in r["peers"]) for r in regions)):
            for region in regions:
                leader, epoch = region["leader"], region["epoch"]
                addr = next((addr for addr, s in by_addr.items() if s["id"] == leader["store_id"]), None)
                body = {"addr": addr, "region_id": region["id"], "conf_ver": epoch["conf_ver"],
                        "version": epoch["version"], "peer_id": leader["id"], "store_id": leader["store_id"],
                        "key": cfg["probe_key"], "value": "bootstrap", "timeout_ms": 1000}
                result = http_json("POST", cfg["gateway_url"] + "/write", body=body, timeout=2)
                if result.get("ok"):
                    record = {"region": region, "stores": by_addr, "bootstrap_regions": len(regions)}
                    (output / "target-region.json").write_text(json.dumps(record, indent=2) + "\n")
                    return record
        time.sleep(.2)
    raise RuntimeError("bootstrap did not reach fully caught-up voter membership")


class Workload:
    """One small request every 100 ms; explicit attempts, no hidden retries."""
    def __init__(self, config, node, output):
        self.config, self.node, self.output = config, node, output
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.active = threading.Lock()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def run(self):
        with (self.output / "workload.jsonl").open("a") as f:
            while not self.stop.is_set():
                start = time.monotonic()
                if not self.paused.is_set():
                    with self.active:
                        if not self.paused.is_set():
                            node = self.node
                            stamp = time.time_ns()
                            try:
                                r = http_json("POST", self.config.gateway_url + "/write",
                                              body=write_body(self.config, node, "keep-active", 200), timeout=.5)
                                row = {"wall_ns": stamp, "peer_id": node.peer_id, "ok": r.get("ok"),
                                       "error_kind": r.get("error_kind"), "elapsed_ns": r.get("elapsed_ns")}
                            except Exception as e:
                                row = {"wall_ns": stamp, "peer_id": node.peer_id, "ok": False,
                                       "error_kind": type(e).__name__}
                            f.write(json.dumps(row) + "\n")
                self.stop.wait(max(0, .1 - (time.monotonic() - start)))

    def pause(self):
        self.paused.set()
        with self.active:
            pass  # In-flight request completed or hit its bounded deadline.

    def resume(self):
        self.paused.clear()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("workload did not stop")


def inspect(config, node):
    r = http_json("POST", config.gateway_url + "/inspect",
                  body={"addr": node.addr, "region_id": config.region_id, "timeout_ms": 500}, timeout=1)
    if not r.get("ok"):
        raise RuntimeError("per-voter Region inspection failed")
    return r


# Reset gate, not the measured endpoint. After a heal, the new leader's gRPC channel to the
# former leader can still hit TCP_USER_TIMEOUT and then wait out reconnect backoff (~5 s observed
# on 2026-11-26). Full catch-up is still required; only the wait before declaring failure is longer.
CATCH_UP_TIMEOUT_S = 30


def fence_and_settle(trial, workload, pool, timeout=CATCH_UP_TIMEOUT_S):
    """Pause writes, commit a fence, and require every voter to apply it."""
    workload.pause()
    try:
        trial.poll_captures()
        event = trial.latest_leader()
        if event is None:
            raise RuntimeError("no source-timed leader")
        node = trial.nodes[event.peer_id]
        r = http_json("POST", trial.config.gateway_url + "/write",
                      body=write_body(trial.config, node, "settle-fence", 500), timeout=1)
        if not r.get("ok"):
            raise RuntimeError("settle fence was not acknowledged")
        leader_info = inspect(trial.config, node)
        goal = leader_info["applied_index"]
        until = time.monotonic() + timeout
        while True:
            states = list(pool.map(lambda n: inspect(trial.config, n), trial.config.nodes))
            if all(s["term"] == event.term and s["applied_index"] >= goal for s in states):
                break
            if time.monotonic() >= until:
                raise RuntimeError("former leader/peer has not caught up")
            time.sleep(.05)
        while admin("GET", trial.config.pd_url + "/pd/api/v1/operators"):
            if time.monotonic() >= until:
                raise RuntimeError("pending membership/scheduling operator")
            time.sleep(.05)
        return event
    finally:
        workload.resume()


def prepare_leader(trial, workload, desired, pool, rng):
    trial.poll_captures()
    event = trial.latest_leader()
    if event is None:
        raise RuntimeError("missing initial leader capture")
    if event.peer_id != desired.peer_id:
        admin("POST", trial.config.pd_url + "/pd/api/v1/operators",
              {"name": "transfer-leader", "region_id": trial.config.region_id, "to_store_id": desired.store_id})
        until = time.monotonic() + 5
        while True:
            trial.poll_captures()
            event = trial.latest_leader()
            if event and event.peer_id == desired.peer_id:
                break
            if time.monotonic() >= until:
                raise RuntimeError("between-trial leader transfer failed")
            time.sleep(.05)
    workload.node = desired
    fence_and_settle(trial, workload, pool)
    # Five heartbeat periods plus seeded phase jitter, with active writes running.
    time.sleep(1.0 + rng.uniform(0, .2))
    trial.poll_captures()
    latest = trial.latest_leader()
    if latest.peer_id != desired.peer_id or latest.term != event.term:
        raise RuntimeError("leadership changed during the quiet gate")


def schedule(nodes, seed, count=3000):
    rng, out = random.Random(seed), []
    while len(out) < count:
        batch = list(nodes)
        rng.shuffle(batch)
        out.extend(batch)
    return out[:count]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--target", type=int)
    ap.add_argument("--prepare-only", action="store_true", help="verify stock startup/clock/catch-up, no isolation")
    a = ap.parse_args(argv)
    if not a.prepare_only and (a.target is None or not 0 < a.target <= 3000):
        ap.error("target must be in 1..3000")
    cfg = json.loads(a.config.read_text())
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    public = {k: v for k, v in cfg.items() if k != "token"}
    public_hash = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    public["configuration_sha256"] = public_hash
    manifest = output / "controller-manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != public:
        raise RuntimeError("cannot resume a different configuration")
    manifest.write_text(json.dumps(public, indent=2) + "\n")
    path = output / "trials.jsonl"
    prior = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    if any(r.get("status") != "ok" for r in prior):
        raise RuntimeError("prior invalid/censored attempt: do not silently discard or retry")
    cycles_path = output / "cycle-times.jsonl"
    cycles = [json.loads(s) for s in cycles_path.read_text().splitlines()] if cycles_path.exists() else []
    if len(cycles) != len(prior):
        raise RuntimeError("an earlier trial did not complete its reset gate; do not silently resume")
    target_path = output / "target-region.json"
    target = json.loads(target_path.read_text()) if target_path.exists() else discover(cfg, output)
    region, stores = target["region"], target["stores"]
    peers = {p["store_id"]: p for p in region["peers"]}
    nodes = []
    for row in cfg["nodes"]:
        store_id = stores[row["addr"]]["id"]
        nodes.append(Node(row["name"], store_id, peers[store_id]["id"], row["addr"], row["agent_url"], row["region"]))
    tc = TrialConfig(region["id"], region["epoch"]["conf_ver"], region["epoch"]["version"], tuple(nodes),
                     cfg["pd_url"], cfg["gateway_url"], cfg["probe_key"])
    # Older controller configs predate the field; they used the legacy observer.
    trial = ElectionTrial(tc, token=cfg["token"], workers=len(nodes),
                          observer_mode=cfg.get("observer_mode", "legacy"))
    pool = concurrent.futures.ThreadPoolExecutor(len(nodes))
    workload = None
    try:
        ready_until = time.monotonic() + 180
        while True:
            try:
                trial._health({})
                trial.snapshot_clocks()
                break
            except Exception:
                if time.monotonic() >= ready_until:
                    raise RuntimeError("agents/clocks did not pass readiness before any isolation")
                time.sleep(.5)
        trial.poll_captures()
        leader = trial.latest_leader()
        if leader is None:
            raise RuntimeError("no startup capture; was the file hook enabled?")
        workload = Workload(tc, trial.nodes[leader.peer_id], output)
        workload.start()
        if a.prepare_only:
            event = fence_and_settle(trial, workload, pool)
            ready = {"rf": cfg["rf"], "voters": len(nodes), "source_leader": event.as_dict(),
                     "clocks": trial.snapshot_clocks(), "status": "ready_no_faults"}
            (output / "startup-ready.json").write_text(json.dumps(ready, indent=2) + "\n")
            print(json.dumps({"rf": cfg["rf"], "status": "ready_no_faults"}), flush=True)
            return 0
        targets = schedule(nodes, cfg["seed"], 3000)
        rng = random.Random(cfg["seed"] + len(prior))
        with path.open("a") as f, (output / "attempts.jsonl").open("a") as attempts, cycles_path.open("a") as cycle_file:
            for i in range(len(prior), a.target):
                if (output / "stop").exists() or time.time_ns() + 30_000_000_000 >= cfg["deadline_wall_ns"]:
                    raise RuntimeError("stop request or remaining-time budget reached")
                cycle_started = time.monotonic()
                prepare_leader(trial, workload, targets[i], pool, rng)
                trial_id = f"rf{cfg['rf']}-{i:05d}"
                attempts.write(json.dumps({"event": "attempt_start", "trial_id": trial_id,
                                           "wall_ns": time.time_ns()}) + "\n")
                attempts.flush()
                record = trial.run_trial(trial_id, timeout_s=12)
                record.update(rf=cfg["rf"], index=i, configuration_sha256=public_hash)
                f.write(json.dumps(record, allow_nan=False) + "\n")
                f.flush()
                if record["status"] != "ok":
                    raise RuntimeError(f"trial {trial_id} failed validity: {record.get('reason')}")
                workload.node = trial.nodes[record["source_event"]["peer_id"]]
                settle_started = time.monotonic()
                fence_and_settle(trial, workload, pool)
                cycle = {"trial_id": trial_id, "cycle_s": time.monotonic() - cycle_started,
                         "post_settle_s": time.monotonic() - settle_started}
                cycles.append(cycle)
                cycle_file.write(json.dumps(cycle) + "\n")
                cycle_file.flush()
                if (i + 1) % 10 == 0 or i + 1 == a.target:
                    progress = {"rf": cfg["rf"], "completed": i + 1, "target": a.target,
                                "last_election_s": record["election_s"], "wall_ns": time.time_ns(),
                                "mean_cycle_s": sum(x["cycle_s"] for x in cycles) / len(cycles)}
                    checkpoint = output / "progress.tmp"
                    checkpoint.write_text(json.dumps(progress) + "\n")
                    checkpoint.replace(output / "progress.json")
                    print(json.dumps(progress), flush=True)
    finally:
        if workload:
            workload.close()
        trial.close()
        pool.shutdown(wait=True, cancel_futures=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
