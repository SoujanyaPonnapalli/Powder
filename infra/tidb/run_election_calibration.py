#!/usr/bin/env python3
"""Billable, bounded KV-only election calibration. Requires explicit --yes.

Reuses scoped infra creation/teardown, not the SQL/TiUP experiment pipeline.
The pilot and full cohorts run in parallel on distinct voter/controller hosts.
"""
from __future__ import annotations
import argparse
import concurrent.futures as futures
import datetime as dt
import hashlib
import ipaddress
import json
import secrets
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from powder.deploy import aws, aws_net, aws_nodes, election_fleet as F, teardown
from powder.deploy.netplan import plan_network
from powder.deploy.remote import SshRunner, wait_for
from powder.deploy.state import RunState, utcnow

ROOT = Path(__file__).resolve().parents[2]
CONTROLLER_PATHS = ["infra/tidb/election_controller.py", "powder/__init__.py", "powder/deploy/__init__.py",
                    "powder/deploy/election_timing.py", "powder/deploy/election_trial.py"]
REMOTE = "/home/ubuntu/election"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put_text(runner, node, text, remote, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(text)
    local.chmod(0o600)
    runner.put(node, local, remote)


def command(runner, node, script, timeout=120):
    # shlex.quote protects a generated whole script; no arbitrary data commands.
    return runner.run(node, "bash -se -c " + shlex.quote(script), timeout=timeout)


def service(runner, node, name, content, local):
    put_text(runner, node, content, f"{REMOTE}/code/{name}.service", local)
    command(runner, node, f"sudo cp {REMOTE}/code/{name}.service /etc/systemd/system/{name}.service\n"
            f"sudo systemctl daemon-reload\nsudo systemctl start {name}.service", timeout=60)


def runner_for(state, rf):
    hosts = {name: (rec.private_ip, rec.public_ip) for name, rec in state.instances.items()}
    return SshRunner(Path(state.key_path), hosts, controller=f"rf{rf}-ctl")


def validate_build(build):
    cleanup = json.loads((build / "cleanup-verification.json").read_text())
    if cleanup.get("verified") is not True or cleanup.get("instance", {}).get("State") != "terminated":
        raise ValueError("builder must be independently verified torn down before the fleet starts")
    binary = build / "tikv-server"
    meta = json.loads((build / "source.json").read_text())
    if meta["patch_sha256"] != sha(ROOT / "infra/tidb/patches/raft-election-file-timing.patch"):
        raise ValueError("build uses a different timing patch")
    expected = (build / "checksums.txt").read_text().split()[0]
    if sha(binary) != expected or "8.5.8" not in (build / "version.txt").read_text():
        raise ValueError("build artifact checksum/version mismatch")
    if "POWDER_ELECTION_TRACE_DIR".encode() not in binary.read_bytes():
        raise ValueError("binary does not contain the enabled timing hook")
    return {**meta, "binary_sha256": expected, "build_dir": str(build)}


def live_preflight(ctx, plans):
    azs = {}
    for region in F.REGIONS:
        azs[region] = aws_nodes.choose_azs(ctx, region, plans)
        quota = ctx.clients.get("service-quotas", region).get_service_quota(
            ServiceCode="ec2", QuotaCode=aws.EC2_STANDARD_VCPU_QUOTA[1])["Quota"]["Value"]
        count = sum(n.region == region and n.name not in ctx.state.instances for n in plans) * 8
        used = 0
        for row in ctx.clients.ec2(region).describe_instances(Filters=[{
            "Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}])["Reservations"]:
            for inst in row["Instances"]:
                vcpu = inst.get("CpuOptions", {}).get("CoreCount", 0) * inst.get("CpuOptions", {}).get("ThreadsPerCore", 1)
                used += vcpu
        if quota < used + count:
            raise ValueError(f"{region}: insufficient Standard vCPU quota for {count} new vCPUs")
    return azs


def setup_map(fn, items, *, max_minutes, workers):
    # Keep short-check I/O in the main thread: executor.__exit__ would wait
    # for running workers after the SIGALRM deadline interrupted that thread.
    if max_minutes <= 60:
        return [fn(item) for item in items]
    with futures.ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def deploy(ctx, root, plans, *, max_minutes):
    azs = live_preflight(ctx, plans)
    operator = aws.detect_operator_cidr()
    network = plan_network(list(F.REGIONS), azs, operator)
    (root / "network-plan.json").write_text(json.dumps({"vpcs": network.vpcs, "peerings": network.peerings,
                                                       "operator_cidr": operator}, indent=2) + "\n")
    aws_net.ensure_network(ctx, network)
    key = root / "ssh/id_ed25519"
    public = aws_nodes.generate_ssh_key(key)
    ctx.state.key_path = str(key.resolve())
    ctx.save()
    for region in F.REGIONS:
        aws_nodes.ensure_key_pair(ctx, region, public)
    amis = {r: aws_nodes.resolve_ami(ctx, r) for r in F.REGIONS}
    counters = {r: 0 for r in F.REGIONS}
    for node in plans:
        i = counters[node.region]
        aws_nodes.launch_node(ctx, node, azs[node.region], i, amis[node.region], F.user_data(max_minutes=max_minutes))
        counters[node.region] += 1
    aws_nodes.wait_running(ctx, status_checks=False)
    for rec in ctx.state.instances.values():
        if not ipaddress.IPv4Address(rec.private_ip).is_private:
            raise ValueError("calibration nodes must have private IPv4 addresses")
        ipaddress.IPv4Address(rec.public_ip)
    ctx.state.set_stage("infra", "done")
    ctx.save()
    def await_bootstrap(node):
        rf = int(node.name.split("-", 1)[0][2:])
        runner = runner_for(ctx.state, rf)
        wait_for(lambda: runner.run(node.name,
                 "test -f /var/lib/powder/election-bootstrap.done", timeout=25, check=False).returncode == 0,
                 timeout=600, interval=5, what=f"{node.name} bootstrap")
    setup_map(await_bootstrap, plans, max_minutes=max_minutes, workers=6)


def setup_cohort(ctx, root, rf, build, probe, *, max_minutes, observer_mode="legacy"):
    state = ctx.state
    runner = runner_for(state, rf)
    ctl = f"rf{rf}-ctl"
    voters = [p for p in F.nodes() if p.name.startswith(f"rf{rf}-v")]
    members = [ctl] + [n.name for n in voters]
    local = root / "configuration" / f"rf{rf}"
    local.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    for node in members:
        command(runner, node, f"mkdir -p {REMOTE}/code {REMOTE}/bin {REMOTE}/private\nchmod 700 {REMOTE}/private\n"
                "sudo mkdir -p /data/election\nsudo chown ubuntu:ubuntu /data/election")
    pd = Path.home() / ".cache/powder/tidb/v8.5.8/pd-v8.5.8/pd-server"
    if not pd.exists():
        raise ValueError("pinned PD must be fetched and hash-verified before deployment")
    runner.put(ctl, pd, f"{REMOTE}/bin/pd-server")
    pd_text = F.pd_config(rf)
    put_text(runner, ctl, pd_text, f"{REMOTE}/code/pd.toml", local / "pd.toml")
    cip = state.instances[ctl].private_ip
    pd_cmd = (f"{REMOTE}/bin/pd-server --name pd-rf{rf} --data-dir /data/election/pd "
              f"--client-urls http://0.0.0.0:2379 --advertise-client-urls http://{cip}:2379 "
              f"--peer-urls http://0.0.0.0:2380 --advertise-peer-urls http://{cip}:2380 "
              f"--initial-cluster pd-rf{rf}=http://{cip}:2380 --config {REMOTE}/code/pd.toml "
              "--log-file /data/election/pd.log")
    service(runner, ctl, "powder-election-pd", F.service_unit("powder-election-pd", pd_cmd), local / "pd.service")
    wait_for(lambda: runner.run(ctl, "curl -sf --max-time 2 http://127.0.0.1:2379/health", timeout=5, check=False).returncode == 0,
             timeout=90, interval=1, what=f"rf{rf} PD")
    nodes_cfg = []
    # A few concurrent transfers, not 15 duplicate Internet downloads.
    def setup_voter(node):
        rec = state.instances[node.name]
        runner.put(node.name, build / "tikv-server", f"{REMOTE}/bin/tikv-server")
        got = runner.run(node.name, f"sha256sum {REMOTE}/bin/tikv-server", timeout=60).stdout.split()[0]
        if got != sha(build / "tikv-server"):
            raise ValueError("voter binary hash mismatch")
        text = F.tikv_config(node.region, rec.az, node.name)
        put_text(runner, node.name, text, f"{REMOTE}/code/tikv.toml", local / f"{node.name}.toml")
        cmd = (f"{REMOTE}/bin/tikv-server --addr 0.0.0.0:20160 --advertise-addr {rec.private_ip}:20160 "
               f"--status-addr 0.0.0.0:20180 --pd {cip}:2379 --data-dir /data/election/tikv "
               f"--config {REMOTE}/code/tikv.toml --log-file /data/election/tikv.log")
        service(runner, node.name, "powder-election-tikv", F.service_unit("powder-election-tikv", cmd,
                environment="Environment=POWDER_ELECTION_TRACE_DIR=/run/powder-election"),
                local / f"{node.name}.service")
        pid = int(runner.run(node.name, "systemctl show -p MainPID --value powder-election-tikv", timeout=15).stdout.strip())
        if pid <= 1:
            raise ValueError("TiKV did not start")
        ticks = int(runner.run(node.name, f"python3 -I -c 'from pathlib import Path; print(Path(\"/proc/{pid}/stat\").read_text().rsplit(\")\",1)[1].split()[19])'", timeout=15).stdout.strip())
        agent = {"handle": ctx.handle + "-" + node.name, "peers": [state.instances[n.name].private_ip for n in voters if n.name != node.name],
                 "log_file": f"/run/powder-election/leader-{pid}.csv", "audit_file": "/data/election/fault-audit.jsonl",
                 "token": token, "process_pid": pid, "process_start_ticks": ticks, "dry_run": False}
        put_text(runner, node.name, json.dumps(agent), f"{REMOTE}/private/agent.json", local / f"{node.name}-agent-private.json")
        runner.put(node.name, ROOT / "infra/tidb/election_agent.py", f"{REMOTE}/code/election_agent.py")
        acmd = f"/usr/bin/python3 -I {REMOTE}/code/election_agent.py --config {REMOTE}/private/agent.json"
        service(runner, node.name, "powder-election-agent", F.service_unit("powder-election-agent", acmd, root=True),
                local / f"{node.name}-agent.service")
        zones = ctx.clients.ec2(node.region).describe_availability_zones(ZoneNames=[rec.az])["AvailabilityZones"]
        return {"name": node.name, "addr": rec.private_ip + ":20160", "agent_url": f"http://{rec.private_ip}:8766",
                "region": node.region, "az": rec.az, "az_id": zones[0]["ZoneId"], "pid": pid}
    nodes_cfg = setup_map(setup_voter, voters, max_minutes=max_minutes, workers=3)
    runner.put(ctl, probe, f"{REMOTE}/bin/electionprobe")
    pcmd = f"{REMOTE}/bin/electionprobe serve --listen 127.0.0.1:8771 --allow-addr " + ",".join(n["addr"] for n in nodes_cfg)
    service(runner, ctl, "powder-election-probe", F.service_unit("powder-election-probe", pcmd), local / "probe.service")
    for path in CONTROLLER_PATHS:
        remote = f"{REMOTE}/code/{path}"
        command(runner, ctl, "mkdir -p " + shlex.quote(str(Path(remote).parent)))
        runner.put(ctl, ROOT / path, remote)
    cfg = {"rf": rf, "seed": 20261118 + rf, "pd_url": f"http://{cip}:2379", "gateway_url": "http://127.0.0.1:8771",
           "probe_key": "calibration-check", "nodes": nodes_cfg, "token": token, "output": "/data/election/results",
           "tikv_binary_sha256": sha(build / "tikv-server"),
           "controller_source_sha256": sha(ROOT / "infra/tidb/election_controller.py"),
           "timing_endpoint": "source hook immediately after Leader role assignment",
           "hibernate_regions": False, "grpc_keepalive_time_s": 10, "grpc_keepalive_timeout_s": 3,
           "observer_mode": observer_mode,
           "deadline_wall_ns": int((dt.datetime.fromisoformat(state.created_at).timestamp() +
                                     max_minutes * 60 - F.CLEANUP_RESERVE_S) * 1e9)}
    put_text(runner, ctl, json.dumps(cfg), f"{REMOTE}/private/controller.json", local / "controller-private.json")
    return {"rf": rf, "nodes": nodes_cfg, "controller": ctl}


def checkpoint_progress(state, root, rfs, target):
    """Read-only supervision; progress is diagnostic, not measurement evidence."""
    progress = []
    for rf in rfs:
        dest = root / "cohorts" / f"rf{rf}"
        dest.mkdir(parents=True, exist_ok=True)
        try:
            runner_for(state, rf).get(f"rf{rf}-ctl", "/data/election/results/progress.json",
                                      dest / "progress-live.json", timeout=10)
            row = json.loads((dest / "progress-live.json").read_text())
            if row.get("rf") != rf or type(row.get("completed")) is not int or not 0 <= row["completed"] <= target:
                raise ValueError("unexpected progress scope")
            progress.append(row)
        except Exception as exc:
            progress.append({"rf": rf, "status": "progress_unavailable", "error": type(exc).__name__})
    (root / "progress-live.json").write_text(json.dumps({"target_per_rf": target, "checked_at": utcnow(),
                                                       "cohorts": progress}, indent=2) + "\n")
    return progress


def validate_pilot_projection(pilot, age_s, *, max_minutes=F.MAX_MINUTES):
    if {row.get("rf") for row in pilot} != set(F.PLACEMENTS) or len(pilot) != len(F.PLACEMENTS):
        raise ValueError("pilot must cover exactly RF3/RF5/RF7")
    import math
    if not math.isfinite(age_s) or age_s < 0 or any(
            row.get("completed") != 30 or isinstance(row.get("mean_cycle_s"), bool)
            or not isinstance(row.get("mean_cycle_s"), (int, float))
            or not math.isfinite(row["mean_cycle_s"]) or row["mean_cycle_s"] <= 0 for row in pilot):
        raise ValueError("invalid pilot cycle/accounting metadata")
    projected = max(row["mean_cycle_s"] for row in pilot) * (3000 - 30) + 60
    with_margin = projected * 1.15
    if (age_s + with_margin + F.CLEANUP_RESERVE_S > max_minutes * 60
            or with_margin > (max_minutes - F.PHASE_HEADROOM_MINUTES) * 60):
        raise RuntimeError("pilot projects beyond the approved lifetime/phase cap; stopping without altering gates")
    return projected


def run_phase(state, root, target, *, rfs=tuple(F.PLACEMENTS), timeout_minutes=F.FULL_PHASE_MINUTES):
    if not rfs or any(rf not in F.PLACEMENTS for rf in rfs) or not 1 <= timeout_minutes <= F.FULL_PHASE_MINUTES:
        raise ValueError("unsupported cohort phase or timeout")
    def one(rf):
        runner = runner_for(state, rf)
        ctl = f"rf{rf}-ctl"
        r = runner.run(ctl, f"timeout --signal=TERM --kill-after=15s {timeout_minutes}m python3 -I {REMOTE}/code/infra/tidb/election_controller.py "
                       f"--config {REMOTE}/private/controller.json --target {target}", timeout=timeout_minutes * 60 + 100, check=False)
        path = root / "cohorts" / f"rf{rf}"
        path.mkdir(parents=True, exist_ok=True)
        (path / f"phase-{target}.stdout").write_text(r.stdout)
        (path / f"phase-{target}.stderr").write_text(r.stderr)
        if r.returncode:
            raise RuntimeError(f"RF{rf} phase {target} failed ({r.returncode}); see cohort diagnostics")
        runner.get(ctl, "/data/election/results/progress.json", path / "progress.json")
        return json.loads((path / "progress.json").read_text())
    if len(rfs) == 1:
        result = [one(rfs[0])]
    else:
        with futures.ThreadPoolExecutor(3) as pool:
            pending = {pool.submit(one, rf): rf for rf in rfs}
            result, last_bucket = [], -1
            next_checkpoint = time.monotonic() + 60
            try:
                while pending:
                    done, _ = futures.wait(pending, timeout=60, return_when=futures.FIRST_COMPLETED)
                    for job in done:
                        result.append(job.result())
                        pending.pop(job)
                    if pending and time.monotonic() >= next_checkpoint:
                        snapshots = checkpoint_progress(state, root, rfs, target)
                        counts = {row["rf"]: row.get("completed", 0) for row in snapshots}
                        bucket = min(counts.values()) // 500
                        unavailable = [row for row in snapshots if row.get("status") == "progress_unavailable"]
                        if bucket > last_bucket or unavailable:
                            print(json.dumps({"event": "phase_progress", "target_per_rf": target,
                                              "completed": counts, "unavailable": unavailable}), flush=True)
                            last_bucket = bucket
                        next_checkpoint = time.monotonic() + 60
            except BaseException:
                for rf in rfs:
                    try:
                        runner_for(state, rf).run(f"rf{rf}-ctl", "touch /data/election/results/stop", timeout=10, check=False)
                    except Exception:
                        pass
                raise
    if any(r["completed"] != target for r in result):
        raise RuntimeError("cohort did not reach the declared target")
    return result


def collect_available(state, root, *, diagnostics=False):
    for rf in F.PLACEMENTS:
        ctl = f"rf{rf}-ctl"
        if ctl not in state.instances or not state.instances[ctl].public_ip:
            continue
        runner = runner_for(state, rf)
        dest = root / "cohorts" / f"rf{rf}"
        dest.mkdir(parents=True, exist_ok=True)
        try:
            runner.get(ctl, "/data/election/results", dest, timeout=120)
        except Exception as e:
            (dest / "collection-error.txt").write_text(str(e) + "\n")
        if diagnostics:
            for suffix in ("stores", "regions", "operators"):
                try:
                    response = runner.run(ctl, f"curl -s --max-time 3 http://127.0.0.1:2379/pd/api/v1/{suffix}", timeout=10, check=False)
                    (dest / f"diagnostic-{suffix}.json").write_text(response.stdout)
                except Exception:
                    pass
            try:
                runner.get(ctl, "/data/election/pd.log", dest / "pd-startup.log", timeout=20)
            except Exception:
                pass
        for name, node in state.instances.items():
            if not name.startswith(f"rf{rf}-v") or not node.private_ip:
                continue
            nd = dest / name
            nd.mkdir(exist_ok=True)
            for source in ("/run/powder-election", "/data/election/fault-audit.jsonl"):
                try:
                    runner.get(name, source, nd, timeout=30)
                except Exception as e:
                    (nd / "collection-error.txt").write_text(str(e) + "\n")
            if diagnostics:
                try:
                    response = runner.run(name, "systemctl status powder-election-tikv --no-pager; "
                        "journalctl -u powder-election-tikv -n 80 --no-pager; "
                        "sudo journalctl -u powder-election-agent -n 80 --no-pager; "
                        "sudo tail -n 40 /var/log/apt/history.log /var/log/unattended-upgrades/unattended-upgrades.log; "
                        "systemctl list-timers --all --no-pager | grep -i apt; "
                        "ls -ld /run/powder-election /dev/shm/powder-election; chronyc tracking", timeout=15, check=False)
                    (nd / "startup-diagnostic.txt").write_text(response.stdout + response.stderr)
                    runner.get(name, "/data/election/tikv.log", nd / "tikv-startup.log", timeout=20)
                except Exception as e:
                    (nd / "startup-collection-error.txt").write_text(type(e).__name__ + "\n")


def verify_runtime_configs(state, root, rf=3):
    """Before faults, require the actual running mode and unchanged timing knobs."""
    expected_raft = {"hibernate-regions": False, "raft-base-tick-interval": "100ms",
                     "raft-heartbeat-ticks": 2, "raft-election-timeout-ticks": 10,
                     "raft-min-election-timeout-ticks": 10, "raft-max-election-timeout-ticks": 20,
                     "raft-store-max-leader-lease": "900ms", "prevote": True}
    expected_server = {"grpc-keepalive-time": "10s", "grpc-keepalive-timeout": "3s"}
    voters = [n for n in state.instances if n.startswith(f"rf{rf}-v")]
    if len(voters) != rf:
        raise ValueError("runtime configuration check needs the exact voter set")
    runner, verified = runner_for(state, rf), {}
    dest = root / "cohorts" / f"rf{rf}"
    dest.mkdir(parents=True, exist_ok=True)
    for node in voters:
        response = None
        def read_config():
            nonlocal response
            response = runner.run(node, "curl -fsS --max-time 5 'http://127.0.0.1:20180/config?full=true'",
                                  timeout=15, check=False)
            return response.returncode == 0
        wait_for(read_config, timeout=60, interval=1, what=f"{node} effective config endpoint")
        cfg = json.loads(response.stdout)
        (dest / f"{node}-effective-config.json").write_text(response.stdout)
        for section, expected in (("raftstore", expected_raft), ("server", expected_server)):
            for key, value in expected.items():
                actual = cfg.get(section, {}).get(key)
                if actual != value or type(actual) is not type(value):
                    raise ValueError(f"{node}: effective {section}.{key} differs from the declared check")
        verified[node] = {"raftstore": expected_raft, "server": expected_server,
                          "response_sha256": hashlib.sha256(response.stdout.encode()).hexdigest()}
    return verified


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path)
    ap.add_argument("--probe", type=Path)
    ap.add_argument("--prior-spend-estimate-usd", type=float, help="cumulative build/failed-attempt spend, rounded up")
    ap.add_argument("--handle", default="electcal-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wakeup-check", action="store_true",
                    help="RF3 only, six faults, hibernation off, one-hour instance backstop; never runs full sampling")
    ap.add_argument("--max-minutes", type=int,
                    help=f"full-study instance backstop, 60..{F.MAX_MINUTES}; default {F.MAX_MINUTES}")
    ap.add_argument("--observer-mode", choices=F.OBSERVER_MODES, default="legacy",
                    help="controller observation transport; recorded in every provenance record")
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs/tidb")
    a = ap.parse_args(argv)
    if a.wakeup_check and (a.max_minutes is not None or a.observer_mode != "legacy"):
        ap.error("--wakeup-check keeps its fixed one-hour legacy-observer scope")
    try:
        plan = F.preview(wakeup_check=a.wakeup_check, max_minutes=a.max_minutes, observer_mode=a.observer_mode)
    except ValueError as e:
        ap.error(str(e))
    if a.dry_run:
        print(json.dumps(plan, indent=2)); return 0
    if not a.yes:
        ap.error("billable deployment requires explicit --yes after budget approval")
    if a.prior_spend_estimate_usd is None:
        ap.error("declare cumulative prior spend before starting another billable run")
    budget = F.budget_envelope(a.prior_spend_estimate_usd, wakeup_check=a.wakeup_check, max_minutes=a.max_minutes)
    if not a.build_dir or not a.probe or not a.probe.is_file():
        ap.error("a verified timing build and portable direct probe are required")
    if not a.handle.startswith("electcal-") or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in a.handle):
        ap.error("use a unique electcal-* handle")
    build = a.build_dir.resolve()
    artifact = validate_build(build)
    sources = CONTROLLER_PATHS + ["infra/tidb/election_agent.py", "infra/tidb/run_election_calibration.py",
                                "powder/deploy/election_fleet.py", "infra/tidb/electionprobe/gateway.go",
                                "infra/tidb/electionprobe/inspect.go", "infra/tidb/electionprobe/main.go",
                                "infra/tidb/electionprobe/go.mod", "infra/tidb/electionprobe/go.sum"]
    subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", *sources], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *sources], check=True)
    source_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                   check=True, text=True, capture_output=True).stdout.strip()
    subprocess.run(["bash", str(ROOT / "infra/tidb/fetch_tidb.sh"), "--check", "pd"], check=True)
    root = a.out_root / a.handle
    if root.exists():
        ap.error("refusing an existing run directory")
    root.mkdir(parents=True)
    state = RunState(a.handle, hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest())
    state_path = root / "state.json"
    save = lambda: state.save(state_path)
    clients = aws.Clients()
    if teardown.discover(clients, list(F.REGIONS), handle=a.handle):
        ap.error("refusing pre-existing AWS resources for this handle; no reuse or teardown")
    ctx = aws_net.Ctx(clients, a.handle, "election-calibration", state.created_at, state, save, log=lambda s: print(s, flush=True))
    record = {"plan": plan, "artifact": artifact, "created_at": utcnow(), "status": "starting",
              "source_commit": source_commit, "source_hashes": F.fingerprint([ROOT / p for p in sources]),
              "budget_envelope": budget, "probe_sha256": sha(a.probe), "management_pd_per_cohort": 1,
              "management_pd_colocated_with_controller": True}
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    save()
    # An external termination request and the diagnostic deadline must unwind
    # through finally. Instance-local termination remains an independent backstop.
    def interrupted(signum, _frame):
        raise TimeoutError(f"run interrupted by signal {signum}; collecting and tearing down")
    old_term = signal.signal(signal.SIGTERM, interrupted)
    old_alarm = None
    if a.wakeup_check:
        old_alarm = signal.signal(signal.SIGALRM, interrupted)
        signal.alarm(45 * 60)
    try:
        # Validate one real three-region startup before any faults or expansion.
        # The diagnostic branch never allocates RF5/RF7 or calls full sampling.
        plans = [n for n in F.nodes() if not a.wakeup_check or n.name.startswith("rf3-")]
        live_preflight(ctx, plans)
        minutes, mode = plan["max_minutes"], plan["observer_mode"]
        deploy(ctx, root, [n for n in plans if n.name.startswith("rf3-")], max_minutes=minutes)
        first = setup_cohort(ctx, root, 3, build, a.probe.resolve(), max_minutes=minutes, observer_mode=mode)
        ready = runner_for(state, 3).run("rf3-ctl", f"timeout --kill-after=10s 6m python3 -I {REMOTE}/code/infra/tidb/election_controller.py "
            f"--config {REMOTE}/private/controller.json --prepare-only", timeout=380, check=False)
        (root / "startup-validation.stdout").write_text(ready.stdout)
        (root / "startup-validation.stderr").write_text(ready.stderr)
        if ready.returncode:
            raise RuntimeError("RF3 startup validation failed; not allocating RF5/RF7 voters")
        record["effective_configs"] = verify_runtime_configs(state, root)
        if a.wakeup_check:
            (root / "cohorts.json").write_text(json.dumps([first], indent=2) + "\n")
            manifest.write_text(json.dumps(record, indent=2) + "\n")
            print("RF3 runtime config verified: hibernation=false, gRPC timeout=3s; running six faults", flush=True)
            record["check"] = run_phase(state, root, 6, rfs=(3,), timeout_minutes=10)
            record["status"] = "wakeup_check_completed"
        else:
            deploy(ctx, root, [n for n in plans if not n.name.startswith("rf3-")], max_minutes=minutes)
            with futures.ThreadPoolExecutor(2) as pool:
                rest = list(pool.map(lambda rf: setup_cohort(ctx, root, rf, build, a.probe.resolve(),
                                                             max_minutes=minutes, observer_mode=mode), (5, 7)))
            cohorts = [first, *rest]
            (root / "cohorts.json").write_text(json.dumps(cohorts, indent=2) + "\n")
            for rf in (5, 7):
                record["effective_configs"].update(verify_runtime_configs(state, root, rf))
            pilot_start = time.monotonic()
            print("All 15 runtime configs verified; starting 30 physical pilot trials per RF", flush=True)
            record["pilot"] = run_phase(state, root, 30, timeout_minutes=15)
            pilot_seconds = time.monotonic() - pilot_start
            age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(state.created_at)).total_seconds()
            projected = validate_pilot_projection(record["pilot"], age, max_minutes=minutes)
            record.update(status="pilot_passed", pilot_seconds=pilot_seconds, projected_full_seconds=projected)
            manifest.write_text(json.dumps(record, indent=2) + "\n")
            print(f"Pilot passed in {pilot_seconds:.1f}s; projected full {projected/3600:.2f}h", flush=True)
            record["full"] = run_phase(state, root, 3000, timeout_minutes=plan["full_phase_cap_minutes"])
            record["status"] = "measurement_completed"
            print("All cohorts completed exactly 3000 physical trials; collecting evidence and tearing down", flush=True)
    except BaseException as e:
        record.update(status="failed_or_partial", error=type(e).__name__ + ": " + str(e))
        raise
    finally:
        if a.wakeup_check:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)
        try:
            manifest.write_text(json.dumps(record, indent=2) + "\n")
        except OSError:
            print("Cannot write final manifest; cleanup still proceeds", file=sys.stderr)
        try:
            collect_available(state, root, diagnostics=record.get("status") != "measurement_completed")
        except Exception as e:
            record["collection_error"] = type(e).__name__
            print("Collection failed; cleanup still proceeds: " + type(e).__name__, file=sys.stderr)
        owned = teardown.discover(clients, list(F.REGIONS), handle=a.handle)
        outcomes = {h: teardown.teardown_run(clients, run) for h, run in owned.items()}
        remaining = teardown.discover(clients, list(F.REGIONS), handle=a.handle)
        clean = not any(not run.region(r).empty() for run in remaining.values() for r in F.REGIONS)
        extras = {}
        until = time.monotonic() + 30
        while True:
            extras = {r: {"enis": [x["NetworkInterfaceId"] for x in clients.ec2(r).describe_network_interfaces(
                                Filters=aws.run_filter(a.handle))["NetworkInterfaces"]],
                          "volumes": [x["VolumeId"] for x in clients.ec2(r).describe_volumes(
                                Filters=aws.run_filter(a.handle))["Volumes"]]} for r in F.REGIONS}
            if not any(v for region in extras.values() for v in region.values()) or time.monotonic() >= until:
                break
            time.sleep(2)
        clean = clean and not any(v for region in extras.values() for v in region.values())
        (root / "cleanup.json").write_text(json.dumps({"checked_at": utcnow(), "outcomes": outcomes,
                                                      "remaining_enis_volumes": extras, "verified": clean}, indent=2) + "\n")
        record.update(finished_at=utcnow(), cleanup_verified=clean)
        elapsed_h = (dt.datetime.fromisoformat(record["finished_at"]) -
                     dt.datetime.fromisoformat(state.created_at)).total_seconds() / 3600
        cost = {"rate_usd_per_instance_h_quote": F.RATE_USD_PER_H,
                "recorded_instances": len(state.instances), "provisioning_through_cleanup_h": elapsed_h,
                "compute_estimate_usd": len(state.instances) * elapsed_h * F.RATE_USD_PER_H,
                "note": "Conservative estimate charging every recorded VM from run creation through cleanup; not a bill; ancillary charges extra."}
        (root / "cost-estimate.json").write_text(json.dumps(cost, indent=2) + "\n")
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        if not clean:
            raise RuntimeError(f"Cleanup incomplete for owned handle {a.handle}; preserve {state_path}")
        print(f"Cleanup verified for owned handle {a.handle}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
