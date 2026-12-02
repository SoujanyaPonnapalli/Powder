#!/usr/bin/env python3
"""Billable: two-host 24 h delay/jitter/pause measurement (docs/plans/pingpair-va-oh-24h.md). Requires --yes.

Deploys pp-a (us-east-1) and pp-b (us-east-2) as i4i.2xlarge in fresh scoped VPCs, runs pingpair + pausecheck +
sampler on both for --hours, collects everything and tears down only this run's resources, then verifies.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import ipaddress
import json
import math
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from powder.deploy import aws, aws_net, aws_nodes, teardown  # noqa: E402
from powder.deploy.election_fleet import QUIET_HOST  # noqa: E402
from powder.deploy.netplan import plan_network  # noqa: E402
from powder.deploy.remote import SshRunner, wait_for  # noqa: E402
from powder.deploy.spec import NodePlan  # noqa: E402
from powder.deploy.state import RunState, utcnow  # noqa: E402

TYPE = "i4i.2xlarge"
NODES = (NodePlan("pp-a", "pingpair", "us-east-1", TYPE), NodePlan("pp-b", "pingpair", "us-east-2", TYPE))
REGIONS = tuple(n.region for n in NODES)
RATE_USD_PER_H = 0.686
BACKSTOP_H = 26           # for the 24 h run; generally hours + 2, rounded up
STRESS_VM_BYTES = "40%"   # of total memory, shared by the vm workers
MAX_HOURS = 24
REMOTE = "/home/ubuntu/pingpair"
DATA = "/data/pingpair"
PP = ROOT / "infra/tidb/pingpair"


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backstop_h(hours: float) -> int:
    return int(math.ceil(hours + 2))


def stress_command(seconds: int) -> str:
    """All-core CPU, memory and local-NVMe disk load at normal priority for the whole measurement."""
    return (f"/usr/bin/stress-ng --cpu 0 --vm 4 --vm-bytes {STRESS_VM_BYTES} --hdd 4 --hdd-bytes 8g "
            f"--temp-path /mnt/nvme --timeout {seconds}s --metrics-brief --log-file {DATA}/stress-ng.log")


def preview(hours: float, stress: bool = False) -> dict:
    b = backstop_h(hours)
    return {"nodes": {n.name: n.region for n in NODES}, "type": TYPE, "hours": hours, "backstop_h": b,
            "stress": stress_command(int(hours * 3600)) if stress else None,
            "compute_usd_per_hour_quote": len(NODES) * RATE_USD_PER_H,
            "max_compute_usd": len(NODES) * RATE_USD_PER_H * b,
            "expected_compute_usd": len(NODES) * RATE_USD_PER_H * (hours + 0.5),
            "interval_ms": 1, "note": "plan only; no resources created"}


STRESS_SETUP = r'''
DEBIAN_FRONTEND=noninteractive retry apt-get install -y stress-ng
# Disk load goes to the local NVMe instance store, not the root volume holding the measurements.
dev=$(lsblk -dpno NAME,TYPE,MOUNTPOINT | awk '$2 == "disk" && $3 == "" && $1 ~ /nvme/ {print $1}' | while read d; do
  lsblk -no MOUNTPOINT "$d" | grep -q . || echo "$d"; done | head -1)
test -n "$dev"
mkfs.ext4 -F -q "$dev"
mkdir -p /mnt/nvme
mount "$dev" /mnt/nvme
chmod 1777 /mnt/nvme
'''


def user_data(hours: float = 24.0, stress: bool = False) -> str:
    return (f'#!/usr/bin/env bash\nshutdown -h +{backstop_h(hours) * 60} "pingpair backstop"\n' + QUIET_HOST + r'''
set -euo pipefail
retry() { for i in 1 2 3 4 5; do "$@" && return 0; sleep 10; done; return 1; }
retry apt-get update -y
DEBIAN_FRONTEND=noninteractive retry apt-get install -y chrony ethtool python3
printf 'server 169.254.169.123 prefer iburst minpoll 4 maxpoll 4\n' > /etc/chrony/sources.d/powder-pingpair.sources
chronyc reload sources || systemctl restart chrony
chronyc add server 169.254.169.123 prefer iburst minpoll 4 maxpoll 4 || true
chronyc makestep || true
mkdir -p /data/pingpair /var/lib/powder
chown ubuntu:ubuntu /data/pingpair
''' + (STRESS_SETUP if stress else "") + "printf done > /var/lib/powder/pingpair-bootstrap.done\n")


def unit(name: str, command: str, user: str = "ubuntu") -> str:
    if "\n" in command or not name.startswith("powder-pingpair"):
        raise ValueError("invalid service")
    return f"""[Unit]
Description={name}
After=network-online.target
[Service]
Type=simple
User={user}
ExecStart={command}
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
"""


def build(out: Path) -> dict:
    """Static binaries for the hosts (Go: CGO off; C: -static)."""
    out.mkdir(parents=True, exist_ok=True)
    go = Path.home() / ".cache/powder/go-root/go/bin/go"
    env = {"CGO_ENABLED": "0", "GOOS": "linux", "GOARCH": "amd64", "PATH": f"{go.parent}:/usr/bin:/bin",
           "HOME": str(Path.home()), "GOCACHE": str(Path.home() / ".cache/go-build"),
           "GOPATH": str(Path.home() / "go")}
    subprocess.run([str(go), "build", "-trimpath", "-o", str(out / "pingpair"), "."], cwd=PP, env=env, check=True)
    subprocess.run(["gcc", "-O2", "-Wall", "-static", "-o", str(out / "pausecheck"), str(PP / "pausecheck" / "pausecheck.c"), "-lm"],
                   check=True)
    return {f: sha(out / f) for f in ("pingpair", "pausecheck")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--stress", action="store_true",
                    help="run stress-ng (all cores, memory, local-NVMe disk) on both hosts during the measurement")
    ap.add_argument("--handle", default="pingpair-va-oh-" + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--out-root", type=Path, default=ROOT / "outputs/pingpair")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not 0 < a.hours <= MAX_HOURS:
        ap.error(f"--hours must be in (0, {MAX_HOURS}]")
    plan = preview(a.hours, a.stress)
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    if not a.yes:
        ap.error("billable deployment requires explicit --yes")
    if not a.handle.startswith("pingpair-") or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in a.handle):
        ap.error("use a unique pingpair-* handle")
    sources = ["infra/tidb/pingpair/main.go", "infra/tidb/pingpair/pausecheck/pausecheck.c", "infra/tidb/pingpair/sampler.py",
               "infra/tidb/pingpair/go.mod", "infra/tidb/run_pingpair.py", "powder/deploy/election_fleet.py"]
    subprocess.run(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", *sources], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", *sources], check=True)
    root = a.out_root / a.handle
    if root.exists():
        ap.error("refusing an existing run directory")
    root.mkdir(parents=True)
    binaries = build(root / "bin")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    state = RunState(a.handle, hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest())
    state_path = root / "state.json"
    save = lambda: state.save(state_path)  # noqa: E731
    clients = aws.Clients()
    if teardown.discover(clients, list(REGIONS), handle=a.handle):
        ap.error("refusing pre-existing AWS resources for this handle")
    ctx = aws_net.Ctx(clients, a.handle, "pingpair", state.created_at, state, save, log=lambda s: print(s, flush=True))
    record = {"plan": plan, "source_commit": commit, "binaries_sha256": binaries, "created_at": utcnow(),
              "status": "starting", "source_sha256": {p: sha(ROOT / p) for p in sources}}
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2) + "\n")
    save()

    def interrupted(signum, _frame):
        raise TimeoutError(f"interrupted by signal {signum}; collecting and tearing down")
    old_term = signal.signal(signal.SIGTERM, interrupted)
    hosts = {}
    runner = None
    try:
        azs = {r: aws_nodes.choose_azs(ctx, r, list(NODES)) for r in REGIONS}
        network = plan_network(list(REGIONS), azs, aws.detect_operator_cidr())
        aws_net.ensure_network(ctx, network)
        key = root / "ssh/id_ed25519"
        public = aws_nodes.generate_ssh_key(key)
        state.key_path = str(key.resolve())
        save()
        for r in REGIONS:
            aws_nodes.ensure_key_pair(ctx, r, public)
        for node in NODES:
            aws_nodes.launch_node(ctx, node, azs[node.region], 0, aws_nodes.resolve_ami(ctx, node.region),
                                  user_data(a.hours, a.stress))
        aws_nodes.wait_running(ctx, status_checks=False)
        for rec in state.instances.values():
            if not ipaddress.IPv4Address(rec.private_ip).is_private:
                raise ValueError("pingpair hosts must have private IPv4 addresses")
        hosts = {n: (r.private_ip, r.public_ip) for n, r in state.instances.items()}
        runner = SshRunner(Path(state.key_path), hosts, controller="pp-a")
        for node in NODES:
            wait_for(lambda node=node: runner.run(node.name, "test -f /var/lib/powder/pingpair-bootstrap.done",
                                                  timeout=25, check=False).returncode == 0,
                     timeout=900, interval=5, what=f"{node.name} bootstrap")
        seconds = int(a.hours * 3600)
        peer = {"pp-a": state.instances["pp-b"].private_ip, "pp-b": state.instances["pp-a"].private_ip}
        units = {}
        for node in NODES:
            runner.run(node.name, f"mkdir -p {REMOTE}", timeout=30)
            for f in ("pingpair", "pausecheck"):
                runner.put(node.name, root / "bin" / f, f"{REMOTE}/{f}")
            runner.put(node.name, PP / "sampler.py", f"{REMOTE}/sampler.py")
            got = runner.run(node.name, f"sha256sum {REMOTE}/pingpair {REMOTE}/pausecheck", timeout=30).stdout.split()
            if [got[0], got[2]] != [binaries["pingpair"], binaries["pausecheck"]]:
                raise ValueError(f"{node.name}: binary checksum mismatch")
            cmds = {
                "powder-pingpair": f"{REMOTE}/pingpair run --name {node.name} --peer {peer[node.name]} "
                                   f"--out {DATA} --duration {seconds}s",
                "powder-pingpair-pause": f"{REMOTE}/pausecheck {DATA} {seconds} 7",
                "powder-pingpair-sampler": f"/usr/bin/python3 -I {REMOTE}/sampler.py {DATA} {seconds}",
            }
            if a.stress:
                cmds["powder-pingpair-stress"] = stress_command(seconds)
            for name, cmd in cmds.items():
                text = unit(name, cmd, user="root" if name.endswith(("sampler", "stress")) else "ubuntu")
                local = root / "units" / node.name / f"{name}.service"
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_text(text)
                runner.put(node.name, local, f"{REMOTE}/{name}.service")
                runner.run(node.name, f"sudo cp {REMOTE}/{name}.service /etc/systemd/system/ && "
                                      f"sudo systemctl daemon-reload", timeout=60)
            units[node.name] = list(cmds)
        for node in NODES:   # start both as close together as possible
            runner.run(node.name, "sudo systemctl start " + " ".join(units[node.name]), timeout=60)
        started = time.monotonic()
        record.update(status="measuring", measuring_since=utcnow(), peers=peer,
                      instances={n: {"region": r.region, "az": r.az, "instance_id": r.instance_id}
                                 for n, r in state.instances.items()})
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Measuring for {a.hours:g} h (pp-a {state.instances['pp-a'].az} <-> pp-b {state.instances['pp-b'].az})",
              flush=True)
        end = started + seconds + 90
        next_report = 0.0
        while time.monotonic() < end:
            if time.monotonic() >= next_report:
                report = {"event": "progress", "elapsed_h": round((time.monotonic() - started) / 3600, 2), "hosts": {}}
                for node in NODES:
                    r = runner.run(node.name, "systemctl is-active " + " ".join(units[node.name]) +
                                   f"; wc -l < {DATA}/summary.jsonl; tail -c 400 {DATA}/summary.jsonl | "
                                   "grep -o '\"udp_lost\":[0-9]*' | tail -1", timeout=30, check=False)
                    report["hosts"][node.name] = r.stdout.split()
                print(json.dumps(report), flush=True)
                (root / "progress-live.json").write_text(json.dumps(report) + "\n")
                next_report = time.monotonic() + 600
            time.sleep(30)
        record["status"] = "measurement_completed"
    except BaseException as e:
        record.update(status="failed_or_partial", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        signal.signal(signal.SIGTERM, old_term)
        if runner is not None:
            for node in NODES:
                dest = root / "data" / node.name
                dest.mkdir(parents=True, exist_ok=True)
                try:
                    runner.run(node.name, "sudo systemctl stop powder-pingpair powder-pingpair-pause "
                                          "powder-pingpair-sampler powder-pingpair-stress", timeout=60, check=False)
                    runner.get(node.name, f"{DATA}/", dest, timeout=1800)
                    r = runner.run(node.name, "sudo journalctl -u 'powder-pingpair*' -n 200 --no-pager; "
                                              "systemctl list-timers --all --no-pager | grep -i apt", timeout=30,
                                   check=False)
                    (dest / "journal.txt").write_text(r.stdout + r.stderr)
                except Exception as e:
                    (dest / "collection-error.txt").write_text(f"{type(e).__name__}: {e}\n")
        owned = teardown.discover(clients, list(REGIONS), handle=a.handle)
        outcomes = {h: teardown.teardown_run(clients, run) for h, run in owned.items()}
        remaining = teardown.discover(clients, list(REGIONS), handle=a.handle)
        extras = {r: {"enis": [x["NetworkInterfaceId"] for x in clients.ec2(r).describe_network_interfaces(
                          Filters=aws.run_filter(a.handle))["NetworkInterfaces"]],
                      "volumes": [x["VolumeId"] for x in clients.ec2(r).describe_volumes(
                          Filters=aws.run_filter(a.handle))["Volumes"]]} for r in REGIONS}
        clean = not remaining and not any(v for e in extras.values() for v in e.values())
        (root / "cleanup.json").write_text(json.dumps({"checked_at": utcnow(), "outcomes": outcomes,
                                                      "remaining_enis_volumes": extras, "verified": clean},
                                                     indent=2) + "\n")
        elapsed_h = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(state.created_at)).total_seconds() / 3600
        (root / "cost-estimate.json").write_text(json.dumps({
            "rate_usd_per_instance_h_quote": RATE_USD_PER_H, "instances": len(state.instances),
            "provisioning_through_cleanup_h": elapsed_h,
            "compute_estimate_usd": len(state.instances) * elapsed_h * RATE_USD_PER_H,
            "note": "estimate, not a bill; inter-Region transfer and EBS extra"}, indent=2) + "\n")
        record.update(finished_at=utcnow(), cleanup_verified=clean)
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        if not clean:
            raise RuntimeError(f"cleanup incomplete for {a.handle}; preserve {state_path}")
        print(f"Cleanup verified for owned handle {a.handle}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
