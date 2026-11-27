"""Opt-in KV-only election-calibration fleet; no AWS actions at import time.

15 physically separate voters + 3 controller/PD hosts in one scoped, three-region
network. This deliberately does not relax the ordinary TiDB deployment spec.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .spec import NodePlan

REGIONS = ("us-east-1", "us-east-2", "us-west-2")
TYPE = "i4i.2xlarge"
PLACEMENTS = {3: (1, 1, 1), 5: (2, 2, 1), 7: (3, 2, 2)}
RATE_USD_PER_H = 0.686
# User decision 2026-11-26: $200 cumulative cap, 3,000/RF; stop only for that budget
# (validity failures still stop). 14 h x 18 VMs + $13 prior + $4 ancillary = $189.87.
MAX_HOURS = 14
MAX_MINUTES = MAX_HOURS * 60
MAX_BUDGET_USD = 200.0
CLEANUP_RESERVE_S = 15 * 60
PHASE_HEADROOM_MINUTES = 30
FULL_PHASE_MINUTES = MAX_MINUTES - PHASE_HEADROOM_MINUTES
OBSERVER_MODES = ("legacy", "batched-snapshot-v1")
ROOT = Path(__file__).resolve().parents[2]


def nodes() -> list[NodePlan]:
    result = []
    for rf, counts in PLACEMENTS.items():
        result.append(NodePlan(f"rf{rf}-ctl", "calibration-controller", REGIONS[0], TYPE))
        i = 0
        for region, count in zip(REGIONS, counts):
            for _ in range(count):
                i += 1
                result.append(NodePlan(f"rf{rf}-v{i}", "tikv", region, TYPE))
    return result


def lifetime_minutes(max_minutes=None, *, wakeup_check: bool = False) -> int:
    """Instance backstop; never above the user-approved seven hours."""
    minutes = 60 if wakeup_check else (MAX_MINUTES if max_minutes is None else max_minutes)
    if type(minutes) is not int or not 60 <= minutes <= MAX_MINUTES or (wakeup_check and max_minutes is not None):
        raise ValueError(f"instance lifetime must be integer minutes in 60..{MAX_MINUTES}")
    return minutes


def preview(*, wakeup_check: bool = False, max_minutes=None, observer_mode: str = "legacy") -> dict:
    if observer_mode not in OBSERVER_MODES:
        raise ValueError("unsupported observer mode")
    minutes = lifetime_minutes(max_minutes, wakeup_check=wakeup_check)
    plan = [n for n in nodes() if not wakeup_check or n.name.startswith("rf3-")]
    rfs = (3,) if wakeup_check else tuple(PLACEMENTS)
    return {"regions": list(REGIONS), "type": TYPE, "instances": len(plan), "voters": sum(rfs),
            "controllers": len(rfs), "compute_usd_per_hour_quote": len(plan) * RATE_USD_PER_H,
            "max_compute_usd": len(plan) * RATE_USD_PER_H * minutes / 60, "max_hours": minutes / 60,
            "max_minutes": minutes, "approved_total_budget_usd": MAX_BUDGET_USD, "timeout_s": 1,
            "trials_per_rf": 6 if wakeup_check else 3000, "pilot_per_rf": 0 if wakeup_check else 30,
            "hibernate_regions": False, "grpc_keepalive_time_s": 10, "grpc_keepalive_timeout_s": 3,
            "observer_mode": observer_mode,
            "mode": "wakeup_check" if wakeup_check else "full_calibration",
            "cohorts": {str(rf): dict(zip(REGIONS, PLACEMENTS[rf])) for rf in rfs},
            "cleanup_reserve_s": CLEANUP_RESERVE_S,
            "full_phase_cap_minutes": minutes - PHASE_HEADROOM_MINUTES,
            "note": "Cost envelope only; actual execution status is recorded separately. Prior and ancillary charges consume the $200 budget."}


def budget_envelope(prior_spend_usd: float, *, wakeup_check: bool = False, max_minutes=None) -> dict:
    import math
    if not math.isfinite(prior_spend_usd) or prior_spend_usd < 0:
        raise ValueError("prior spend estimate must be finite and nonnegative")
    ancillary = 2.0 if wakeup_check else 4.0
    incremental = preview(wakeup_check=wakeup_check, max_minutes=max_minutes)["max_compute_usd"] + ancillary
    projected = prior_spend_usd + incremental
    if projected > MAX_BUDGET_USD:
        raise ValueError(f"full lifetime plus prior spend and ancillary reserve would exceed the approved ${MAX_BUDGET_USD:g}")
    return {"prior_spend_estimate_usd": prior_spend_usd, "ancillary_reserve_usd": ancillary,
            "incremental_allowance_usd": incremental,
            "estimated_total_ceiling_usd": projected, "approved_budget_usd": MAX_BUDGET_USD}


# Ubuntu's apt-daily-upgrade timer fires at 06:00 + up to 60 min; unattended-upgrades then lets
# needrestart restart services (2026-11-26: the root Python fault agent restarted mid-trial at 06:01).
# Disable both before any package work and make needrestart list-only. Benchmark VMs live <= 14 h.
QUIET_HOST = r'''systemctl disable --now apt-daily.timer apt-daily-upgrade.timer || true
systemctl stop apt-daily.service apt-daily-upgrade.service unattended-upgrades.service || true
systemctl disable unattended-upgrades.service || true
mkdir -p /etc/needrestart/conf.d
printf '%s\n' "\$nrconf{restart} = 'l';" > /etc/needrestart/conf.d/powder-no-autorestart.conf
'''


def user_data(*, max_minutes: int = MAX_MINUTES) -> str:
    if type(max_minutes) is not int or not 60 <= max_minutes <= MAX_MINUTES:
        raise ValueError(f"instance lifetime must be integer minutes in 60..{MAX_MINUTES}")
    base = (ROOT / "infra/tidb/node_bootstrap.sh").read_text()
    # The existing bootstrap is reviewed, fresh-instance-only NVMe setup. Keep
    # this experiment's TTL before any package work and add its own final marker.
    body = base.split("\n", 1)[1]
    return (f'#!/usr/bin/env bash\nshutdown -h +{max_minutes} "election calibration backstop"\n' + QUIET_HOST + body + r'''
# Prefer the local AWS time service; leave the distro file intact.
printf 'server 169.254.169.123 prefer iburst minpoll 4 maxpoll 4\n' > /etc/chrony/sources.d/powder-election.sources
chronyc reload sources || systemctl restart chrony
# Also add it explicitly at runtime if the image omitted the sources.d include.
chronyc add server 169.254.169.123 prefer iburst minpoll 4 maxpoll 4 || true
chronyc makestep || true
# Unlike /dev/shm, this tmpfs path is outside logind RemoveIPC cleanup.
mkdir -p /run/powder-election /data/election
chown ubuntu:ubuntu /run/powder-election /data/election
chmod 700 /run/powder-election
findmnt -n -o FSTYPE -T /run/powder-election | grep -qx tmpfs
printf done > /var/lib/powder/election-bootstrap.done
''')


def tikv_config(region: str, az: str, host: str, *, hibernate_regions: bool = False) -> str:
    if region not in REGIONS or not host.startswith(("rf3-v", "rf5-v", "rf7-v")):
        raise ValueError("unsupported calibration voter")
    if type(hibernate_regions) is not bool:
        raise ValueError("hibernate_regions must be a boolean")
    labels = ", ".join(f'{key} = {json.dumps(value)}' for key, value in
                       (("region", region), ("zone", az), ("host", host)))
    return f'''# Pinned low-load calibration; hibernation is explicit, not an implicit default.
[server]
labels = {{ {labels} }}
grpc-keepalive-time = "10s"
grpc-keepalive-timeout = "3s"
[raftstore]
hibernate-regions = {str(hibernate_regions).lower()}
raft-base-tick-interval = "100ms"
raft-heartbeat-ticks = 2
raft-election-timeout-ticks = 10
raft-min-election-timeout-ticks = 10
raft-max-election-timeout-ticks = 20
raft-store-max-leader-lease = "900ms"
prevote = true
'''


def pd_config(rf: int) -> str:
    if rf not in PLACEMENTS:
        raise ValueError("unsupported replication factor")
    return f'''[replication]
max-replicas = {rf}
location-labels = ["region", "zone", "host"]
[schedule]
leader-schedule-limit = 0
merge-schedule-limit = 0
hot-region-schedule-limit = 0
'''


def service_unit(name: str, command: str, *, root: bool = False, environment: str = "") -> str:
    if "\n" in command or "\n" in environment or not name.startswith("powder-election"):
        raise ValueError("invalid calibration service")
    user = "root" if root else "ubuntu"
    return f'''[Unit]
Description={name}
After=network-online.target
[Service]
Type=simple
User={user}
LimitNOFILE=1000000
Environment=TZ=UTC
{environment}
ExecStart={command}
Restart=no
TimeoutStopSec=10
[Install]
WantedBy=multi-user.target
'''


def fingerprint(paths: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
