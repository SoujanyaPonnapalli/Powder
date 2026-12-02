#!/usr/bin/env python3
"""Every 60 s append clock-sync, ENA allowance, CPU-steal and load samples to OUT/system.jsonl."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ENA = ("bw_in_allowance_exceeded", "bw_out_allowance_exceeded", "pps_allowance_exceeded",
       "conntrack_allowance_exceeded", "linklocal_allowance_exceeded")


def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def chrony():
    out, vals = run("chronyc", "-n", "tracking"), {}
    for key, name in (("System time", "system_time_s"), ("Root delay", "root_delay_s"),
                      ("Root dispersion", "root_dispersion_s"), ("Last offset", "last_offset_s")):
        m = re.search(rf"^{key}\s*:\s*([-+0-9.eE]+) seconds( slow| fast)?", out, re.M)
        if m:
            v = float(m.group(1))
            vals[name] = -v if m.group(2) == " slow" else v
    m = re.search(r"^Leap status\s*:\s*(.*)$", out, re.M)
    vals["leap"] = m.group(1).strip() if m else None
    m = re.search(r"^Reference ID\s*:\s*(\S+)", out, re.M)
    vals["reference"] = m.group(1) if m else None
    return vals


def iface():
    m = re.search(r"dev (\S+)", run("ip", "route", "get", "1.1.1.1"))
    return m.group(1) if m else "ens5"


def ena(dev):
    out = run("ethtool", "-S", dev)
    return {k: int(m.group(1)) for k in ENA if (m := re.search(rf"^\s*{k}:\s*(\d+)", out, re.M))}


NAMES = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


def cpu():
    first = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    return dict(zip(NAMES, map(int, first[:len(NAMES)])))


def per_cpu_steal():
    """Steal ticks per vCPU: hypervisor interference can be confined to one physical core."""
    return {line.split()[0]: int(line.split()[8]) for line in Path("/proc/stat").read_text().splitlines()
            if line.startswith("cpu") and line[3].isdigit()}


def main():
    out = Path(sys.argv[1])
    duration = float(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    dev, end = iface(), time.monotonic() + duration
    with (out / "system.jsonl").open("a") as f:
        while time.monotonic() < end:
            row = {"wall_ns": time.time_ns(), "chrony": chrony(), "ena": ena(dev), "iface": dev, "cpu_ticks": cpu(),
                   "steal_per_cpu": per_cpu_steal(),
                   "loadavg": Path("/proc/loadavg").read_text().split()[:3]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            time.sleep(max(1.0, 60 - (time.time() % 60)))


if __name__ == "__main__":
    main()
