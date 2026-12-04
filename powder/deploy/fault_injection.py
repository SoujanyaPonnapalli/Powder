"""Failure emulator for a deployment (docs/plans/exec-08-failure-emulator.md): per-node schedules, commands, restore.

:func:`spec_schedules` gives every PD, TiKV (user and system) and TiDB node of a catalogue-mode spec its schedule
(:mod:`powder.faults.emulation`). Each TiKV's host faults use its own node seed (the slot's ``seed:`` or one derived
from the run seed and the slot name), so one machine's schedule never depends on the others. :func:`to_actions` turns
schedules into the experiment runner's :class:`~powder.deploy.experiment.ScheduledAction` list through a command
backend; :func:`restore_commands` undoes everything still in effect when the run ends (permanently failed stores stay
down: their data is gone and PD has replaced them).

Backends: :class:`TiupCommands` for TiUP deployments (systemd unit ``tikv-20160``, data on the NVMe at
``/data/tikv``, isolation with an iptables chain that keeps loopback and ssh), :class:`ScriptCommands` for local
checks (``<script> <node> <action>``).
"""

from __future__ import annotations

import json
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from powder.faults import FaultLibrary, emulation
from powder.faults import catalogue as C

from .spec import ClusterSpec, NodePlan, plan_nodes
from .topology import TIKV_DATA_DIR

HOST_FAULT_ROLES = ("tikv", "systikv")
ISOLATED_ROLES = ("pd", "tikv", "systikv", "tidb")   # load generators and the controller are never isolated
TIKV_UNIT = "tikv-20160"
CHAIN = "POWDER_ISOLATE"


class Commands(Protocol):
    def command(self, node: NodePlan, action: str) -> str: ...


@dataclass(frozen=True)
class TiupCommands:
    """Shell commands on a TiUP-deployed node."""
    unit: str = TIKV_UNIT
    data_dir: str = TIKV_DATA_DIR
    chain: str = CHAIN

    def command(self, node: NodePlan, action: str) -> str:
        u, c = self.unit, self.chain
        crash = f"sudo systemctl kill --signal=SIGKILL {u}; sudo systemctl stop {u}"
        if action == "stop":
            return crash
        if action == "start":
            return f"sudo systemctl start {u}"
        if action == "fail":   # crash, wipe the store's data (keep the mount point), and never restart
            d = shlex.quote(self.data_dir.rstrip("/"))
            return f"{crash}; sudo find {d} -mindepth 1 -delete && echo wiped"
        if action == "isolate":
            rules = [f"sudo iptables -N {c} 2>/dev/null || sudo iptables -F {c}"]
            for flag in ("-i lo", "-o lo", "-p tcp --dport 22", "-p tcp --sport 22"):
                rules.append(f"sudo iptables -A {c} {flag} -j RETURN")
            rules.append(f"sudo iptables -A {c} -j DROP")
            for hook in ("INPUT", "OUTPUT"):
                rules.append(f"(sudo iptables -C {hook} -j {c} 2>/dev/null || sudo iptables -I {hook} 1 -j {c})")
            return " && ".join(rules)
        if action == "unisolate":
            return (f"while sudo iptables -D INPUT -j {c} 2>/dev/null; do :; done; "
                    f"while sudo iptables -D OUTPUT -j {c} 2>/dev/null; do :; done; "
                    f"sudo iptables -F {c} 2>/dev/null; sudo iptables -X {c} 2>/dev/null; true")
        raise ValueError(f"unknown action {action!r}")


@dataclass(frozen=True)
class ScriptCommands:
    """``<script> <node> <action>`` (local checks)."""
    script: str

    def command(self, node: NodePlan, action: str) -> str:
        return f"{shlex.quote(self.script)} {shlex.quote(node.name)} {action}"


# ------------------------------------------------------------------------------------------------ schedules
def targets(spec: ClusterSpec) -> list[NodePlan]:
    return [n for n in plan_nodes(spec) if n.role in ISOLATED_ROLES]


def slot_seeds(spec: ClusterSpec) -> dict[str, int]:
    """Node seed of every TiKV slot: its explicit ``seed:`` or :func:`emulation.node_seed` of the run seed."""
    return {s.name: s.seed if s.seed is not None else emulation.node_seed(spec.seed, s.name)
            for s in spec.slots + spec.system_slots}


def spec_schedules(spec: ClusterSpec, horizon_s: float, *, rate_scale: float | None = None,
                   lib: FaultLibrary | None = None, cat: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Schedules for every fault target of ``spec`` over ``horizon_s`` seconds of load, at the spec's fault rate scale
    (``rate_scale`` overrides it; outages are scaled only if the spec's ``fault_scale_outages``)."""
    rate_scale = spec.fault_rate_scale if rate_scale is None else rate_scale
    outage_scale = rate_scale if spec.fault_scale_outages else 1.0
    if not spec.uses_catalogue:
        raise ValueError("the failure emulator needs a catalogue-mode spec (every TiKV a catalogue machine)")
    lib = lib or FaultLibrary.load()
    if cat is None:
        from .spec import load_catalogue
        cat, sha = load_catalogue(spec.catalogue)
        if spec.catalogue_sha256 and sha != spec.catalogue_sha256:
            raise ValueError("catalogue file changed since the spec was parsed")
    nodes = targets(spec)
    outages = emulation.shared_outages(lib, spec.scenario, {n.region for n in nodes},
                                       {n.zone for n in nodes if n.role in HOST_FAULT_ROLES}, horizon_s, spec.seed,
                                       rate_scale=outage_scale)
    seeds = slot_seeds(spec)
    out = {}
    for n in nodes:
        host = n.role in HOST_FAULT_ROLES
        out[n.name] = emulation.machine_schedule(
            lib, cat, node=n.name, role=n.role, region=n.region, zone=n.zone if host else "",
            machine_id=n.machine if host else None, run_seed=spec.seed, seed=seeds.get(n.name) if host else None,
            scenario_id=spec.scenario, horizon_s=horizon_s, rate_scale=rate_scale,
            outage_rate_scale=outage_scale, outages=outages)
    return out


def write_schedules(directory: Path, schedules: dict[str, dict[str, Any]]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, sched in schedules.items():
        (directory / f"{name}.json").write_text(emulation.dumps(sched))


def summary(schedules: dict[str, dict[str, Any]]) -> dict[str, Any]:
    acts = [(n, a) for n, s in schedules.items() for a in s["actions"]]
    return {"nodes": len(schedules), "actions": len(acts),
            "by_action": {k: sum(a["action"] == k for _, a in acts) for k in ("stop", "start", "fail", "isolate",
                                                                               "unisolate")},
            "failed": sorted(n for n, a in acts if a["action"] == "fail"),
            "node_seeds": {n: s["header"]["node_seed"] for n, s in schedules.items()
                           if s["header"]["node_seed"] is not None},
            "rate_scale": next(iter(schedules.values()))["header"]["rate_scale"] if schedules else None}


# ------------------------------------------------------------------------------------------------ actions
def to_actions(spec: ClusterSpec, schedules: dict[str, dict[str, Any]], commands: Commands):
    from .experiment import ScheduledAction
    nodes = {n.name: n for n in plan_nodes(spec)}
    out = []
    for name in sorted(schedules):
        for a in schedules[name]["actions"]:
            label = f"emulator:{a['action']}" + (f":{a['cause']}" if a.get("cause") else "")
            out.append(ScheduledAction(float(a["t"]), name, commands.command(nodes[name], a["action"]), label))
    out.sort(key=lambda a: (a.offset_s, a.node))
    return out


def restore_commands(spec: ClusterSpec, schedules: dict[str, dict[str, Any]], commands: Commands,
                     elapsed_s: float | None) -> list[tuple[str, str]]:
    """(node, command) that undo the emulator after ``elapsed_s`` seconds of the run (None = all of it): lift any
    isolation and start every TiKV that was stopped, except those permanently failed by then."""
    nodes = {n.name: n for n in plan_nodes(spec)}
    out = []
    for name in sorted(schedules):
        acts = [a for a in schedules[name]["actions"] if elapsed_s is None or a["t"] <= elapsed_s]
        kinds = {a["action"] for a in acts}
        if "isolate" in kinds:
            out.append((name, commands.command(nodes[name], "unisolate")))
        if "stop" in kinds and "fail" not in kinds:
            out.append((name, commands.command(nodes[name], "start")))
    return out


def run_actions(actions, runner, *, clock: Callable[[], float] = time.time, sleep=time.sleep,
                log: Callable[[str], None] = print) -> list[dict]:
    """Execute ``actions`` against ``runner`` with offsets from now; returns the applied log (local checks; the
    experiment runner executes them inside its load-generator wait loop)."""
    from concurrent.futures import ThreadPoolExecutor
    start, pending, applied = clock(), sorted(actions, key=lambda a: a.offset_s), []
    while pending:
        now = clock()
        due = []
        while pending and now >= start + pending[0].offset_s:
            due.append(pending.pop(0))
        if not due:
            sleep(min(0.5, max(0.0, start + pending[0].offset_s - now)))
            continue
        with ThreadPoolExecutor(max_workers=len(due)) as pool:
            results = list(pool.map(lambda a: (runner.run(a.node, a.command, timeout=120, check=False), clock()), due))
        for a, (r, t_done) in zip(due, results):
            applied.append({"label": a.label, "node": a.node, "t_planned": start + a.offset_s, "t_applied": now,
                            "t_done": t_done, "returncode": r.returncode, "stderr": r.stderr.strip()[:200]})
            log(f"  [t+{now - start:.0f}s] {a.label} on {a.node}: rc={r.returncode}")
    return applied


def dump_jsonl(rows) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)
