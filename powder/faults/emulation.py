"""Reproducible per-machine fault schedules for the failure emulator (docs/plans/exec-08-failure-emulator.md).

Each fault-targeted machine (a TiKV store bound to a catalogue machine) has its own **node seed**. Its host events are
a pure function of ``(machine fault profile, node seed, scenario, horizon, rate scale)``:

* transient failures (``hw_reboot``, ``sw``, ...): the machine's own hazards (constant or piecewise, the same clocks
  as :func:`powder.faults.catalogue._slot_events`); down for the cause's sampled duration, then back;
* permanent failures (``disk``, ``spot_interrupt``, ...): the machine is killed and its data wiped and it **stays
  down** for the rest of the run (October Goals 8). Events after it, which belong to a replacement unit in the
  simulator, are dropped;
* planned downtime: the scenario's profile with an independent phase (``equilibrium``), drawn from the node seed.

``rate_scale`` multiplies the host hazards (and divides the planned-downtime period); ``outage_rate_scale`` (default:
the same) multiplies the region/AZ/global outage rates. The fleet ILP scales host rates only.

Correlated outages (region, AZ, global) are shared, so they come from the **run seed** and the region/AZ name, drawn
the way the joint replay draws them (``trace.scenario_events``, ``joint_trace.seeded_joint_toggles``). Nodes without a
catalogue machine (PD, TiDB) get only the outages of their region.

A schedule is a JSON document: ``header`` (everything needed to regenerate it), ``events`` and ``actions``
(``stop``, ``start``, ``fail``, ``isolate``, ``unisolate`` at seconds from the load start). :func:`regenerate` rebuilds
a schedule from its header; :func:`verify` checks it reproduces byte for byte.
"""

from __future__ import annotations

import copy
import json
import math
import zlib
from dataclasses import asdict
from typing import Any, Iterable

import numpy as np

from . import catalogue as C
from .convert import scenario_network_config
from .dists import from_spec
from .library import FaultLibrary
from .planned_downtime import schedule as planned_schedule
from .trace import FaultEvent, stream

FORMAT = "powder-fault-schedule/1"
PERMANENT_MODES = ("stay_down",)
HOST_KINDS = ("transient", "planned", "permanent")
OUTAGE_KINDS = ("region", "az", "global")


# ------------------------------------------------------------------------------------------------ seeds
def node_seed(run_seed: int, slot: str) -> int:
    """Default node seed of ``slot`` in a run: a fixed function of the run seed and the slot name (31 bits)."""
    return int(np.random.default_rng([int(run_seed) & 0xFFFFFFFF, zlib.crc32(f"node-seed:{slot}".encode())])
               .integers(0, 2**31 - 1))


# ------------------------------------------------------------------------------------------------ rate scaling
def scaled_machine(machine: dict[str, Any], rate_scale: float) -> dict[str, Any]:
    """``machine`` with every cause's hazard multiplied by ``rate_scale`` (durations unchanged)."""
    if rate_scale == 1.0:
        return machine
    if not rate_scale > 0:
        raise ValueError("rate_scale must be positive")
    m = copy.deepcopy(machine)
    for d in m["causes"].values():
        if d["kind"] == "constant":
            d["rate_per_hour"] = float(d["rate_per_hour"]) * rate_scale
        else:
            d["hazard"]["rate_per_hour"] = [float(r) * rate_scale for r in d["hazard"]["rate_per_hour"]]
    return m


def scaled_planned_causes(causes, rate_scale: float):
    """The scenario's planned downtime as exponential causes (``convert.planned_as_cause``) at ``rate_scale``."""
    from .convert import CauseRate
    return [CauseRate(c.cause, c.rate_per_second * rate_scale, c.duration) for c in causes]


def _scaled_planned(profile: dict[str, Any], rate_scale: float) -> dict[str, Any]:
    if rate_scale == 1.0:
        return profile
    p = copy.deepcopy(profile)
    for k in ("mean", "std", "min_val", "value", "low", "high"):
        if k in p["period"]:
            p["period"][k] = float(p["period"][k]) / rate_scale
    return p


# ------------------------------------------------------------------------------------------------ events
def host_events(lib: FaultLibrary, cat: dict[str, Any], machine: dict[str, Any], seed: int, horizon_s: float,
                scenario_id: str | None, *, slot: str = "", rate_scale: float = 1.0,
                permanent: str = "stay_down") -> list[FaultEvent]:
    """Host-level events of one machine from its own node ``seed`` (independent of any other machine)."""
    if permanent not in PERMANENT_MODES:
        raise ValueError(f"permanent mode must be one of {PERMANENT_MODES} (respawn is not implemented)")
    m = scaled_machine(machine, rate_scale)
    spawn = from_spec(cat.get("system", C.SYSTEM)["spawn"])
    events = C._slot_events(m, slot, horizon_s, seed, spawn, rng=stream(seed, "host"))
    if scenario_id:
        s = lib.get(scenario_id, "scenario")
        if s.get("planned_downtime"):
            pd = lib.get(s["planned_downtime"], "planned_downtime")
            if pd.get("phase", "equilibrium") == "rolling":
                raise ValueError("rolling planned downtime is a joint schedule; the emulator needs independent phases")
            for e in planned_schedule([slot], horizon_s, _scaled_planned(pd, rate_scale), stream(seed, "planned"),
                                      level=s.get("level", "central")):
                events.append(FaultEvent(slot, machine["region"], machine["id"], "planned", "planned", e.start,
                                         e.end - e.start))
    events.sort(key=lambda e: (e.start, e.kind))
    first_perm = next((e.start for e in events if e.kind == "permanent"), math.inf)
    return [e for e in events if e.start < first_perm or (e.kind == "permanent" and e.start == first_perm)]


def _poisson(rng: np.random.Generator, rate: float, horizon: float, duration) -> list[tuple[float, float]]:
    out, t = [], 0.0
    while rate > 0:
        t += float(rng.exponential(1.0 / rate))
        if t >= horizon:
            break
        out.append((t, float(duration.sample(rng))))
    return out


def shared_outages(lib: FaultLibrary, scenario_id: str | None, regions: Iterable[str], azs: Iterable[str],
                   horizon_s: float, run_seed: int, *, rate_scale: float = 1.0) -> list[FaultEvent]:
    """Region, AZ and global outages from the run seed (``region`` holds the region, the AZ or ``"*"``)."""
    if not scenario_id:
        return []
    s = lib.get(scenario_id, "scenario")
    ro = scenario_network_config(lib, scenario_id, level=s.get("level", "central"))
    if ro is None:
        return []
    out = []
    for region in sorted(set(regions)):
        for t, d in _poisson(stream(run_seed, "region", region), ro.rate_per_second.get(region, 0.0) * rate_scale,
                             horizon_s, ro.duration):
            out.append(FaultEvent("*", region, "*", "region", "region", t, d))
    if ro.az_rate_per_second > 0:
        for az in sorted(set(azs) - {""}):
            for t, d in _poisson(stream(run_seed, "az", az), ro.az_rate_per_second * rate_scale, horizon_s,
                                 ro.az_duration):
                out.append(FaultEvent("*", az, "*", "az", "az", t, d))
    for t, d in _poisson(stream(run_seed, "global"), ro.global_rate_per_second * rate_scale, horizon_s,
                         ro.global_duration):
        out.append(FaultEvent("*", "*", "*", "global", "global", t, d))
    out.sort(key=lambda e: (e.start, e.kind, e.region))
    return out


def affects(e: FaultEvent, region: str, zone: str) -> bool:
    return e.kind == "global" or (e.kind == "region" and e.region == region) or (e.kind == "az" and bool(zone)
                                                                                  and e.region == zone)


# ------------------------------------------------------------------------------------------------ actions
def _merge(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def actions(events: list[FaultEvent], horizon_s: float, *, host: bool) -> list[dict[str, Any]]:
    """Timed actions for one node. Host faults: ``stop``/``start`` over the merged down intervals, ``fail`` (kill and
    wipe, no restart) at the first permanent event. Outages: ``isolate``/``unisolate`` over their merged intervals.
    Recoveries at or after the horizon are left to the runner's restore step."""
    out: list[dict[str, Any]] = []
    if host:
        perm = next((e for e in events if e.kind == "permanent"), None)
        t_perm = perm.start if perm else math.inf
        down = _merge((e.start, e.start + e.duration) for e in events if e.kind in ("transient", "planned"))
        for s, e in down:
            if s >= t_perm:
                break
            out.append({"t": s, "action": "stop"})
            if e < t_perm and e < horizon_s:
                out.append({"t": e, "action": "start"})
        if perm is not None:
            out.append({"t": t_perm, "action": "fail", "cause": perm.cause})
    for s, e in _merge((e.start, e.start + e.duration) for e in events if e.kind in OUTAGE_KINDS):
        out.append({"t": s, "action": "isolate"})
        if e < horizon_s:
            out.append({"t": e, "action": "unisolate"})
    order = {"start": 0, "unisolate": 0, "stop": 1, "isolate": 1, "fail": 2}
    out.sort(key=lambda a: (a["t"], order[a["action"]]))
    return out


# ------------------------------------------------------------------------------------------------ schedules
_DIGESTS: dict[int, tuple[dict, str]] = {}


def _digest(cat: dict[str, Any]) -> str:
    hit = _DIGESTS.get(id(cat))
    if hit is None or hit[0] is not cat:
        hit = _DIGESTS[id(cat)] = (cat, C.digest(cat))
    return hit[1]


def machine_schedule(lib: FaultLibrary, cat: dict[str, Any] | None, *, node: str, role: str, region: str,
                     zone: str, machine_id: str | None, run_seed: int, seed: int | None, scenario_id: str | None,
                     horizon_s: float, rate_scale: float = 1.0, outage_rate_scale: float | None = None,
                     permanent: str = "stay_down",
                     outages: list[FaultEvent] | None = None) -> dict[str, Any]:
    """One node's schedule. ``machine_id`` (a catalogue machine) gives it host faults from ``seed`` (default
    :func:`node_seed`); every node gets the outages of its region/AZ from ``run_seed``."""
    outage_scale = rate_scale if outage_rate_scale is None else outage_rate_scale
    host = machine_id is not None
    if host and cat is None:
        raise ValueError("host faults need the machine catalogue")
    if host and seed is None:
        seed = node_seed(run_seed, node)
    if outages is None:
        outages = shared_outages(lib, scenario_id, [region], [zone], horizon_s, run_seed, rate_scale=outage_scale)
    events: list[FaultEvent] = []
    used = {scenario_id} if scenario_id else set()
    if host:
        machine = next(m for m in cat["machines"] if m["id"] == machine_id)
        events += host_events(lib, cat, machine, seed, horizon_s, scenario_id, slot=node, rate_scale=rate_scale,
                              permanent=permanent)
    if scenario_id:
        s = lib.get(scenario_id, "scenario")
        used |= {s.get("planned_downtime"), s.get("region_outage")} - {None}
    events += [e for e in outages if affects(e, region, zone)]
    events.sort(key=lambda e: (e.start, e.kind))
    header = {
        "format": FORMAT, "node": node, "role": role, "region": region, "zone": zone, "machine": machine_id,
        "node_seed": seed if host else None, "run_seed": int(run_seed), "scenario": scenario_id,
        "horizon_s": float(horizon_s), "rate_scale": float(rate_scale),
        "outage_rate_scale": float(outage_scale), "permanent": permanent,
        "catalogue_digest": _digest(cat) if host else None,
        "library_hashes": {eid: lib.content_hash(eid) for eid in sorted(used)},
    }
    return {"header": header,
            "events": [{k: v for k, v in asdict(e).items() if k in ("kind", "cause", "start", "duration")}
                       for e in events],
            "actions": actions(events, horizon_s, host=host)}


def regenerate(header: dict[str, Any], lib: FaultLibrary, cat: dict[str, Any] | None) -> dict[str, Any]:
    if header.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} schedule")
    if header["machine"] is not None and _digest(cat) != header["catalogue_digest"]:
        raise ValueError("catalogue differs from the one the schedule was generated from")
    for eid, h in header["library_hashes"].items():
        if lib.content_hash(eid) != h:
            raise ValueError(f"library entry {eid} changed since the schedule was generated")
    return machine_schedule(lib, cat, node=header["node"], role=header["role"], region=header["region"],
                            zone=header["zone"], machine_id=header["machine"], run_seed=header["run_seed"],
                            seed=header["node_seed"], scenario_id=header["scenario"], horizon_s=header["horizon_s"],
                            rate_scale=header["rate_scale"], outage_rate_scale=header.get("outage_rate_scale"),
                            permanent=header["permanent"])


def dumps(schedule: dict[str, Any]) -> str:
    return json.dumps(schedule, indent=1, sort_keys=True) + "\n"


def verify(text: str, lib: FaultLibrary, cat: dict[str, Any] | None) -> bool:
    """Does the saved schedule ``text`` reproduce byte for byte from its header?"""
    return dumps(regenerate(json.loads(text)["header"], lib, cat)) == text
