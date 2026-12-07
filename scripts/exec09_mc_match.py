#!/usr/bin/env python3
"""Joint Monte Carlo of the exec #9 deployments, configured like the live runs (docs/plans/exec-09-mc-match.md).

    python3 scripts/exec09_mc_match.py outputs/tidb/GoldenFalcon outputs/tidb/QuietOtter --runs 500000

Per run directory: the placement at load start (each partition's voters, from the experiment's PD snapshots via
``scripts/verify_live_placement.py``'s mapping), every machine's faults exactly as the failure emulator injected them
(catalogue hazard curves x the spec's fault-rate scale on the real time axis; planned downtime as the emulator's
periodic process; region/AZ/global outages unscaled), the 10 s-timeout election law, a restart delay measured from
the run's TiKV logs, and the run's own 12 h window -- with a different seed. Writes ``outputs/exec09-mc-match/<handle>.json``
with the joint estimate next to the run's log-derived, client and prober averages.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.deploy import collect  # noqa: E402
from powder.deploy.spec import load_catalogue, parse_spec  # noqa: E402
from powder.faults import FaultLibrary  # noqa: E402
from powder.faults import catalogue as C  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.dists import from_spec  # noqa: E402
from powder.faults.election_profiles import timeout_scaled_raft_protocol  # noqa: E402
from powder.faults.emulation import _scaled_planned, scaled_machine  # noqa: E402
from powder.faults.joint_mc import joint_availability  # noqa: E402
from powder.faults.planned_downtime import _gap_bound  # noqa: E402
from powder.faults.schema import pick  # noqa: E402
from powder.simulation import NodeReplacementStrategy  # noqa: E402
from powder.simulation.distributions import Constant  # noqa: E402
from scripts.verify_live_placement import partition_placements  # noqa: E402

#: median TiKV process start -> "TiKV is ready to serve" over the 74 restarts of the exec #9 logs (2026-12-05)
RESTART_DELAY_S = 2.67
INSTANT_REPLAY = Constant(1e12)        # log catch-up after a restart is near-instant (TiKV serves once caught up)
FAILURE_TIMEOUT_S = 600.0              # PD max-store-down-time 10 m in the exec #9 specs


class _Machine:
    def __init__(self, node_config):
        self.node_config = node_config


def machine_configs(spec, cat, lib, horizon_s: float, machines) -> dict:
    """Engine node configs of ``machines`` as the emulator injected them over ``horizon_s``."""
    sc = lib.get(spec.scenario, "scenario")
    prof = _scaled_planned(lib.get(sc["planned_downtime"], "planned_downtime"), spec.fault_rate_scale)
    if prof.get("phase", "equilibrium") != "equilibrium":
        raise ValueError("the emulator only supports the equilibrium planned phase")
    period = from_spec(prof["period"])
    duration = from_spec(pick(prof["duration"], sc.get("level", "central"), "duration"))
    by_id = {m["id"]: m for m in cat["machines"]}
    out = {}
    for mid in sorted(machines):
        m = scaled_machine(by_id[mid], spec.fault_rate_scale)
        cfg = C.node_config(m, horizon_h=horizon_s / 3600.0, planned=[], system=sc.get("system"),
                            time_varying=True, cost_per_hour=C.machine_price(m, spec.catalogue_price) or 0.0)
        out[mid] = _Machine(dataclasses.replace(cfg, planned_period=period, planned_duration=duration,
                                                planned_gap_max=_gap_bound(period), restart_delay=RESTART_DELAY_S,
                                                log_replay_rate_dist=INSTANT_REPLAY))
    return out


def measured(exp: Path) -> dict:
    s = json.loads((exp / "summary.json").read_text())
    la, wl, pr = s["log_availability"]["overall"], s["workload"]["overall"], s["probe"]["aggregate"]
    return {"log_mean_unavailability": la["mean_partition_unavailability"],
            "log_worst_partition_unavailability": la["worst_partition_unavailability"],
            "client_unavailability": wl["unavailability"], "client_requests": wl["total"],
            "probe_mean_unavailability_all": pr["mean_unavailability_all"],
            "probe_mean_unavailability_any": pr["mean_unavailability_any"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--runs", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=1009)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "exec09-mc-match")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    lib = FaultLibrary.load()
    protocol = timeout_scaled_raft_protocol(10.0)
    strategy = NodeReplacementStrategy(failure_timeout=FAILURE_TIMEOUT_S)
    for rd in a.run_dirs:
        exp = sorted(p for p in (rd / "experiments").iterdir() if p.is_dir())[-1]
        spec = parse_spec(rd / "spec.yaml")
        cat = load_catalogue(spec.catalogue)[0]
        cfg = json.loads((exp / "config.json").read_text())["experiment"]
        table_id = int(json.loads((exp / "prepare.json").read_text())["table_id"])
        keys, buckets = int(cfg["workload"]["keys"]), int(cfg["workload"]["regions_target"])
        series, _ = collect.load_snapshots(exp / "pd" / "snapshots")
        t0, t1 = collect._window(exp, [])
        slot_machine = {s.name: s.machine for s in spec.slots + spec.system_slots}
        machine_of_store = {sid: slot_machine[s.host] for m in series.maps for sid, s in m.stores.items()
                            if s.host in slot_machine}
        start = next((m for m in series.maps if m.ts >= t0), series.maps[0])
        placements = partition_placements(start, table_id, keys, buckets, machine_of_store)
        horizon = t1 - t0
        by_id = machine_configs(spec, cat, lib, horizon, {m for p in placements for m in p})
        network = scenario_network_config(lib, spec.scenario).as_network_config(engine=True)
        t = time.time()
        mc = joint_availability(placements, [], by_id, protocol, strategy, horizon, network, runs=a.runs,
                                threads=a.threads, seed=a.seed)
        meas = measured(exp)
        res = {"handle": rd.name, "experiment": exp.name, "horizon_s": horizon, "fault_rate_scale": spec.fault_rate_scale,
               "run_seed": spec.seed, "mc_seed": a.seed, "runs": mc["runs"], "seconds": time.time() - t,
               "model": {"election": protocol.election_time_dist.source, "restart_delay_s": RESTART_DELAY_S,
                         "failure_timeout_s": FAILURE_TIMEOUT_S, "planned": "periodic, emulator law",
                         "outages": "scenario rates, unscaled"},
               "placements": placements,
               "mc_unavailability": 1 - mc["user_availability"], "mc_se": mc["user_se"],
               "mc_per_partition_unavailability": [1 - x for x in mc["per_user_availability"]],
               "mc_all_partitions_up": mc["all_users_up"], **meas}
        (a.out / f"{rd.name}.json").write_text(json.dumps(res, indent=1) + "\n")
        u, se = res["mc_unavailability"], res["mc_se"]
        print(f"{rd.name}: MC {u:.3e} +- {se:.1e} ({res['runs']} runs, {res['seconds']:.0f}s) | log {meas['log_mean_unavailability']:.3e}"
              f" | client {meas['client_unavailability']:.3e} | probe {meas['probe_mean_unavailability_all']:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
