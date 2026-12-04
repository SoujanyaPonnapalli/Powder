"""Run the table updater and the verification worker next to a Powder-mode experiment (live plan §4-§5).

    python -m powder.deploy.powder_agent --handle NAME --targets targets.json [--interval 2]

``targets.json`` holds the fleet targets the placement was solved with (``FleetTargets`` fields: ``capacity``,
``budget``, ``max_unavailability_ppm`` or ``min_single_access``/``min_full_access``). The agent reads the run directory
written by deploy/install (spec, state, ``install/powder/gradients.json``) and talks to the cluster through the same SSH
runner. The executor acts only if the spec's ``oracle.verify_execute`` is true. It never deploys anything.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

from .pd_gradients import GradientTable
from .repair_verify import Certifier, FleetTargets
from .repair_worker import PdApi, RepairWorker
from .spec import ClusterSpec, load_catalogue
from .table_updater import TableUpdater, runner_fetch, runner_push


def load_targets(path: Path) -> FleetTargets:
    doc = json.loads(Path(path).read_text())
    allowed = set(FleetTargets.__dataclass_fields__)
    unknown = set(doc) - allowed
    if unknown:
        raise ValueError(f"unknown fleet target keys: {sorted(unknown)}")
    return FleetTargets(**doc)


def catalogue_certifier(spec: ClusterSpec, *, target_nines: float = 5.0, protocol=None) -> Certifier:
    """MC certification of a placement of catalogue machines under the spec's scenario (region/AZ outages on)."""
    from powder.faults import FaultLibrary
    from powder.faults.election_profiles import measured_raft_protocol
    from powder.faults.mc_scoring import MCScoringConfig, catalogue_batch_sampler
    from powder.simulation import NodeReplacementStrategy

    if spec.fault_scale_outages:
        raise ValueError("the verification MC scales machine faults only; fault_scale_outages is not supported")
    lib = FaultLibrary.load()
    cat, _ = load_catalogue(spec.catalogue)
    protocol = protocol or measured_raft_protocol()
    strategy = NodeReplacementStrategy(failure_timeout=600.0)

    def sampler_for(placement):
        return catalogue_batch_sampler(lib, cat, placement, spec.scenario, spec.catalogue_price, protocol, strategy,
                                       include_region_outages=True, rate_scale=spec.fault_rate_scale)
    return Certifier(sampler_for, MCScoringConfig(target_nines=target_nines))


def run_agent(updater, worker, *, interval_s: float = 2.0, stop: Callable[[], bool] = lambda: False,
              sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print) -> None:
    """Poll both until ``stop()``; an error in one round is logged and the loop continues (PD keeps native fallback)."""
    worker.start()
    while not stop():
        for name, step in (("updater", updater.poll_once), ("worker", worker.poll)):
            try:
                step()
            except Exception as e:  # noqa: BLE001 - keep the experiment running
                log(f"powder agent: {name} error: {e!r}")
        sleep(interval_s)


def build_agent(spec: ClusterSpec, runner, pd_url: str, pd_nodes: list[str], local_table: Path, targets: FleetTargets,
                *, certifier: Certifier | None = None, protocol=None, log: Callable[[str], None] = print):
    table = GradientTable.load(local_table)
    updater = TableUpdater(spec, table, local_table, runner_fetch(runner, "controller", pd_url),
                           runner_push(runner, pd_nodes, spec.powder.table_path), protocol=protocol, log=log)
    worker = RepairWorker(spec, PdApi(runner, "controller", pd_url), targets, certifier or catalogue_certifier(spec),
                          {}, log=log)
    return updater, worker


def main(argv: list[str] | None = None) -> None:
    import argparse

    from .cli import load_run_spec, ssh_runner_factory
    from .install import hosts_from_state, pd_url
    from .rundir import DEFAULT_ROOT, RunDir
    from .spec import plan_nodes

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--handle", required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args(argv)
    rundir = RunDir(a.root, a.handle)
    spec = load_run_spec(rundir)
    state = rundir.load_state()
    runner = ssh_runner_factory(rundir)(state)
    hosts = hosts_from_state(state)
    updater, worker = build_agent(spec, runner, pd_url(spec, hosts),
                                  sorted(n.name for n in plan_nodes(spec) if n.role == "pd"),
                                  rundir.install_dir / "powder" / "gradients.json", load_targets(a.targets))
    run_agent(updater, worker, interval_s=a.interval)


if __name__ == "__main__":
    main()
