"""Install stage for Powder mode (docs/plans/tidb-pd-gradient-live.md §3-§4), after the cluster health gate.

1. ``tiup cluster patch -R pd`` with the patched PD tarball (``infra/tidb/build_pd_powder.sh``); check the version.
2. Build the gradient table from the live stores and Regions (every Region, system Regions included).
3. Copy it to the same path on every PD host (atomic rename) and check its SHA-256 there.
4. Switch PD to Powder mode with PD's config API (persisted in PD's etcd for all members, no restart):
   the table path, ``fixBetterLocation`` off, ``isolation-level`` unset.
5. Check that PD serves the table's model ID; record binary, table and settings in the run manifest.

``rollback_powder`` restores stock behaviour: the table path cleared, the location settings back, and (optionally) the
official PD binary patched back in. Nothing here runs unless the caller does; deploys cost money (CLAUDE.md).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .install import CONTROLLER_HOME, InstallError, _tiup, pd_url, pinned_versions
from .placement import rule_bundles
from .topology import LOCATION_LABELS
from .live_table import build_live_table
from .pd_gradients import GradientTable, write_table
from .remote import Runner
from .rundir import RunDir
from .spec import ClusterSpec, plan_nodes
from .table_updater import TableUpdater, runner_fetch, runner_push
from .topology import Host

ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "outputs" / "tidb" / "pd-builds"


def powder_settings(table_path: str) -> dict[str, str]:
    return {"schedule.powder-gradient-table": table_path, "schedule.powder-disable-better-location": "true",
            "replication.isolation-level": ""}


STOCK_SETTINGS = {"schedule.powder-gradient-table": "", "schedule.powder-disable-better-location": "false",
                  "replication.isolation-level": "region"}


def latest_build(builds: Path = BUILDS) -> tuple[Path, dict]:
    """Newest ``build_pd_powder.sh`` output: (tarball, build.json)."""
    dirs = sorted(d for d in builds.glob("*") if (d / "build.json").is_file())
    if not dirs:
        raise InstallError(f"no patched PD build under {builds}; run infra/tidb/build_pd_powder.sh")
    info = json.loads((dirs[-1] / "build.json").read_text())
    return dirs[-1] / info["tarball"], info


def _build_info(tarball: Path) -> dict:
    info_path = tarball.parent / "build.json"
    info = json.loads(info_path.read_text()) if info_path.is_file() else {}
    if info.get("tarball") not in (None, tarball.name):
        raise InstallError(f"{tarball} does not match {info_path}")
    return info


def _post_config(runner: Runner, pd: str, settings: dict[str, str], *, check: bool = True) -> str:
    """POST to PD's config API; returns PD's reply. ``check`` raises with PD's message if it did not apply."""
    body = json.dumps(settings).replace("'", "'\\''")
    reply = runner.run("controller", f"curl -s -X POST -H 'Content-Type: application/json' --data '{body}' "
                                     f"{pd}/pd/api/v1/config", timeout=60).stdout.strip()
    if check and "updated" not in reply:
        raise InstallError(f"PD rejected {settings}: {reply}")
    return reply


def _post_rules(runner: Runner, pd: str, rundir: RunDir, spec: ClusterSpec, data_isolation: str) -> bool:
    """Re-post the system/user placement-rule bundle with ``data_isolation`` on user data (the install pins it when
    the system data is placed; switching modes must change it too). False if the run never pinned system data."""
    manifest = json.loads(rundir.manifest_path.read_text()) if rundir.manifest_path.exists() else {}
    first_user = manifest.get("first_user_table_id")
    if not first_user:
        return False
    rules = rule_bundles(int(first_user), spec.replication_factor, LOCATION_LABELS + ["machine_class"],
                         data_isolation=data_isolation)
    path = rundir.install_dir / f"placement-rules-{data_isolation or 'none'}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules, indent=1))
    runner.put("controller", path, f"{CONTROLLER_HOME}/{path.name}")
    runner.run("controller", f"cd {CONTROLLER_HOME} && curl -sf -X POST -H 'Content-Type: application/json' "
                             f"--data @{path.name} {pd}/pd/api/v1/config/placement-rule", timeout=60)
    return True


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class PowderInstall:
    table: GradientTable
    local_table: Path
    pd_nodes: list[str]
    pd_url: str

    def updater(self, spec: ClusterSpec, runner: Runner, *, protocol=None, workers: int = 1,
                log: Callable[[str], None] = print) -> TableUpdater:
        return TableUpdater(spec, self.table, self.local_table, runner_fetch(runner, "controller", self.pd_url),
                            runner_push(runner, self.pd_nodes, spec.powder.table_path), protocol=protocol,
                            workers=workers, log=log)


def install_powder(spec: ClusterSpec, rundir: RunDir, runner: Runner, hosts: dict[str, Host], *,
                   log: Callable[[str], None] = print, protocol=None, workers: int = 1,
                   tarball: Path | None = None) -> PowderInstall:
    if not spec.oracle_enabled or not spec.uses_catalogue:
        raise InstallError("Powder mode needs oracle.enabled and a catalogue spec")
    cluster_v = pinned_versions()["cluster"]
    tarball = Path(tarball or spec.powder.pd_tarball or latest_build()[0])
    if not tarball.is_absolute():
        tarball = ROOT / tarball
    info = _build_info(tarball)
    pd = pd_url(spec, hosts)
    pd_nodes = sorted(n.name for n in plan_nodes(spec) if n.role == "pd")
    fetch = runner_fetch(runner, "controller", pd)

    log(f"[{spec.handle}] patching PD with {tarball.name}")
    runner.put("controller", tarball, f"{CONTROLLER_HOME}/pd-powder.tar.gz")
    runner.run("controller", _tiup(cluster_v, f"patch {spec.handle} {CONTROLLER_HOME}/pd-powder.tar.gz -R pd "
                                              f"--overwrite --yes"), timeout=1800)
    status = fetch("/pd/api/v1/status")
    if "-powder-" not in str(status.get("git_hash", "")):
        raise InstallError(f"PD still reports {status.get('git_hash')!r}, not the Powder build")

    log(f"[{spec.handle}] building the gradient table from the live cluster")
    table = build_live_table(spec, fetch("/pd/api/v1/stores"), fetch("/pd/api/v1/regions"), protocol=protocol,
                             workers=workers)
    local = rundir.install_dir / "powder" / "gradients.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    write_table(table, local)
    remote_dir = str(Path(spec.powder.table_path).parent)
    for node in pd_nodes:
        runner.run(node, f"sudo mkdir -p {remote_dir} && sudo chown $(id -un) {remote_dir} && sudo chmod 755 {remote_dir}",
                   timeout=60)
    runner_push(runner, pd_nodes, spec.powder.table_path)(local)
    want = _sha256(local)
    for node in pd_nodes:
        got = runner.run(node, f"sha256sum {spec.powder.table_path}", timeout=60).stdout.split()[0]
        if got != want:
            raise InstallError(f"{node}: gradient table checksum {got} != {want}")

    log(f"[{spec.handle}] switching PD to Powder mode")
    settings = powder_settings(spec.powder.table_path)
    schedule = {k: v for k, v in settings.items() if k.startswith("schedule.")}
    _post_config(runner, pd, schedule)
    rules_updated = _post_rules(runner, pd, rundir, spec, data_isolation="")
    # With placement rules, PD applies replication.* through its default rule, which the run's bundle replaces, and
    # may refuse the change; the rules' own isolation levels are what PD uses then (re-posted above).
    replication = {k: v for k, v in settings.items() if k.startswith("replication.")}
    reply = _post_config(runner, pd, replication, check=not rules_updated)
    cfg = fetch("/pd/api/v1/config")
    got_cfg = {"schedule.powder-gradient-table": cfg["schedule"].get("powder-gradient-table"),
               "schedule.powder-disable-better-location": str(cfg["schedule"].get("powder-disable-better-location")).lower(),
               "replication.isolation-level": cfg["replication"].get("isolation-level")}
    expected = dict(settings)
    if rules_updated and "updated" not in reply:
        expected["replication.isolation-level"] = got_cfg["replication.isolation-level"]
    if got_cfg != expected:
        raise InstallError(f"PD config is {got_cfg}, expected {expected}")
    served = fetch("/pd/api/v1/powder/pending-placements").get("model_id")
    if served != table.model_id:
        raise InstallError(f"PD serves model {served!r}, expected {table.model_id}")
    rundir.update_manifest(powder={
        "mode": "powder", "pd_tarball": tarball.name, "pd_binary_sha256": info.get("binary_sha256"),
        "pd_patch_sha256": info.get("patch_sha256"), "pd_git_hash": status.get("git_hash"),
        "model_id": table.model_id, "table_sha256": want, "table_path": spec.powder.table_path,
        "placements": len({e.placement for e in table.slots}), "settings": settings,
        "placement_rules_isolation": "" if rules_updated else "unchanged (system data not pinned)",
        "replication_isolation_reply": reply})
    log(f"[{spec.handle}] Powder mode on: model {table.model_id}, {len(table.slots)} entries")
    return PowderInstall(table, local, pd_nodes, pd)


def rollback_powder(spec: ClusterSpec, rundir: RunDir, runner: Runner, hosts: dict[str, Host], *,
                    official_tarball: Path | None = None, log: Callable[[str], None] = print) -> None:
    """Back to stock mode. With ``official_tarball`` (e.g. the pinned pd-v8.5.8 package), also restore the binary."""
    pd = pd_url(spec, hosts)
    _post_config(runner, pd, {k: v for k, v in STOCK_SETTINGS.items() if k.startswith("schedule.")})
    rules = _post_rules(runner, pd, rundir, spec, data_isolation="region")
    _post_config(runner, pd, {k: v for k, v in STOCK_SETTINGS.items() if k.startswith("replication.")}, check=not rules)
    if official_tarball is not None:
        cluster_v = pinned_versions()["cluster"]
        runner.put("controller", Path(official_tarball), f"{CONTROLLER_HOME}/pd-official.tar.gz")
        runner.run("controller", _tiup(cluster_v, f"patch {spec.handle} {CONTROLLER_HOME}/pd-official.tar.gz -R pd "
                                                  f"--overwrite --yes"), timeout=1800)
    rundir.path.mkdir(parents=True, exist_ok=True)
    rundir.update_manifest(powder={"mode": "stock", "settings": STOCK_SETTINGS,
                                   "binary_restored": official_tarball is not None})
    log(f"[{spec.handle}] Powder mode off")
