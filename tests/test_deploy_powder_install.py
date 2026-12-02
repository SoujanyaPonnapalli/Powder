"""Powder-mode install stage against a fake runner and PD API (live plan §3-§4)."""

from __future__ import annotations

import hashlib
import json
import re

import pytest

from powder.deploy import spec as S
from powder.deploy import topology as T
from powder.deploy.install import InstallError
from powder.deploy.powder_install import STOCK_SETTINGS, install_powder, powder_settings, rollback_powder
from powder.deploy.rundir import RunDir
from powder.simulation import Exponential, RaftLikeProtocol
from tests.test_deploy_catalogue_spec import doc
from tests.test_deploy_live_table import ids, regions_doc, stores_doc

PROTOCOL = RaftLikeProtocol(election_time_dist=Exponential(0.2))


def powder_spec():
    d = doc()
    d["oracle"] = {"enabled": True}
    return S.parse_spec(d)


class FakePD:
    """Answers the curl commands the stage sends to the controller and keeps the files it puts on PD hosts."""

    def __init__(self, spec, git_hash="4ecadf2-powder-5ff0f5b19fdb"):
        n = ids(spec)
        self.spec, self.git_hash = spec, git_hash
        self.stores = stores_doc(spec)
        self.regions = regions_doc([(n["tikv-1"], n["tikv-3"], n["tikv-5"]),
                                    (n["systikv-1"], n["systikv-2"], n["systikv-3"])])
        self.config = {"schedule": {"powder-gradient-table": "", "powder-disable-better-location": "false"},
                       "replication": {"isolation-level": "region"}}
        self.files: dict[tuple[str, str], bytes] = {}
        self.calls: list[tuple[str, str]] = []
        self.serve_model = None

    def put(self, node, local, remote, timeout=600):
        self.calls.append((node, f"put {remote}"))
        self.files[(node, remote)] = local.read_bytes()

    def run(self, node, command, timeout=600, check=True):
        self.calls.append((node, command))
        out = ""
        if m := re.search(r"--data '(.*)' \S+/pd/api/v1/config$", command):
            for k, v in json.loads(m.group(1)).items():
                section, key = k.split(".", 1)
                self.config[section][key] = v
        elif command.startswith("curl -fsS"):
            path = command.split("2379", 1)[1]
            if path == "/pd/api/v1/status":
                out = json.dumps({"git_hash": self.git_hash})
            elif path == "/pd/api/v1/stores":
                out = json.dumps(self.stores)
            elif path == "/pd/api/v1/regions":
                out = json.dumps(self.regions)
            elif path == "/pd/api/v1/config":
                out = json.dumps(self.config)
            elif path == "/pd/api/v1/powder/pending-placements":
                table = self.files.get(("pd-1", self.spec.powder.table_path))
                model = self.serve_model or (json.loads(table)["model_id"] if table else "")
                out = json.dumps({"model_id": model, "pending": []})
        elif command.startswith("mv -f "):
            src, dst = command.split()[2:4]
            self.files[(node, dst)] = self.files.pop((node, src))
        elif command.startswith("sha256sum "):
            out = hashlib.sha256(self.files[(node, command.split()[1])]).hexdigest() + "  x\n"
        return type("R", (), {"stdout": out, "returncode": 0})()


def hosts(spec):
    return {n.name: T.Host(n.name, f"10.0.1.{i}", n.region, n.region + "a")
            for i, n in enumerate(S.plan_nodes(spec), 1)}


@pytest.fixture
def tarball(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    tar = build / "pd-powder-bad3d5e5eddc.tar.gz"
    tar.write_bytes(b"binary")
    (build / "build.json").write_text(json.dumps({"tarball": tar.name, "binary_sha256": "bad3d5e5eddc",
                                                  "patch_sha256": "5ff0f5b19fdb"}))
    return tar


def test_install_patches_pd_pushes_the_table_and_switches_to_powder_mode(tmp_path, tarball):
    spec = powder_spec()
    pd, rundir = FakePD(spec), RunDir(tmp_path, spec.handle)
    result = install_powder(spec, rundir, pd, hosts(spec), protocol=PROTOCOL, tarball=tarball, log=lambda m: None)
    assert any("patch CatalogueTest" in c and "-R pd" in c for _, c in pd.calls)
    for node in ("pd-1", "pd-2", "pd-3"):
        assert pd.files[(node, spec.powder.table_path)] == result.local_table.read_bytes()
    assert pd.config["schedule"]["powder-gradient-table"] == spec.powder.table_path
    assert pd.config["replication"]["isolation-level"] == ""
    manifest = json.loads(rundir.manifest_path.read_text())["powder"]
    assert manifest["mode"] == "powder" and manifest["model_id"] == result.table.model_id
    assert manifest["settings"] == powder_settings(spec.powder.table_path)
    assert {e.placement for e in result.table.slots} and result.pd_nodes == ["pd-1", "pd-2", "pd-3"]


def test_install_refuses_an_unpatched_pd_or_a_wrong_model(tmp_path, tarball):
    spec = powder_spec()
    with pytest.raises(InstallError, match="not the Powder build"):
        install_powder(spec, RunDir(tmp_path, spec.handle), FakePD(spec, git_hash="4ecadf2"), hosts(spec),
                       protocol=PROTOCOL, tarball=tarball, log=lambda m: None)
    pd = FakePD(spec)
    pd.serve_model = "something-else"
    with pytest.raises(InstallError, match="serves model"):
        install_powder(spec, RunDir(tmp_path, spec.handle), pd, hosts(spec), protocol=PROTOCOL, tarball=tarball,
                       log=lambda m: None)


def test_rollback_restores_stock_settings(tmp_path):
    spec = powder_spec()
    pd, rundir = FakePD(spec), RunDir(tmp_path, spec.handle)
    pd.config["schedule"]["powder-gradient-table"] = spec.powder.table_path
    rollback_powder(spec, rundir, pd, hosts(spec), log=lambda m: None)
    assert pd.config["schedule"]["powder-gradient-table"] == ""
    assert pd.config["replication"]["isolation-level"] == STOCK_SETTINGS["replication.isolation-level"]
    assert json.loads(rundir.manifest_path.read_text())["powder"]["mode"] == "stock"


def test_powder_mode_needs_a_catalogue_spec_and_drops_isolation_level():
    d = doc()
    d["oracle"] = {"enabled": True, "max_moves_per_wave": -1}
    with pytest.raises(S.SpecError, match="max_moves_per_wave"):
        S.parse_spec(d)
    spec = powder_spec()
    topo = T.topology_dict(spec, hosts(spec))
    assert "replication.isolation-level" not in topo["server_configs"]["pd"]
    stock = S.parse_spec(doc())
    assert T.topology_dict(stock, hosts(stock))["server_configs"]["pd"]["replication.isolation-level"] == "region"
