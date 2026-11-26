"""Synthetic offline checks of the six-fault mode; no AWS calls or processes."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from powder.deploy import election_fleet as F
from powder.deploy.state import InstanceRecord

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("election_wakeup_launcher_under_test",
                                            ROOT / "infra/tidb/run_election_calibration.py")
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


def test_diagnostic_dry_run_and_missing_consent_never_construct_clients(monkeypatch, capsys):
    monkeypatch.setattr(R.aws, "Clients", lambda: pytest.fail("must not contact AWS"))
    with pytest.raises(SystemExit):
        R.main(["--wakeup-check"])
    assert R.main(["--wakeup-check", "--dry-run"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["instances"] == 4 and p["trials_per_rf"] == 6
    assert p["max_hours"] == 1 and p["hibernate_regions"] is False


def runtime_config():
    return {"raftstore": {"hibernate-regions": False, "raft-base-tick-interval": "100ms",
                          "raft-heartbeat-ticks": 2, "raft-election-timeout-ticks": 10,
                          "raft-min-election-timeout-ticks": 10, "raft-max-election-timeout-ticks": 20,
                          "raft-store-max-leader-lease": "900ms", "prevote": True},
            "server": {"grpc-keepalive-time": "10s", "grpc-keepalive-timeout": "3s"}}


@pytest.mark.parametrize("bad", [None, "hibernate", "timeout", "bool-as-int", "missing"])
def test_runtime_gate_checks_all_voters_and_unchanged_transport(tmp_path, monkeypatch, bad):
    state = SimpleNamespace(instances={f"rf3-v{i}": None for i in range(1, 4)})
    seen = []
    def run(node, command, **kwargs):
        seen.append(node)
        assert "?full=true" in command
        cfg = runtime_config()
        if node == "rf3-v3":
            if bad == "hibernate":
                cfg["raftstore"]["hibernate-regions"] = True
            elif bad == "timeout":
                cfg["server"]["grpc-keepalive-timeout"] = "1s"
            elif bad == "bool-as-int":
                cfg["raftstore"]["hibernate-regions"] = 0
            elif bad == "missing":
                del cfg["raftstore"]["prevote"]
        return SimpleNamespace(returncode=0, stdout=json.dumps(cfg))
    monkeypatch.setattr(R, "runner_for", lambda *_: SimpleNamespace(run=run))
    if bad:
        with pytest.raises(ValueError, match="differs"):
            R.verify_runtime_configs(state, tmp_path)
    else:
        assert len(R.verify_runtime_configs(state, tmp_path)) == 3
    assert seen == ["rf3-v1", "rf3-v2", "rf3-v3"]


def test_phase_uses_only_selected_rf_and_bounded_remote_command(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(R.futures, "ThreadPoolExecutor", lambda *_: pytest.fail("single cohort must stay interruptible"))
    def run(node, command, **kwargs):
        calls.append(node)
        assert "10m" in command and "--target 6" in command
        assert kwargs["timeout"] == 700
        return SimpleNamespace(returncode=0, stdout="synthetic", stderr="")
    def get(node, remote, dest):
        assert node == "rf3-ctl"
        dest.write_text(json.dumps({"rf": 3, "completed": 6}))
    monkeypatch.setattr(R, "runner_for", lambda *_: SimpleNamespace(run=run, get=get))
    assert R.run_phase(None, tmp_path, 6, rfs=(3,), timeout_minutes=10) == [{"rf": 3, "completed": 6}]
    assert calls == ["rf3-ctl"]


def test_short_setup_is_serial_and_aborts_without_waiting_for_other_workers(monkeypatch):
    monkeypatch.setattr(R.futures, "ThreadPoolExecutor", lambda *_: pytest.fail("short setup must not spawn workers"))
    seen = []
    def operation(item):
        seen.append(item)
        raise TimeoutError("synthetic deadline")
    with pytest.raises(TimeoutError, match="synthetic deadline"):
        R.setup_map(operation, [1, 2, 3], max_minutes=60, workers=3)
    assert seen == [1]


@pytest.mark.parametrize("fail_at", [None, "deploy", "config", "trials"])
@pytest.mark.parametrize("wakeup", [True, False])
def test_main_obeys_selected_scope_and_cleans_every_outcome(tmp_path, monkeypatch, fail_at, wakeup):
    handle = "electcal-synthetic-timing-check"
    build, probe = tmp_path / "build", tmp_path / "probe"
    build.mkdir()
    probe.write_text("synthetic-not-executable")
    cloud, calls = {}, []
    minutes, instances = (60, 4) if wakeup else (400, 18)
    ec2 = SimpleNamespace(describe_network_interfaces=lambda **_: {"NetworkInterfaces": []},
                          describe_volumes=lambda **_: {"Volumes": []})
    monkeypatch.setattr(R.aws, "Clients", lambda: SimpleNamespace(ec2=lambda _: ec2))
    monkeypatch.setattr(R, "validate_build", lambda _: {"binary_sha256": "synthetic"})
    monkeypatch.setattr(R.subprocess, "run", lambda *_, **__: SimpleNamespace(stdout="synthetic-commit\n"))
    def discover(_clients, regions, *, handle):
        assert handle == "electcal-synthetic-timing-check" and tuple(regions) == F.REGIONS
        return dict(cloud)
    def teardown(_clients, owned):
        assert owned.handle == handle
        calls.append("teardown")
        count = sum(len(r.instances) for r in owned.regions.values())
        cloud.clear()
        return {"deleted": {"instances": count}, "errors": []}
    monkeypatch.setattr(R.teardown, "discover", discover)
    monkeypatch.setattr(R.teardown, "teardown_run", teardown)
    def deploy(ctx, root, plans, *, max_minutes):
        calls.append("deploy")
        first = calls.count("deploy") == 1
        assert len(plans) == (4 if first else 14)
        assert all(n.name.startswith("rf3-") is first for n in plans)
        assert max_minutes == minutes
        owned = cloud.setdefault(handle, R.teardown.RunResources(handle))
        for node in plans:
            ctx.state.instances[node.name] = InstanceRecord(node.name, node.role, node.region, node.instance_type)
            owned.region(node.region).instances.append({"id": "synthetic", "state": "running"})
        ctx.save()
        if fail_at == "deploy":
            raise RuntimeError("synthetic deploy failure")
    def preflight(_ctx, plans):
        assert len(plans) == instances
    def setup(_ctx, _root, rf, _build, _probe, *, max_minutes, observer_mode='legacy'):
        assert rf in ((3,) if wakeup else (3, 5, 7)) and max_minutes == minutes
        assert observer_mode == ('legacy' if wakeup else 'batched-snapshot-v1')
        return {"rf": rf, "nodes": [], "controller": f"rf{rf}-ctl"}
    def verify(_state, _root, rf=3):
        calls.append("config")
        if fail_at == "config":
            raise RuntimeError("synthetic config failure")
        return {f"synthetic-rf{rf}": runtime_config()}
    def phase(_state, _root, target, *, rfs=tuple(F.PLACEMENTS), timeout_minutes=F.FULL_PHASE_MINUTES):
        calls.append("trials")
        if wakeup:
            assert target == 6 and rfs == (3,) and timeout_minutes == 10
        else:
            assert rfs == (3, 5, 7)
            assert (target, timeout_minutes) in ((30, 15), (3000, 370))
        if fail_at == "trials":
            raise RuntimeError("synthetic trial failure")
        return [{"rf": rf, "completed": target, "mean_cycle_s": 6} for rf in rfs]
    def collect(_state, _root, *, diagnostics):
        assert diagnostics is (wakeup or fail_at is not None)
        calls.append("collect")
    monkeypatch.setattr(R, "deploy", deploy)
    monkeypatch.setattr(R, "live_preflight", preflight)
    monkeypatch.setattr(R, "setup_cohort", setup)
    monkeypatch.setattr(R, "verify_runtime_configs", verify)
    monkeypatch.setattr(R, "run_phase", phase)
    monkeypatch.setattr(R, "collect_available", collect)
    monkeypatch.setattr(R, "runner_for", lambda *_: SimpleNamespace(run=lambda *a, **k:
                        SimpleNamespace(returncode=0, stdout="synthetic-ready", stderr="")))
    scope = (["--wakeup-check", "--prior-spend-estimate-usd", "9"] if wakeup else
             ["--max-minutes", "400", "--observer-mode", "batched-snapshot-v1", "--prior-spend-estimate-usd", "13"])
    args = scope + ["--yes", "--handle", handle,
            "--build-dir", str(build), "--probe", str(probe), "--out-root", str(tmp_path / "runs")]
    if fail_at:
        with pytest.raises(RuntimeError, match="synthetic"):
            R.main(args)
    else:
        assert R.main(args) == 0
    assert not cloud and calls[-2:] == ["collect", "teardown"]
    assert calls.count("deploy") == (1 if wakeup or fail_at in ("deploy", "config") else 2)
    root = tmp_path / "runs" / handle
    meta = json.loads((root / "manifest.json").read_text())
    assert meta["plan"]["instances"] == instances and meta["cleanup_verified"] is True
    assert meta["status"] == ("failed_or_partial" if fail_at else "wakeup_check_completed" if wakeup else "measurement_completed")
    if not wakeup:
        assert meta["budget_envelope"]["estimated_total_ceiling_usd"] == pytest.approx(99.32)  # 400-min scenario
        assert meta["plan"]["observer_mode"] == "batched-snapshot-v1" and meta["plan"]["max_minutes"] == 400
    assert json.loads((root / "cleanup.json").read_text())["verified"] is True


def test_wakeup_check_refuses_full_study_overrides(monkeypatch):
    monkeypatch.setattr(R.aws, "Clients", lambda: pytest.fail("must not contact AWS"))
    for extra in (["--max-minutes", "400"], ["--observer-mode", "batched-snapshot-v1"]):
        with pytest.raises(SystemExit):
            R.main(["--wakeup-check", "--dry-run", *extra])


def test_full_study_refuses_an_unaffordable_or_unapproved_lifetime(monkeypatch, tmp_path):
    monkeypatch.setattr(R.aws, "Clients", lambda: pytest.fail("must not contact AWS"))
    for extra in (["--max-minutes", "841"], ["--max-minutes", "59"]):
        with pytest.raises(SystemExit):
            R.main(["--dry-run", *extra])
    probe = tmp_path / "probe"; probe.write_text("synthetic")
    with pytest.raises(ValueError, match="exceed"):
        R.main(["--yes", "--prior-spend-estimate-usd", "24", "--build-dir", str(tmp_path),
                "--probe", str(probe), "--handle", "electcal-synthetic-over-budget"])
