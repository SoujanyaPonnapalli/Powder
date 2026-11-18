"""No-root safety tests: never run iptables or deploy anything."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[1] / "infra/tidb/election_agent.py"
_SPEC = importlib.util.spec_from_file_location("calibration_fault_agent", _PATH)
A = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(A)


def config(tmp_path, **extra):
    return {"handle": "test-rf3", "peers": ["10.1.0.2", "10.2.0.3"], "log_file": str(tmp_path / "tikv.log"),
            "audit_file": str(tmp_path / "audit.jsonl"), **extra}


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def __call__(self):
        return self.ns


def test_atomic_peer_only_chain_and_idempotent_fault_with_owned_heal(tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=1 if "-C" in cmd else 0)

    c = A.FaultController(config(tmp_path), run=run)
    c.initialize()
    initial = calls[-1][1]["input"]
    assert f"-I INPUT 1 -j {c.chain}" in initial and f"-I OUTPUT 1 -j {c.chain}" in initial
    assert "DROP" not in initial
    fault = c.isolate("trial-1", lease_s=10)
    count = len(calls)
    assert c.isolate("trial-1", lease_s=10) == fault and len(calls) == count
    script = calls[-1][1]["input"]
    assert script.count("COMMIT") == 1
    assert script.count("-j DROP") == 4
    assert "0.0.0.0/0" not in script and "-F INPUT" not in script and "-F OUTPUT" not in script
    assert f"-F {c.chain}" in script
    with pytest.raises(ValueError, match="another trial"):
        c.isolate("trial-2")
    with pytest.raises(ValueError, match="does not own"):
        c.heal("trial-2")
    assert c.active is not None
    c.heal("trial-1")
    assert c.active is None and "DROP" not in calls[-1][1]["input"]
    records = [json.loads(s) for s in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [r["event"] for r in records] == ["initialized", "isolated", "healed"]


def test_local_monotonic_lease_heals_without_controller_even_if_wall_clock_changes(tmp_path):
    wall, mono = Clock(), Clock()
    c = A.FaultController(config(tmp_path, dry_run=True), wall=wall, mono=mono)
    c.initialize()
    fault = c.isolate("trial", lease_s=1)
    wall.ns += 3600_000_000_000
    mono.ns += 999_000_000
    c.tick()
    assert c.active is not None
    mono.ns += 1_000_000
    c.tick()
    assert c.active is None and c.last["reason"] == "lease_expired"
    assert fault["lease_deadline_mono_ns"] == 11_000_000_000


@pytest.mark.parametrize("trial,lease", [("bad\nID", 1), ("", 1), ("x", 0), ("x", 16), ("x", float("nan")), ("x", True)])
def test_rejects_bad_trial_ids_and_unbounded_leases(tmp_path, trial, lease):
    c = A.FaultController(config(tmp_path, dry_run=True))
    with pytest.raises(ValueError):
        c.isolate(trial, lease)
    assert c.active is None


@pytest.mark.parametrize("peers", [[], ["8.8.8.8"], ["not-an-ip"], ["::1"]])
def test_refuses_empty_or_public_peer_scope(tmp_path, peers):
    with pytest.raises(ValueError):
        A.FaultController(config(tmp_path, peers=peers))


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_refuses_ambiguous_dry_run_configuration(tmp_path, value):
    with pytest.raises(ValueError, match="JSON boolean"):
        A.FaultController(config(tmp_path, dry_run=value))


def test_lease_stays_armed_if_restore_times_out_after_possible_kernel_commit(tmp_path):
    wall, mono = Clock(), Clock()
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 4)
        return SimpleNamespace(returncode=0)

    c = A.FaultController(config(tmp_path), run=run, wall=wall, mono=mono)
    with pytest.raises(subprocess.TimeoutExpired):
        c.isolate("uncertain-apply", lease_s=1)
    assert c.active["event"] == "applying" and "apply_error" in c.active
    mono.ns += 1_000_000_000
    c.tick()
    assert c.active is None and c.last["reason"] == "lease_expired"
    assert "DROP" not in calls[-1][1]["input"]


def test_watched_process_identity_is_not_just_a_reused_pid(tmp_path):
    pid = os.getpid()
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    c = A.FaultController(config(tmp_path, dry_run=True, process_pid=pid, process_start_ticks=ticks))
    assert c.state()['process_alive'] is True
    c.process_start_ticks += 1
    assert c.state()['process_alive'] is False


def test_chrony_bound_requires_sync_and_all_error_terms():
    text = "System time     : 0.0002 seconds slow of NTP time\nRoot delay      : 0.0004 seconds\nRoot dispersion : 0.0003 seconds\nLeap status     : Normal\n"
    assert A.chrony_error(text) == pytest.approx(0.0007)
    assert A.chrony_error(text.replace("Normal", "Not synchronised")) is None
    assert A.chrony_error(text.replace("Root dispersion", "Unknown")) is None
    assert A.chrony_error("") is None
