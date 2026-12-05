"""Offline checks of the 24 h ping-pair launcher and sampler; never contact AWS."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = load("pingpair_launcher_under_test", "infra/tidb/run_pingpair.py")
S = load("pingpair_sampler_under_test", "infra/tidb/pingpair/sampler.py")


def test_plan_is_virginia_ohio_i4i_with_bounded_cost(capsys, monkeypatch):
    monkeypatch.setattr(R.aws, "Clients", lambda: pytest.fail("dry run must not contact AWS"))
    assert R.main(["--dry-run"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["nodes"] == {"pp-a": "us-east-1", "pp-b": "us-east-2"} and p["type"] == "i4i.2xlarge"
    assert p["hours"] == 24 and p["backstop_h"] == 26
    assert p["max_compute_usd"] == pytest.approx(2 * 0.686 * 26)
    with pytest.raises(SystemExit):
        R.main([])                      # billable without --yes
    for bad in ("0", "25", "-1"):
        with pytest.raises(SystemExit):
            R.main(["--dry-run", "--hours", bad])


def test_boot_script_installs_backstop_and_quiets_host_before_packages():
    script = R.user_data()
    assert "stress-ng" not in script
    apt = script.index("apt-get update")
    assert script.index("shutdown -h +1560") < script.index("apt-daily-upgrade.timer") < apt
    assert "$nrconf{restart} = 'l';" in script and "169.254.169.123" in script
    assert script.index("pingpair-bootstrap.done") > apt


def test_units_restart_on_failure_and_reject_injection():
    text = R.unit("powder-pingpair", "/x/pingpair run --name a")
    assert "Restart=on-failure" in text and "User=ubuntu" in text
    with pytest.raises(ValueError):
        R.unit("other", "/bin/true")
    with pytest.raises(ValueError):
        R.unit("powder-pingpair-x", "/bin/true\nExecStart=/evil")


def test_sampler_parses_chrony_signs_and_ena_counters(monkeypatch):
    tracking = ("Reference ID    : A9FEA97B (169.254.169.123)\nSystem time     : 0.000012000 seconds slow of NTP time\n"
                "Last offset     : +0.000001000 seconds\nRoot delay      : 0.000300000 seconds\n"
                "Root dispersion : 0.000200000 seconds\nLeap status     : Normal\n")
    ethtool = "NIC statistics:\n     bw_in_allowance_exceeded: 0\n     pps_allowance_exceeded: 17\n"
    monkeypatch.setattr(S, "run", lambda *cmd: tracking if cmd[0] == "chronyc" else ethtool)
    c = S.chrony()
    assert c["system_time_s"] == pytest.approx(-1.2e-5) and c["root_dispersion_s"] == pytest.approx(2e-4)
    assert c["leap"] == "Normal" and c["reference"] == "A9FEA97B"
    assert S.ena("ens5") == {"bw_in_allowance_exceeded": 0, "pps_allowance_exceeded": 17}


def test_stress_mode_has_short_backstop_and_loads_cpu_memory_and_nvme(capsys, monkeypatch):
    monkeypatch.setattr(R.aws, "Clients", lambda: pytest.fail("dry run must not contact AWS"))
    assert R.main(["--dry-run", "--hours", "1", "--stress"]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["backstop_h"] == 3 and p["max_compute_usd"] == pytest.approx(2 * 0.686 * 3)
    for part in ("--cpu 0", "--vm 4", "--vm-bytes 40%", "--hdd 4", "--temp-path /mnt/nvme", "--timeout 3600s"):
        assert part in p["stress"]
    script = R.user_data(1, stress=True)
    assert script.index("shutdown -h +180") < script.index("apt-get update") < script.index("stress-ng")
    assert script.index("mount \"$dev\" /mnt/nvme") < script.index("pingpair-bootstrap.done")


def test_sampler_reports_steal_per_vcpu(monkeypatch, tmp_path):
    stat = "cpu  1 2 3 4 5 6 7 8\ncpu0 1 0 0 0 0 0 0 15\ncpu1 1 0 0 0 0 0 0 2\nintr 0\n"
    monkeypatch.setattr(S, "Path", lambda p: type("F", (), {"read_text": lambda self: stat})())
    assert S.per_cpu_steal() == {"cpu0": 15, "cpu1": 2}
