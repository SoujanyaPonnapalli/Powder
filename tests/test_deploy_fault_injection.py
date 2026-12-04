"""Failure emulator on a deployment spec: node seeds, schedules for every target, commands, restore (exec #8)."""

from __future__ import annotations

import json

import pytest

from powder.deploy import fault_injection as FI
from powder.deploy import spec as S
from powder.faults import FaultLibrary, emulation
from tests.test_deploy_catalogue_spec import CATALOGUE, MACHINES, SYSTEM, USER, doc

LIB = FaultLibrary.load()
SCENARIO = "scenario/canonical-central-az-aware@v3"
HORIZON = 6 * 3600.0


def spec(**changes):
    d = doc()
    d["scenario"], d["seed"] = SCENARIO, 11
    d.update(changes)
    return S.parse_spec(d)


@pytest.fixture(scope="module")
def cat():
    return S.load_catalogue(CATALOGUE)[0]


def test_every_pd_tikv_systikv_and_tidb_node_gets_a_schedule_and_only_stores_get_host_faults(cat):
    sp = spec()
    sch = FI.spec_schedules(sp, HORIZON, rate_scale=3000, lib=LIB, cat=cat)
    roles = {n.name: n.role for n in S.plan_nodes(sp)}
    assert {roles[n] for n in sch} == {"pd", "tikv", "systikv", "tidb"}
    assert "controller" not in sch and not [n for n in sch if roles[n] == "loadgen"]
    for name, s in sch.items():
        h = s["header"]
        if roles[name] in FI.HOST_FAULT_ROLES:
            assert h["machine"] == next(x.machine for x in sp.slots + sp.system_slots if x.name == name)
            assert h["node_seed"] == emulation.node_seed(11, name) and h["zone"] == MACHINES[h["machine"]]["az"]
        else:
            assert h["machine"] is None and h["node_seed"] is None
            assert not {a["action"] for a in s["actions"]} & {"stop", "start", "fail"}
        assert emulation.verify(emulation.dumps(s), LIB, cat)
    assert sum(len(s["actions"]) for s in sch.values()) > 0


def test_a_machine_schedule_does_not_change_when_other_machines_are_added(cat):
    small = doc()
    small["scenario"], small["seed"] = SCENARIO, 11
    small["slots"] = dict(list(small["slots"].items())[:4])
    a = FI.spec_schedules(S.parse_spec(small), HORIZON, rate_scale=3000, lib=LIB, cat=cat)
    b = FI.spec_schedules(spec(), HORIZON, rate_scale=3000, lib=LIB, cat=cat)
    for name in small["slots"]:
        assert a[name] == b[name]


def test_an_explicit_slot_seed_fixes_that_machine_and_changes_the_hash(cat):
    d = doc()
    d["scenario"], d["seed"] = SCENARIO, 11
    d["slots"]["tikv-1"]["seed"] = 424242
    sp = S.parse_spec(d)
    assert FI.slot_seeds(sp)["tikv-1"] == 424242 and sp.spec_hash() != spec().spec_hash()
    other = dict(d, seed=12)  # another run seed: tikv-1 keeps its faults, tikv-2 gets new ones
    sa = FI.spec_schedules(sp, HORIZON, rate_scale=3000, lib=LIB, cat=cat)
    sb = FI.spec_schedules(S.parse_spec(other), HORIZON, rate_scale=3000, lib=LIB, cat=cat)
    host = lambda s: [e for e in s["events"] if e["kind"] in emulation.HOST_KINDS]  # noqa: E731
    assert host(sa["tikv-1"]) == host(sb["tikv-1"])
    assert sa["tikv-2"]["header"]["node_seed"] != sb["tikv-2"]["header"]["node_seed"]
    bad = doc()
    bad["slots"]["tikv-1"]["seed"] = -1
    with pytest.raises(S.SpecError, match="seed"):
        S.parse_spec(bad)


def test_spec_hash_without_node_seeds_has_no_seed_field():
    sp = spec()
    d = sp.to_dict()
    assert all(s["seed"] is None for s in d["slots"])
    # the hash ignores absent seeds, so specs written before exec #8 keep their hashes
    import hashlib
    from powder.deploy.spec import canonical_json
    d.pop("handle"), d.pop("label"), d.pop("powder"), d.pop("fault_rate_scale"), d.pop("fault_scale_outages")
    for s in d["slots"] + d["system_slots"]:
        s.pop("seed")
    assert sp.spec_hash() == hashlib.sha256(canonical_json(d).encode()).hexdigest()[:16]


def test_library_specs_are_refused():
    sp = S.parse_spec(S.load_yaml(S.ROOT / "infra" / "tidb" / "specs" / "smoke.yaml"))
    with pytest.raises(ValueError, match="catalogue"):
        FI.spec_schedules(sp, HORIZON, lib=LIB)


def test_tiup_commands():
    c = FI.TiupCommands()
    n = S.NodePlan("tikv-1", "tikv", "us-east-1", "i4i.2xlarge")
    assert c.command(n, "stop") == "sudo systemctl kill --signal=SIGKILL tikv-20160; sudo systemctl stop tikv-20160"
    assert c.command(n, "start") == "sudo systemctl start tikv-20160"
    fail = c.command(n, "fail")
    assert fail.startswith(c.command(n, "stop")) and "find /data/tikv -mindepth 1 -delete" in fail
    iso = c.command(n, "isolate")
    assert "--dport 22 -j RETURN" in iso and "-i lo -j RETURN" in iso and iso.count("-j DROP") == 1
    assert "-I INPUT 1 -j POWDER_ISOLATE" in iso and "-I OUTPUT 1 -j POWDER_ISOLATE" in iso
    assert "iptables -X POWDER_ISOLATE" in c.command(n, "unisolate")
    with pytest.raises(ValueError):
        c.command(n, "reboot")


def fake_schedules():
    hdr = {"node_seed": 1, "rate_scale": 1.0}
    return {"tikv-1": {"header": hdr, "actions": [{"t": 10, "action": "stop"}, {"t": 50, "action": "start"},
                                                  {"t": 90, "action": "stop"}]},
            "tikv-2": {"header": hdr, "actions": [{"t": 20, "action": "stop"}, {"t": 30, "action": "fail"}]},
            "pd-1": {"header": dict(hdr, node_seed=None), "actions": [{"t": 40, "action": "isolate"}]}}


def test_restore_starts_stopped_stores_but_not_permanently_failed_ones():
    sp, cmd = spec(), FI.ScriptCommands("ctl")
    assert FI.restore_commands(sp, fake_schedules(), cmd, None) == [
        ("pd-1", "ctl pd-1 unisolate"), ("tikv-1", "ctl tikv-1 start")]
    # aborted at t=25: tikv-2 was stopped but not yet failed -> start it; pd-1 was never isolated
    assert FI.restore_commands(sp, fake_schedules(), cmd, 25) == [
        ("tikv-1", "ctl tikv-1 start"), ("tikv-2", "ctl tikv-2 start")]
    assert FI.restore_commands(sp, fake_schedules(), cmd, -1) == []


def test_actions_and_the_local_executor(tmp_path):
    sp = spec()
    acts = FI.to_actions(sp, fake_schedules(), FI.ScriptCommands("ctl"))
    assert [(a.offset_s, a.node, a.label) for a in acts][:3] == [
        (10, "tikv-1", "emulator:stop"), (20, "tikv-2", "emulator:stop"), (30, "tikv-2", "emulator:fail")]
    t = [0.0]

    class R:
        calls = []

        def run(self, node, command, timeout=0, check=True):
            self.calls.append((t[0], node, command))
            return type("Res", (), {"returncode": 0, "stderr": ""})()

    def sleep(s):
        t[0] += max(s, 0.01)
    applied = FI.run_actions(acts, R(), clock=lambda: t[0], sleep=sleep, log=lambda m: None)
    assert [a["label"] for a in applied] == [a.label for a in acts]
    assert all(a["t_applied"] >= a["t_planned"] for a in applied)
    assert [c[2] for c in R.calls][0] == "ctl tikv-1 stop"
    FI.write_schedules(tmp_path, fake_schedules())
    assert json.loads((tmp_path / "tikv-2.json").read_text())["actions"][1]["action"] == "fail"
    s = FI.summary(fake_schedules())
    assert s["failed"] == ["tikv-2"] and s["by_action"]["stop"] == 3 and s["node_seeds"] == {"tikv-1": 1, "tikv-2": 1}


def test_system_stores_get_faults_too(cat):
    sch = FI.spec_schedules(spec(), 24 * 3600.0, rate_scale=3e4, lib=LIB, cat=cat)
    sys_names = [f"systikv-{i + 1}" for i in range(len(SYSTEM))]
    assert any(a["action"] in ("stop", "fail") for n in sys_names for a in sch[n]["actions"])
    assert len(USER) == len([n for n in sch if n.startswith("tikv-")])
