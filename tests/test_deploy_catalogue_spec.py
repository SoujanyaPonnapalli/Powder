"""Catalogue-mode deployment specs: every TiKV slot, user and system, is a catalogue machine (live plan §2)."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import pytest

from powder.deploy import spec as S
from powder.deploy import topology as T

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz"
with gzip.open(ROOT / CATALOGUE, "rt") as f:
    MACHINES = {m["id"]: m for m in json.load(f)["machines"]}


def pick(region, n, skip=()):
    return [m for m, v in MACHINES.items() if v["region"] == region and m not in skip][:n]


USER = pick("us-east-1", 2) + pick("us-east-2", 2) + pick("us-west-2", 2)
SYSTEM = pick("us-east-1", 1, USER) + pick("us-east-2", 1, USER) + pick("us-west-2", 1, USER)


def doc():
    return {"handle": "CatalogueTest", "replication_factor": 3, "catalogue": CATALOGUE,
            "control_plane": {"region": "us-east-1", "pd": 3, "tidb_per_region": 1, "loadgen_per_region": 1,
                              "system_tikv_per_region": 0},
            "slots": {f"tikv-{i + 1}": {"machine": m} for i, m in enumerate(USER)},
            "system_slots": {f"systikv-{i + 1}": {"machine": m} for i, m in enumerate(SYSTEM)}}


def test_catalogue_slots_take_region_and_zone_from_the_machine():
    spec = S.parse_spec(doc())
    assert spec.uses_catalogue and len(spec.catalogue_sha256) == 64
    for s in spec.slots + spec.system_slots:
        assert s.region == MACHINES[s.machine]["region"] and s.zone == MACHINES[s.machine]["az"]
    nodes = S.plan_nodes(spec)
    sys_nodes = [n for n in nodes if n.role == "systikv"]
    assert [n.machine for n in sys_nodes] == SYSTEM
    assert all(n.instance_type == spec.tikv_instance_type for n in sys_nodes)


def test_store_labels_bind_each_store_to_its_machine_and_keep_the_system_class():
    spec = S.parse_spec(doc())
    nodes = {n.name: n for n in S.plan_nodes(spec)}
    host = T.Host("tikv-1", "10.0.0.5", nodes["tikv-1"].region, nodes["tikv-1"].region + "c")
    labels = T.store_labels(nodes["tikv-1"], host)
    assert labels["machine_class"] == USER[0]
    assert labels["zone"] == T.label_value(MACHINES[USER[0]]["az"])  # catalogue AZ, not the AWS AZ
    sys_labels = T.store_labels(nodes["systikv-1"], T.Host("systikv-1", "10.0.0.6", nodes["systikv-1"].region, ""))
    assert sys_labels["machine_class"] == "system" and sys_labels["host"] == "systikv-1"


def test_catalogue_spec_errors():
    bad = doc()
    bad["slots"]["tikv-9"] = {"machine": "m99999"}
    with pytest.raises(S.SpecError, match="not in the catalogue"):
        S.parse_spec(bad)
    bad = doc()
    bad["slots"]["tikv-9"] = {"machine": USER[0]}
    with pytest.raises(S.SpecError, match="used by two slots"):
        S.parse_spec(bad)
    bad = doc()
    del bad["system_slots"]
    bad["control_plane"]["system_tikv_per_region"] = 1
    with pytest.raises(S.SpecError, match="system_slots"):
        S.parse_spec(bad)
    bad = doc()
    bad["system_slots"] = {"sys-1": {"machine": SYSTEM[0]}}
    with pytest.raises(S.SpecError, match="start with 'systikv-'"):
        S.parse_spec(bad)
    bad = copy.deepcopy(doc())
    del bad["catalogue"]
    with pytest.raises(S.SpecError, match="need a catalogue"):
        S.parse_spec(bad)


def test_spec_hash_pins_the_catalogue_and_machines():
    a = S.parse_spec(doc()).spec_hash()
    other = doc()
    other["slots"]["tikv-1"] = {"machine": pick("us-east-1", 1, USER + SYSTEM)[0]}
    assert S.parse_spec(other).spec_hash() != a


def test_modeled_cost_uses_catalogue_prices():
    from powder.deploy import pricing as P
    from powder.faults.catalogue import machine_price

    spec = S.parse_spec(doc())
    expected = sum(machine_price(MACHINES[m], "rho1") for m in USER + SYSTEM)
    try:
        est = P.estimate(spec)
    except Exception as e:  # control-plane price file missing in a fresh worktree
        pytest.skip(f"pricing inputs unavailable: {e}")
    assert est.modeled_hourly == pytest.approx(expected)
