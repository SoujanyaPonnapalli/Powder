"""Gradient table from a running catalogue-mode cluster (live plan §4)."""

from __future__ import annotations

import pytest

from powder.deploy import spec as S
from powder.deploy import topology as T
from powder.deploy.live_table import LiveTableError, build_live_table, region_placements, store_machines
from powder.simulation import Exponential, RaftLikeProtocol
from tests.test_deploy_catalogue_spec import SYSTEM, USER, doc

PROTOCOL = RaftLikeProtocol(election_time_dist=Exponential(0.2))


def stores_doc(spec, *, drop=(), relabel=None):
    nodes = [n for n in S.plan_nodes(spec) if n.role in ("tikv", "systikv")]
    out = []
    for i, n in enumerate(nodes, start=1):
        if n.name in drop:
            continue
        labels = T.store_labels(n, T.Host(n.name, f"10.0.0.{i}", n.region, n.region + "a"))
        if relabel and n.name in relabel:
            labels = dict(labels, **relabel[n.name])
        out.append({"store": {"id": i, "address": f"10.0.0.{i}:20160", "state_name": "Up",
                              "labels": [{"key": k, "value": v} for k, v in labels.items()]}})
    return {"stores": out}


def ids(spec):
    return {n.name: i for i, n in enumerate([n for n in S.plan_nodes(spec) if n.role in ("tikv", "systikv")], 1)}


def regions_doc(placements):
    return {"regions": [{"id": k + 1, "start_key": "", "end_key": "",
                         "peers": [{"store_id": s, "role_name": "Voter"} for s in p],
                         "epoch": {"conf_ver": 1, "version": 1}} for k, p in enumerate(placements)]}


def test_stores_bind_to_catalogue_machines_through_host_labels():
    spec = S.parse_spec(doc())
    m = store_machines(stores_doc(spec), spec)
    by_name = ids(spec)
    assert m[by_name["tikv-1"]] == USER[0] and m[by_name["systikv-2"]] == SYSTEM[1]
    with pytest.raises(LiveTableError, match="differ from the deployed topology"):
        store_machines(stores_doc(spec, relabel={"tikv-1": {"zone": "elsewhere"}}), spec)
    bad = stores_doc(spec)
    bad["stores"][0]["store"]["labels"][2]["value"] = "stranger"
    with pytest.raises(LiveTableError, match="not a TiKV slot"):
        store_machines(bad, spec)


def test_live_table_covers_user_and_system_regions_and_ranks_candidates():
    spec = S.parse_spec(doc())
    n = ids(spec)
    user = (n["tikv-1"], n["tikv-3"], n["tikv-5"])           # one replica per AWS region
    system = (n["systikv-1"], n["systikv-2"], n["systikv-3"])
    regions = regions_doc([user, user, system])
    assert region_placements(regions) == sorted([tuple(sorted(user)), tuple(sorted(system))])
    table = build_live_table(spec, stores_doc(spec), regions, protocol=PROTOCOL)
    assert {e.placement for e in table.slots} == {tuple(sorted(user)), tuple(sorted(system))}
    assert table.model_id.startswith("powder-") and len(table.stores) == len(USER) + len(SYSTEM)
    # the reference for a user slot is a typical *user* store outside the placement, never a system store
    entry = next(e for e in table.slots if e.placement == tuple(sorted(user)) and e.slot_store == n["tikv-1"])
    assert entry.reference_store in {n["tikv-2"], n["tikv-4"], n["tikv-6"]}
    sys_entry = next(e for e in table.slots if e.placement == tuple(sorted(system)))
    assert sys_entry.reference_store is None  # every system store is in the placement: expand around itself
    assert entry.score(table.stores[n["tikv-2"]].rates) > 0


def test_live_table_rejects_regions_on_unknown_stores():
    spec = S.parse_spec(doc())
    with pytest.raises(LiveTableError, match="without a catalogue machine"):
        build_live_table(spec, stores_doc(spec, drop={"tikv-1"}), regions_doc([(1, 3, 5)]), protocol=PROTOCOL)
