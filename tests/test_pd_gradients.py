"""Version-2 PD oracle: gradient-ranked replacements, ties, anti-herding cap, table building and export."""

from __future__ import annotations

import gzip
import io
import json
import threading
from http.server import HTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pytest

from infra.tidb.oracle_server import handler_for
from powder.deploy.pd_gradients import (GradientTable, RepairWaveCap, SlotEntry, StoreEntry, build_gradient_table,
                                        level_for, load_table, typical_store)
from powder.deploy.pd_oracle import OracleError, ScoreTable, StoreSignature
from powder.markov_builders.common import ExtractedRates
from powder.markov_builders.raft import build_raft_sensitivity_model
from powder.markov_solver import steady_state
from powder.scenario import QualityLevel
from powder.simulation import Exponential, RaftLikeProtocol
from scripts.export_pd_oracle_scores import export_gradients, machine_rates

PROTOCOL = RaftLikeProtocol(election_time_dist=Exponential(0.2))
REF = (1.65e-7, 7.4e-4, 7.6e-9)


def labels(store_id, region="us-east-1"):
    return {"machine_class": f"class-{store_id}", "region": region, "zone": f"{region}a", "host": f"tikv-{store_id}"}


def store(store_id, failure=REF[0], recovery=REF[1], data_loss=REF[2], cost=0.5, region="us-east-1"):
    return StoreEntry(StoreSignature.parse(labels(store_id, region)), (failure, recovery, data_loss), cost)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def toy(rf=3, cap=None, tie_rel=0.01):
    """Stores 1..rf form the placement; 10..13 are candidates. U = 1e-6 + 2 * (failure - REF failure)."""
    stores = {i: store(i) for i in range(1, rf + 1)}
    stores.update({10: store(10, failure=1.0e-7), 11: store(11, failure=2.0e-7), 12: store(12, failure=1.002e-7, cost=0.1),
                   13: store(13, failure=3.0e-7)})
    placement = tuple(range(1, rf + 1))
    slots = [SlotEntry(placement, s, None, level_for(rf), 1e-6, REF, (2.0, 0.0, 0.0)) for s in placement]
    return GradientTable("toy-v2", stores, slots, tie_rel, cap or RepairWaveCap(clock=Clock()))


def request(rf=3, old=None, candidates=(10, 11, 12, 13), region_id=42):
    old = rf if old is None else old
    return {"version": 1, "model_id": "toy-v2", "event": "replace", "region_id": region_id,
            "epoch": {"version": 7, "conf_ver": 3}, "old_store_id": old,
            "peers": [{"store_id": i, "labels": labels(i), "role": "voter", "witness": False}
                      for i in range(1, rf + 1)],
            "candidates": [{"store_id": c, "labels": labels(c), "region_score": rank}
                           for rank, c in enumerate(candidates)]}


def test_lowest_predicted_unavailability_wins_and_near_ties_go_to_the_cheaper_store():
    result = toy().recommend(request())
    # 10 (U=8.7e-7) and 12 (U=8.704e-7) are within 1% -> tie broken by cost: 12 is cheaper.
    assert result["store_id"] == 12 and result["tie"] is True and result["reason"] == "scored"
    assert result["score"] == pytest.approx(1e-6 + 2 * (1.002e-7 - REF[0]))
    no_tie = toy(tie_rel=0.0).recommend(request())
    assert no_tie["store_id"] == 10 and no_tie["tie"] is False


def test_missing_peer_uses_the_survivor_set():
    req = request()
    req["event"], req["old_store_id"] = "missing", None
    req["peers"] = req["peers"][:2]
    assert toy().recommend(req)["store_id"] == 12


def test_defers_and_errors():
    t = toy()
    req = request()
    req["model_id"] = "old"
    assert t.recommend(req)["reason"] == "model_mismatch"
    req = request()
    req["peers"][0]["labels"]["host"] = "moved"
    assert t.recommend(req)["reason"] == "store_labels_changed"
    req = request()
    req["peers"][0]["witness"] = True
    assert t.recommend(req)["reason"] == "unsupported_peer_role"
    req = request()
    req["peers"][0]["pending"] = True
    assert t.recommend(req)["reason"] == "other_peer_unavailable"
    req = request(candidates=(99,))
    assert t.recommend(req)["reason"] == "no_scored_candidate"
    req = request(old=1, candidates=(10, 12))
    req["peers"] = [dict(p, store_id=s, labels=labels(s)) for p, s in zip(req["peers"], (1, 2, 11))]
    assert t.recommend(req)["reason"] == "no_gradient_entry"
    with pytest.raises(OracleError, match="already a peer"):
        t.recommend(request(candidates=(2,)))
    with pytest.raises(OracleError, match="old store"):
        t.recommend(request(old=7))
    req = request()
    req["candidates"][0]["region_score"] = float("nan")
    with pytest.raises(OracleError, match="region_score"):
        t.recommend(req)


def test_second_down_peer_defers_at_rf3_but_is_ranked_at_rf5():
    req = request(rf=3)
    req["peers"][0]["down"] = True
    assert toy(rf=3).recommend(req)["reason"] == "other_peer_unavailable"
    req = request(rf=5)
    req["peers"][0]["down"] = True
    assert toy(rf=5).recommend(req)["store_id"] == 12


def test_cap_spreads_a_repair_wave_and_ignores_repeated_requests_for_one_region():
    clock = Clock()
    t = toy(cap=RepairWaveCap(fraction=0.25, min_cap=2, window_s=600, clock=clock), tie_rel=0.0)
    picks = [t.recommend(request(region_id=r))["store_id"] for r in range(1, 9)]
    # 10 is best; once it holds max(2, ceil(0.25 * (n + 1))) Regions the next-ranked store takes the Region.
    assert picks.count(10) <= max(2, int(np.ceil(0.25 * 8)))
    assert set(picks) >= {10, 12}
    assert all(p is not None for p in picks)
    again = t.recommend(request(region_id=1))
    assert again["store_id"] == picks[0]  # re-asking does not count twice
    clock.t = 601.0
    assert t.recommend(request(region_id=100))["store_id"] == 10  # a new wave


def test_round_trip_and_load_dispatch(tmp_path):
    t = toy()
    doc = t.to_dict()
    assert GradientTable.from_dict(doc).to_dict() == doc
    path = tmp_path / "v2.json"
    path.write_text(json.dumps(doc))
    assert isinstance(load_table(path), GradientTable)
    v1 = tmp_path / "v1.json"
    v1.write_text(json.dumps({"version": 1, "model_id": "m", "stores": [], "placements": []}))
    assert isinstance(load_table(v1), ScoreTable)
    bad = json.loads(json.dumps(doc))
    bad["placements"][0]["slots"][0]["gradient"]["failure_rate"] = float("nan")
    with pytest.raises(OracleError, match="gradient"):
        GradientTable.from_dict(bad)
    bad = json.loads(json.dumps(doc))
    bad["placements"][0]["slots"].append(bad["placements"][0]["slots"][0])
    with pytest.raises(OracleError, match="duplicate slot"):
        GradientTable.from_dict(bad)


def test_typical_store_is_closest_to_the_median_rates():
    def r(f, rec):
        return ExtractedRates(f, rec, 0.0, 1 / 120, 0.116, 1 / 600)
    pool = {1: r(1e-7, 7e-4), 2: r(1.6e-7, 7.4e-4), 3: r(5e-7, 1.6e-4), 4: r(1.7e-7, 7.5e-4), 5: r(1.65e-7, 7.0e-4)}
    assert typical_store(pool) in (2, 4, 5)
    with pytest.raises(OracleError):
        typical_store({})


def _rates(failure, recovery, data_loss):
    return ExtractedRates(failure, recovery, data_loss, 1 / 120.0, 0.116, 1 / 600.0)


def test_built_table_ranks_real_chain_candidates_like_exact_solves():
    rng = np.random.default_rng(5)
    store_rates = {1: _rates(1.6e-7, 7.4e-4, 7e-9), 2: _rates(2.0e-7, 6e-4, 1e-8), 3: _rates(4.0e-7, 2e-4, 3e-8)}
    for s in range(10, 30):
        store_rates[s] = _rates(1.65e-7 * rng.uniform(0.9, 3.5), 7.4e-4 * rng.uniform(0.2, 1.1),
                                float(rng.choice([0.0, 7.6e-9, 1.4e-7])))
    sigs = {s: StoreSignature.parse(labels(s)) for s in store_rates}
    table = build_gradient_table([[1, 2, 3]], store_rates, sigs, {s: 0.5 for s in store_rates},
                                 protocol=PROTOCOL, model_id="toy-v2", tie_rel=0.0)
    entry = next(e for e in table.slots if e.slot_store == 3)
    assert entry.reference_store in range(10, 30) and entry.level == "NO_ORPHANS"
    predicted, exact = [], []
    for s in range(10, 30):
        predicted.append(entry.score(table.stores[s].rates))
        rates = [store_rates[1], store_rates[2], store_rates[s]]
        model = build_raft_sensitivity_model(rates, PROTOCOL, QualityLevel.NO_ORPHANS, slot=2)
        exact.append(float(steady_state(model, normalization="pin")[~model.live_mask].sum()))
    predicted, exact = np.array(predicted), np.array(exact)
    assert exact[np.argmin(predicted)] <= 1.01 * exact.min()
    req = request(old=3, candidates=tuple(range(10, 30)))
    req["model_id"] = "toy-v2"
    assert table.recommend(req)["store_id"] == 10 + int(np.argmin(predicted))


def _stores_doc(ids, region="us-east-1"):
    return {"stores": [{"store": {"id": i, "labels": [{"key": k, "value": v} for k, v in labels(i, region).items()]}}
                       for i in ids]}


def test_export_gradients_from_the_catalogue_binds_pd_store_ids():
    root = Path(__file__).resolve().parents[1]
    with gzip.open(root / "data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz", "rt") as f:
        catalogue = json.load(f)
    east = [m["id"] for m in catalogue["machines"] if m["region"] == "us-east-1"][:8]
    mapping = {mid: i + 1 for i, mid in enumerate(east)}
    rates = machine_rates(catalogue, mapping)
    doc = export_gradients({"placements": [east[:3]]}, mapping, _stores_doc(range(1, 9)), "cat-v2",
                           rates_by_machine=rates, protocol=PROTOCOL)
    table = GradientTable.from_dict(doc)
    assert len(table.slots) == 3 and {s.reference_store for s in table.slots} <= set(range(4, 9))
    req = request(old=3, candidates=(4, 5, 6, 7, 8))
    req["model_id"] = "cat-v2"
    assert table.recommend(req)["store_id"] in range(4, 9)
    with pytest.raises(OracleError, match="missing PD store mapping"):
        export_gradients({"placements": [["nope", *east[:2]]]}, mapping, _stores_doc(range(1, 9)), "cat-v2",
                         rates_by_machine=rates, protocol=PROTOCOL)
    with pytest.raises(OracleError, match="not in the store snapshot"):
        export_gradients({"placements": [east[:3]]}, mapping, _stores_doc(range(1, 5)), "cat-v2",
                         rates_by_machine=rates, protocol=PROTOCOL)


def test_server_serves_v2_advice_and_logs_decisions():
    log = io.StringIO()
    server = HTTPServer(("127.0.0.1", 0), handler_for(toy(), log))
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/recommend"
        with urlopen(Request(url, data=json.dumps(request()).encode())) as response:
            assert json.load(response)["store_id"] == 12
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
    line = json.loads(log.getvalue().splitlines()[0])
    assert line["store_id"] == 12 and line["reason"] == "scored" and line["candidates"] == [10, 11, 12, 13]


def test_cap_is_never_stricter_than_an_even_split():
    cap = RepairWaveCap(fraction=0.25, min_cap=1, window_s=600, clock=Clock())
    for region in range(1, 9):
        store = 10 if cap.allowed(region, 10, 2) else 11
        assert cap.allowed(region, store, 2)
        cap.record(region, store)
