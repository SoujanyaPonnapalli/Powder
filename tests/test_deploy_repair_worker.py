"""Verification worker and executor against a fake PD API (live plan §5)."""

from __future__ import annotations

import json

import pytest

gp = pytest.importorskip("gurobipy")

from powder.deploy import spec as S
from powder.deploy.repair_verify import Certifier, FleetTargets
from powder.deploy.repair_worker import (PdApi, RepairWorker, WaveMonitor, cluster_view, eligible_for, execute)
from powder.faults.mc_scoring import BatchSummary, MCScoringConfig
from tests.test_deploy_catalogue_spec import doc
from tests.test_deploy_live_table import ids, regions_doc, stores_doc

CONFIG = MCScoringConfig(target_nines=5.0, min_runs=100_000, batch_runs=100_000, max_runs=200_000)


def spec(execute=True):
    d = doc()
    d["oracle"] = {"enabled": True, "verify_execute": execute, "local_search_budget_s": 60}
    return S.parse_spec(d)


class FakeApi(PdApi):
    def __init__(self, sp, placements, *, statuses=("RUNNING", "SUCCESS")):
        self.sp = sp
        self.stores = stores_doc(sp)
        for s in self.stores["stores"]:
            s["status"] = {"region_count": 1}
        self.regions = regions_doc(placements)
        self.posts, self.operators, self._statuses = [], [], list(statuses)
        self.apply_moves = True

    def get(self, path):
        if path == "/pd/api/v1/stores":
            return self.stores
        if path == "/pd/api/v1/regions":
            return self.regions
        if path == "/pd/api/v1/operators":
            return self.operators
        if path.startswith("/pd/api/v1/region/id/"):
            rid = int(path.rsplit("/", 1)[1])
            return next(r for r in self.regions["regions"] if r["id"] == rid)
        raise KeyError(path)

    def post(self, path, body):
        self.posts.append((path, body))
        if not self.apply_moves:
            return ""
        region = next(r for r in self.regions["regions"] if r["id"] == body["region_id"])
        for p in region["peers"]:
            if p["store_id"] == body["from_store_id"]:
                p["store_id"] = body["to_store_id"]
        return ""

    def operator_status(self, region_id):
        return self._statuses.pop(0) if self._statuses else "SUCCESS"


def badness_sampler(bad):
    def sampler_for(placement):
        mean = 1.0 - sum(bad.get(m, 10) for m in placement) * 1e-6

        def sample(count, seed):
            return BatchSummary(count, mean, 1e-5)
        return sample
    return sampler_for


def test_eligible_moves_keep_the_majority_rule_and_the_placement_group():
    sp = spec()
    n = ids(sp)
    api = FakeApi(sp, [(n["tikv-1"], n["tikv-3"], n["tikv-5"])])
    view = cluster_view(sp, api.stores, api.regions)
    m = {name: next(mm for mm, s in view.machine_to_store.items() if s == sid) for name, sid in n.items()}
    placement = tuple(sorted([m["tikv-1"], m["tikv-3"], m["tikv-5"]]))
    out = eligible_for(view)(m["tikv-1"], placement)
    assert m["tikv-2"] in out                       # same region as the leaving peer
    assert m["tikv-4"] not in out                   # would put two replicas in us-east-2
    assert not set(out) & {m[f"systikv-{i}"] for i in (1, 2, 3)}   # system stores are another group


def test_worker_repairs_a_violated_fleet_target_with_pd_operators():
    sp = spec()
    n = ids(sp)
    good = (n["tikv-1"], n["tikv-3"], n["tikv-5"])
    api = FakeApi(sp, [good])
    view = cluster_view(sp, api.stores, api.regions)
    machine = {sid: mm for mm, sid in view.machine_to_store.items()}
    bad = {machine[n["tikv-2"]]: 80, machine[n["tikv-1"]]: 1}  # tikv-2 is a poor machine
    cert = Certifier(badness_sampler(bad), CONFIG)
    worker = RepairWorker(sp, api, FleetTargets(capacity=4, budget=None, max_unavailability_ppm=60), cert, {},
                          log=lambda m: None, executor_kwargs={"sleep": lambda s: None})
    worker.start()
    # PD repaired tikv-1's peer onto tikv-2 (a poor machine): 80 + 10 + 10 = 100 ppm > 60
    api.regions["regions"][0]["peers"][0]["store_id"] = n["tikv-2"]
    api.regions["regions"][0]["epoch"]["conf_ver"] += 2
    decision = worker.run_wave()
    assert decision.status == "local_fix" and not decision.check.ok
    _, result = worker.history[-1]
    assert result.submitted and api.posts[0][1]["name"] == "transfer-peer"
    assert api.posts[0][1]["from_store_id"] == n["tikv-2"]


def test_executor_skips_a_region_that_changed_and_stops_on_a_failed_operator():
    sp = spec()
    n = ids(sp)
    api = FakeApi(sp, [(n["tikv-2"], n["tikv-3"], n["tikv-5"])], statuses=("TIMEOUT",))
    view = cluster_view(sp, api.stores, api.regions)
    machine = {sid: mm for mm, sid in view.machine_to_store.items()}
    shard = next(iter(view.region_ids))
    old = view.state.current()[shard]
    new = tuple(sorted([machine[n["tikv-1"]] if x == machine[n["tikv-2"]] else x for x in old]))
    from powder.deploy.repair_verify import RepairDecision
    decision = RepairDecision("local_fix", {shard: (old, new)}, check=None)
    changed = json.loads(json.dumps(api.regions))
    api_changed = FakeApi(sp, [])
    api_changed.regions = changed
    changed["regions"][0]["epoch"]["version"] += 1
    skipped = execute(decision, view, api_changed, sleep=lambda s: None, log=lambda m: None)
    assert skipped.skipped and not api_changed.posts
    api.apply_moves = False  # the operator times out and the peer never moves
    failed = execute(decision, view, api, sleep=lambda s: None, log=lambda m: None)
    assert failed.failed and "did not succeed" in failed.stopped
    # Seen live: the move finished but PD's follow-up operator on the Region reads CANCEL. The voters decide.
    api2 = FakeApi(sp, [(n["tikv-2"], n["tikv-3"], n["tikv-5"])], statuses=("CANCEL",))
    ok = execute(decision, cluster_view(sp, api2.stores, api2.regions), api2, sleep=lambda s: None, log=lambda m: None)
    assert ok.submitted and not ok.failed


def test_wave_monitor_waits_for_quiet():
    t = [0.0]
    mon = WaveMonitor(quiet_s=60, clock=lambda: t[0])
    up = {"stores": [{"store": {"id": 1, "state_name": "Up"}}]}
    down = {"stores": [{"store": {"id": 1, "state_name": "Down"}}]}
    assert not mon.observe(up, [])
    t[0] = 10
    assert not mon.observe(down, [])          # change: activity
    t[0] = 40
    assert not mon.observe(down, ["op"])      # operators running
    t[0] = 101
    assert mon.observe(down, [])              # quiet for 61 s
    t[0] = 200
    assert not mon.observe(down, [])          # nothing new since
