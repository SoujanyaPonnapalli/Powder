"""Deploying a per-partition placement plan through PD placement rules (docs/plans/exec-09-live-ilp.md)."""

from __future__ import annotations

import pytest

from powder.deploy import ilp_placement as IP
from powder.deploy import spec as S
from powder.deploy.regionmap import bucket_of, row_key
from tests.test_deploy_catalogue_spec import doc

TABLE, FIRST_USER = 120, 100


def plan_doc(rfs=(3, 5, 3, 5), keys=1000):
    slots = [f"tikv-{i}" for i in range(1, 7)]
    parts = [{"index": i, "rf": rf, "slots": slots[i % 2:i % 2 + rf]} for i, rf in enumerate(rfs)]
    return {"format": IP.FORMAT, "name": "t", "keys": keys, "partitions": parts}


def test_partition_ranges_tile_the_table_on_the_split_points():
    plan = IP.load_plan(plan_doc())
    ranges = [IP.partition_range(TABLE, plan.keys, plan.buckets, b) for b in range(plan.buckets)]
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    for b, (lo, hi) in enumerate(ranges):
        for row in (b * 250, b * 250 + 249):          # SPLIT TABLE BETWEEN (0) AND (1000) REGIONS 4
            assert lo <= row_key(TABLE, row) < hi and bucket_of(row, 1000, 4) == b


def test_plan_validation():
    with pytest.raises(IP.PlacementPlanError, match="distinct"):
        IP.load_plan({**plan_doc(), "partitions": [{"index": 0, "rf": 3, "slots": ["tikv-1", "tikv-1", "tikv-2"]}]})
    sp = S.parse_spec(doc())
    wl = S.Workload(keys=1000, regions_target=4)
    assert IP.check_plan(IP.load_plan(plan_doc()), sp, wl) == []
    bad = IP.check_plan(IP.load_plan(plan_doc()), sp, S.Workload(keys=10, regions_target=5))
    assert len(bad) == 2
    sysplan = plan_doc()
    sysplan["partitions"][0]["slots"] = ["systikv-1", "tikv-2", "tikv-3"]
    assert "systikv-1" in IP.check_plan(IP.load_plan(sysplan), sp, wl)[0]


class FakePD:
    """Applies pinned partition rules as PD's rule checker would, after ``lag`` polls."""

    def __init__(self, lag=2):
        self.stores = {"stores": [{"store": {"id": 10 + i, "state_name": "Up", "labels": [
            {"key": "host", "value": f"tikv-{i}"}, {"key": "machine_class", "value": "m"}]}} for i in range(1, 7)]}
        lo = IP.partition_range(TABLE, 1000, 4, 0)[0]
        cuts = [IP.partition_range(TABLE, 1000, 4, b)[1] for b in range(4)]
        starts = [lo] + cuts[:-1]
        self.regions = [{"id": 100 + b, "start_key": starts[b].hex().upper(), "end_key": cuts[b].hex().upper(),
                         "peers": [{"store_id": 11}, {"store_id": 12}, {"store_id": 13}], "epoch": {}}
                        for b in range(4)]
        self.posts, self.polls, self.lag = [], 0, lag

    def get(self, path):
        if path == "/pd/api/v1/stores":
            return self.stores
        if path == "/pd/api/v1/regions":
            self.polls += 1
            if self.polls > self.lag and self.posts:
                rules = self.posts[-1][1][-1]["rules"]
                host = {f"tikv-{i}": 10 + i for i in range(1, 7)}
                for r, rule in zip(self.regions, rules):
                    pins = [c for c in rule["label_constraints"] if c["key"] == "host"]
                    if pins:
                        r["peers"] = [{"store_id": host[h]} for h in pins[0]["values"]]
            return {"regions": self.regions}
        raise KeyError(path)

    def post(self, path, body):
        self.posts.append((path, body))
        return ""


def test_apply_pins_waits_then_unpins():
    plan = IP.load_plan(plan_doc())
    sp = S.parse_spec(doc())
    pd = FakePD()
    rec = IP.apply(plan, sp, pd, TABLE, FIRST_USER, interval_s=0, sleep=lambda s: None, log=lambda m: None)
    assert len(pd.posts) == 2
    pinned, final = pd.posts[0][1][-1], pd.posts[1][1][-1]
    assert pinned["group_id"] == final["group_id"] == IP.GROUP and pinned["group_override"]
    assert [r["count"] for r in final["rules"]] == [3, 5, 3, 5]
    assert all(any(c["key"] == "host" for c in r["label_constraints"]) for r in pinned["rules"])
    assert not any(c["key"] == "host" for r in final["rules"] for c in r["label_constraints"])
    assert [g["group_id"] for g in pd.posts[1][1]] == ["pd", "powder", IP.GROUP]   # install rules kept
    assert rec["stores"]["1"] == [12, 13, 14, 15, 16] and pd.polls == 3


def test_apply_times_out_with_the_problems():
    plan = IP.load_plan(plan_doc())
    pd = FakePD(lag=10**9)
    t = [0.0]

    def sleep(s):
        t[0] += 100
    with pytest.raises(IP.PlacementPlanError, match="not reached"):
        IP.apply(plan, S.parse_spec(doc()), pd, TABLE, FIRST_USER, timeout_s=250, sleep=sleep, clock=lambda: t[0],
                 log=lambda m: None)
