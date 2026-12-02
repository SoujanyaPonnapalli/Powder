"""The gradient table updater computes only placements PD reports as pending (live plan §4)."""

from __future__ import annotations

from powder.deploy import spec as S
from powder.deploy.live_table import build_live_table
from powder.deploy.pd_gradients import GradientTable
from powder.deploy.table_updater import PENDING_PATH, STORES_PATH, TableUpdater, runner_push
from powder.simulation import Exponential, RaftLikeProtocol
from tests.test_deploy_catalogue_spec import doc
from tests.test_deploy_live_table import ids, regions_doc, stores_doc

PROTOCOL = RaftLikeProtocol(election_time_dist=Exponential(0.2))


def setup(tmp_path):
    spec = S.parse_spec(doc())
    n = ids(spec)
    user = (n["tikv-1"], n["tikv-3"], n["tikv-5"])
    table = build_live_table(spec, stores_doc(spec), regions_doc([user]), protocol=PROTOCOL)
    return spec, n, user, table


def test_updater_does_nothing_without_pending_placements(tmp_path):
    spec, n, user, table = setup(tmp_path)
    pushed = []
    responses = {PENDING_PATH: {"model_id": table.model_id, "pending": []}}
    up = TableUpdater(spec, table, tmp_path / "t.json", responses.__getitem__, pushed.append, protocol=PROTOCOL)
    assert up.poll_once() == 0 and not pushed


def test_updater_computes_and_pushes_only_the_reported_placement(tmp_path):
    spec, n, user, table = setup(tmp_path)
    new = (n["tikv-2"], n["tikv-3"], n["tikv-5"])
    clock = iter([0.0, 1.5, 3.0, 4.0])
    pushed = []
    responses = {PENDING_PATH: {"model_id": table.model_id, "pending": [list(new), list(user)]},
                 STORES_PATH: stores_doc(spec)}
    up = TableUpdater(spec, table, tmp_path / "t.json", responses.__getitem__, pushed.append, protocol=PROTOCOL,
                      clock=lambda: next(clock))
    assert up.poll_once() == 1  # `user` is already covered
    assert pushed == [tmp_path / "t.json"]
    loaded = GradientTable.load(tmp_path / "t.json")
    assert {e.placement for e in loaded.slots} == {tuple(sorted(user)), tuple(sorted(new))}
    assert up.stats.lag_s == [1.5]


def test_updater_refuses_another_model(tmp_path):
    spec, n, user, table = setup(tmp_path)
    responses = {PENDING_PATH: {"model_id": "other", "pending": [[1, 2, 3]]}}
    up = TableUpdater(spec, table, tmp_path / "t.json", responses.__getitem__, lambda p: None, protocol=PROTOCOL,
                      log=lambda m: None)
    assert up.poll_once() == 0 and "not updating" in up.stats.errors[0]


def test_runner_push_renames_into_place(tmp_path):
    calls = []

    class FakeRunner:
        def put(self, node, local, remote, timeout=600):
            calls.append(("put", node, remote))

        def run(self, node, command, timeout=600, check=True):
            calls.append(("run", node, command))

    runner_push(FakeRunner(), ["pd-1", "pd-2"], "/tidb-deploy/powder/gradients.json")(tmp_path / "t.json")
    assert calls == [("put", "pd-1", "/tidb-deploy/powder/gradients.json.tmp"),
                     ("run", "pd-1", "mv -f /tidb-deploy/powder/gradients.json.tmp /tidb-deploy/powder/gradients.json"),
                     ("put", "pd-2", "/tidb-deploy/powder/gradients.json.tmp"),
                     ("run", "pd-2", "mv -f /tidb-deploy/powder/gradients.json.tmp /tidb-deploy/powder/gradients.json")]
