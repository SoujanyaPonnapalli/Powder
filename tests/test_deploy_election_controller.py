"""Offline controller/launcher policy checks; never allocate resources."""
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = module("election_controller_under_test", "infra/tidb/election_controller.py")
R = module("election_launcher_under_test", "infra/tidb/run_election_calibration.py")


@pytest.mark.parametrize("rf", [3, 5, 7])
def test_balanced_seeded_3000_target_schedule(rf):
    result = C.schedule(list(range(rf)), 20261118)
    assert result == C.schedule(list(range(rf)), 20261118)
    assert len(result) == 3000
    counts = Counter(result)
    assert set(counts) == set(range(rf))
    assert max(counts.values()) - min(counts.values()) <= 1
    assert result != C.schedule(list(range(rf)), 0)


def test_direct_write_body_preserves_region_and_peer_identity():
    cfg = SimpleNamespace(region_id=20, conf_ver=7, version=5, probe_key="calibration-check")
    node = SimpleNamespace(addr="10.0.0.1:20160", peer_id=9, store_id=2)
    body = C.write_body(cfg, node, "trial-1")
    assert body == {"addr": node.addr, "region_id": 20, "conf_ver": 7, "version": 5,
                    "peer_id": 9, "store_id": 2, "key": "calibration-check", "value": "trial-1", "timeout_ms": 300}


def test_no_spend_without_yes_and_dry_run_is_pure(capsys, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("dry/no-consent path must never construct AWS clients")
    monkeypatch.setattr(R.aws, "Clients", forbidden)
    with pytest.raises(SystemExit) as exc:
        R.main([])
    assert exc.value.code == 2
    assert R.main(["--dry-run"]) == 0
    assert '"instances": 18' in capsys.readouterr().out


def test_bootstrap_collects_dead_process_state_before_waiting_for_pd(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'http_json', lambda *args, **kwargs: {
        'process_alive':False, 'trace_directory_exists':False, 'dry_run':False})
    monkeypatch.setattr(C, 'admin', lambda *args, **kwargs: pytest.fail('dead voter must stop before PD polling'))
    cfg={'nodes':[{'name':'synthetic-v1','agent_url':'http://127.0.0.1:1'}],
         'token':'synthetic-only','pd_url':'http://127.0.0.1:2'}
    with pytest.raises(RuntimeError, match='disappeared'):
        C.discover(cfg,tmp_path)
    assert (tmp_path/'bootstrap-health.json').is_file()


def test_cleanup_proof_required_before_reusing_a_build(tmp_path):
    (tmp_path / "cleanup-verification.json").write_text('{"verified":false,"instance":{"State":"running"}}')
    with pytest.raises(ValueError, match="torn down"):
        R.validate_build(tmp_path)


def test_catch_up_gate_waits_out_reconnect_backoff_but_still_requires_catch_up(monkeypatch):
    """A slow former leader is waited for; one that never catches up still fails."""
    import types
    assert C.CATCH_UP_TIMEOUT_S == 30
    assert C.fence_and_settle.__defaults__ == (30,)
    now = [0.0]
    monkeypatch.setattr(C.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(C.time, 'sleep', lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(C, 'http_json', lambda *a, **k: {'ok': True})
    monkeypatch.setattr(C, 'admin', lambda *a, **k: [])
    event = types.SimpleNamespace(peer_id=1, term=9)
    nodes = tuple(types.SimpleNamespace(peer_id=i, store_id=10 + i, addr=f'10.0.0.{i}:20160') for i in (1, 2))
    trial = types.SimpleNamespace(poll_captures=lambda: None, latest_leader=lambda: event, nodes={1: nodes[0]},
                                  config=types.SimpleNamespace(gateway_url='http://127.0.0.1:1', nodes=nodes,
                                                               pd_url='http://127.0.0.1:2', region_id=6, conf_ver=1,
                                                               version=1, probe_key='k'))
    workload = types.SimpleNamespace(pause=lambda: None, resume=lambda: None, node=None)
    class Pool:
        def map(self, fn, items):
            return [fn(x) for x in items]
    def lagging_until(t):
        def inspect(_config, node):
            caught_up = node.peer_id == 1 or now[0] >= t
            return {'term': 9, 'applied_index': 100 if caught_up else 90}
        return inspect
    monkeypatch.setattr(C, 'inspect', lagging_until(6.5))      # the observed ~6.5 s reconnect
    assert C.fence_and_settle(trial, workload, Pool()) is event
    now[0] = 0.0
    monkeypatch.setattr(C, 'inspect', lagging_until(float('inf')))
    with pytest.raises(RuntimeError, match='not caught up'):
        C.fence_and_settle(trial, workload, Pool())
    assert now[0] >= 30
