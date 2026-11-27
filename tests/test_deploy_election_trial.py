"""Scripted, offline tests of the one-trial controller."""
import io
import json
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pytest

from powder.deploy.election_trial import ElectionTrial, Node, TrialConfig, http_json
from powder.deploy.election_timing import HEADER


TOKEN = "test-token-not-a-real-secret"
NODES = tuple(Node(f"n{i}", 10 + i, 20 + i, f"10.0.0.{i + 1}:20160",
                   f"http://10.0.0.{i + 1}:8766", f"region-{i}") for i in range(3))
CONFIG = TrialConfig(7, 2, 3, NODES, "http://10.0.0.1:2379", "http://127.0.0.1:8771")
WALL = 1_000_000_000_000


def capture(index, term, elapsed, *, wall_step=0):
    mono = (index + 1) * 100_000_000_000 + elapsed
    return f"{NODES[index].peer_id},{term},{WALL + elapsed + wall_step},{mono - 10},{mono + 10}\n"


class ScriptedHTTP:
    def __init__(self, mode="ok", clock_error=0.0002):
        self.mode, self.clock_error, self.now = mode, clock_error, 100.0
        self.calls, self.isolated, self.published = [], False, False
        self.isolated_log_reads = [0, 0, 0]
        self.delayed_event = None
        header = ",".join(HEADER) + "\n"
        self.logs = [header + capture(0, 4, -1_000_000_000), header,
                     header + capture(2, 3, -2_000_000_000) + "999,99,1,1,1\n"]
        self.fault = {"event": "isolated", "trial_id": "trial-1", "dry_run": False,
                      "wall_before_ns": WALL + 1_000_000, "wall_after_ns": WALL + 1_200_000,
                      "mono_before_ns": 100_001_000_000, "mono_after_ns": 100_001_200_000}

    def sleep(self, seconds):
        self.now += seconds

    def __call__(self, method, url, *, body, headers, timeout):
        parsed = urlsplit(url)
        self.calls.append((method, parsed.path, parsed.hostname, body, headers))
        assert 0 < timeout <= 3
        if parsed.hostname == "127.0.0.1":
            assert headers == {} and method == "POST" and parsed.path == "/write"
            assert body["addr"] == NODES[1].addr and body["peer_id"] == NODES[1].peer_id
            assert (body["region_id"], body["conf_ver"], body["version"]) == (7, 2, 3)
            if self.mode == "rpc_timeout":
                self.now += 0.1
                raise TimeoutError("rawput deadline")
            return {"ok": self.mode != "write_failed", "elapsed_ns": 12_000_000}
        assert headers == {"Authorization": "Bearer " + TOKEN}
        index = next(i for i, node in enumerate(NODES) if url.startswith(node.agent_url))
        if parsed.path == "/health":
            return self.health()
        if parsed.path == "/clock":
            return self.clock(index)
        if parsed.path == "/log":
            return self.log(index, parsed.query)
        if parsed.path == "/snapshot":
            if self.mode == "snapshot_error":
                raise OSError("HTTP Error 500: snapshot fetch failed")
            # Same order as the agent: health, then clock, then source read.
            bundle = {"health": self.health(), "clock": self.clock(index), "capture": self.log(index, parsed.query)}
            if self.mode == "snapshot_shape":
                bundle.pop("health")
            return bundle
        return self.control(parsed, body)

    def health(self):
        return {"dry_run": self.mode == "dry_run", "watchdog_failures": int(self.mode == "watchdog"),
                "watchdog_error": None, "active": dict(self.fault) if self.isolated else None,
                "process_alive": self.mode != "dead", "trace_directory_exists": self.mode != "no_trace"}

    def clock(self, index):
        elapsed = int((self.now - 100) * 1e9)
        mono = (index + 1) * 100_000_000_000 + elapsed
        return {"wall_ns": WALL + elapsed, "mono_before_ns": mono - 5,
                "mono_after_ns": mono + 5, "chrony_error_s": self.clock_error}

    def log(self, index, query):
        if self.isolated and not self.published and self.mode != "timeout":
            self.now, self.published = 102.0, True
            self.logs[0] += capture(0, 4, -1_000_000_000) + capture(0, 8, 2_000_000_000)
            event = capture(1, 5, -500_000_000 if self.mode == "stale_transition" else 2_000_000_000,
                            wall_step=10_000_000 if self.mode == "step" else 0)
            extra = event + event + capture(1, 2, -3_000_000_000)
            if self.mode in ('multiple_transitions', 'late_earlier_capture'):
                self.now = 102.2
                self.logs[2] += capture(2, 6, 2_100_000_000)
            if self.mode == 'late_earlier_capture':
                self.delayed_event = extra
            else:
                self.logs[1] += extra
        if self.isolated:
            self.isolated_log_reads[index] += 1
            if index == 1 and self.isolated_log_reads[index] == 2 and self.delayed_event:
                self.logs[1] += self.delayed_event
                self.delayed_event = None
        offset = int(parse_qs(query)["offset"][0])
        data = self.logs[index].encode()
        return {"offset": offset, "next_offset": len(data),
                "size": offset if self.mode == "size_race" else len(data), "text": data[offset:].decode()}

    def control(self, parsed, body):
        if parsed.path == "/isolate":
            assert body == {"trial_id": "trial-1", "lease_s": 15}
            self.isolated = True
            if self.mode.startswith("lost_"):
                raise OSError("request failed; deliberately secret " + TOKEN)
            return dict(self.fault)
        if parsed.path == "/state":
            fault = dict(self.fault)
            if self.mode == "lost_applying":
                fault["event"] = "applying"
            if self.mode == "lost_other_trial":
                fault["trial_id"] = "some-other-trial"
            return {"active": None if self.mode == "lost_last" else fault, "last": fault}
        if parsed.path == "/heal":
            assert body == {"trial_id": "trial-1"}
            self.isolated = False
            if self.mode == "heal_failed":
                raise OSError("unavailable")
            return {"event": "healed", "trial_id": "trial-1", "dry_run": False}
        raise AssertionError((method, parsed.path))


OBSERVER = "legacy"


@pytest.fixture(autouse=True, params=["legacy", "batched-snapshot-v1"])
def observer(request):
    """Every trial-level contract must hold under both observer transports."""
    global OBSERVER
    OBSERVER = request.param
    return request.param


def controller(fake, **kwargs):
    kwargs.setdefault("observer_mode", OBSERVER)
    return ElectionTrial(CONFIG, token=TOKEN, request=fake, clock=lambda: fake.now, sleep=fake.sleep, **kwargs)


def agent_gets(fake):
    return [c for c in fake.calls if c[0] == "GET" and c[2] != "127.0.0.1"]


def test_default_http_disables_proxies_redirects_and_uses_json():
    with patch("powder.deploy.election_trial.build_opener") as build:
        build.return_value.open.return_value = io.BytesIO(b'{"ok":true}')
        assert http_json("POST", "http://127.0.0.1:8771/write", body={"value": "trial"}) == {"ok": True}
        proxy, redirects = build.call_args.args
        assert proxy.proxies == {} and redirects.redirect_request(None, None, None, None, None, None) is None
        request = build.return_value.open.call_args.args[0]
        assert json.loads(request.data) == {"value": "trial"} and not request.has_header("Authorization")


@pytest.mark.parametrize("workers", [1, 3])
def test_success_source_timing_stale_duplicates_and_direct_rawput(workers):
    fake = ScriptedHTTP()
    trial = controller(fake, workers=workers)
    record = trial.run_trial("trial-1")
    assert record["status"] == "ok"
    assert record["old_leader"] == vars(NODES[0]) and record["new_leader"] == vars(NODES[1])
    assert record["source_event"]["term"] == 5  # Ignore isolated old peer's term 8.
    assert record["election_s"] == pytest.approx(1.9989)
    assert record["clock_uncertainty_s"] == pytest.approx(0.00050002)
    assert record["clock_step_error_s"] == 0
    assert record["diagnostics"]["rawput"]["elapsed_ns"] == 12_000_000
    assert record["election_s"] != record["diagnostics"]["rawput"]["elapsed_ns"] / 1e9
    assert len([call for call in fake.calls if call[1] == "/write"]) == 1
    assert len([call for call in fake.calls if call[1] == "/heal"]) == 1
    assert not fake.isolated and trial.poll_captures() == []
    assert len([event for event in trial.captures.values() if event.peer_id == 21 and event.term == 5]) == 1
    assert 999 not in {event.peer_id for event in trial.captures.values()}
    assert all(trial.offsets[node.name] == len(fake.logs[i].encode()) for i, node in enumerate(NODES))
    assert TOKEN not in json.dumps(record, allow_nan=False)
    trial.close()


@pytest.mark.parametrize('mode', ['multiple_transitions', 'late_earlier_capture'])
def test_first_replacement_not_later_higher_term_even_across_poll_race(mode):
    fake = ScriptedHTTP(mode)
    trial = controller(fake)
    record = trial.run_trial('trial-1')
    assert record['status'] == 'ok'
    assert record['source_event']['peer_id'] == NODES[1].peer_id
    assert record['source_event']['term'] == 5
    assert record['election_s'] == pytest.approx(1.9989)
    assert trial.latest_leader(after_term=4, exclude_peer_id=NODES[0].peer_id).term == 6
    assert min(fake.isolated_log_reads) >= 2
    trial.close()


@pytest.mark.parametrize("error", [None, -0.001, 0.002, float("inf"), float("nan"), True])
def test_bad_clock_stops_before_isolation(error):
    fake = ScriptedHTTP(clock_error=error)
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid" and record["reason"] == "unsynchronized_clock"
    assert not any(call[1] in ("/isolate", "/write") for call in fake.calls)
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("mode", ["dry_run", "watchdog", "dead", "no_trace"])
def test_live_health_required(mode):
    fake = ScriptedHTTP(mode)
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid" and record["reason"] == "unhealthy_agent"
    assert not any(call[1] == "/isolate" for call in fake.calls)


def test_clock_step_invalidates_but_always_heals():
    fake = ScriptedHTTP("step")
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid" and record["reason"] == "winner_clock_step"
    assert record["clock_step_error_s"] == pytest.approx(0.01)
    assert any(call[1] == "/heal" for call in fake.calls) and not fake.isolated


def test_timeout_is_retained_as_censored_and_healed():
    fake = ScriptedHTTP("timeout")
    record = controller(fake).run_trial("trial-1", deadline=100.2)
    assert record["status"] == "censored" and record["censored"] is True
    assert record["reason"] == "observe_timeout" and record["source_event"] is None
    assert record["fault"] == fake.fault and "election_s" not in record
    assert record["controller_elapsed_s"] == pytest.approx(0.2)
    assert fake.calls[-4][1] == "/heal" and not fake.isolated


@pytest.mark.parametrize("mode", ["lost_isolated", "lost_last"])
def test_lost_isolate_reply_recovers_only_original_confirmed_fault(mode):
    fake = ScriptedHTTP(mode)
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "ok" and record["fault_source"] == "state"
    assert record["fault"] == fake.fault and record["isolate_error"] == "OSError"
    assert len([call for call in fake.calls if call[1] == "/isolate"]) == 1
    assert any(call[1] == "/heal" for call in fake.calls) and not fake.isolated
    assert TOKEN not in json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("mode", ["lost_applying", "lost_other_trial"])
def test_uncertain_isolation_never_fabricates_t0_and_always_heals(mode):
    fake = ScriptedHTTP(mode)
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid" and record["reason"] == "isolation_unconfirmed"
    assert record["fault"] is None and "election_s" not in record
    assert not any(call[1] == "/write" for call in fake.calls)
    assert any(call[1] == "/heal" for call in fake.calls) and not fake.isolated


def test_agent_stat_read_append_race_keeps_valid_byte_cursors():
    fake = ScriptedHTTP("size_race")
    assert controller(fake).run_trial("trial-1")["status"] == "ok"


def test_delayed_higher_term_record_before_fault_is_invalid_not_retried():
    fake = ScriptedHTTP("stale_transition")
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid" and "election_s" not in record
    assert record["source_event"]["wall_ns"] < record["fault"]["wall_before_ns"]
    assert not any(call[1] == "/write" for call in fake.calls) and not fake.isolated


def test_rawput_timeout_is_explicit_with_source_and_rpc_diagnostics():
    fake = ScriptedHTTP("rpc_timeout")
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "censored" and record["reason"] == "rawput_timeout"
    assert record["election_s"] == pytest.approx(1.9989)
    assert record["diagnostics"]["rawput_controller_elapsed_s"] == pytest.approx(0.1)
    assert not fake.isolated


@pytest.mark.parametrize("mode", ["write_failed", "heal_failed"])
def test_unconfirmed_write_or_cleanup_stops_trial(mode):
    fake = ScriptedHTTP(mode)
    record = controller(fake).run_trial("trial-1")
    assert record["status"] == "invalid"
    assert len([call for call in fake.calls if call[1] == "/heal"]) == 1


def test_observer_modes_give_identical_source_records_and_four_fewer_wan_waves():
    records, gets = {}, {}
    for mode in ("legacy", "batched-snapshot-v1"):
        fake = ScriptedHTTP()
        trial = controller(fake, observer_mode=mode)
        records[mode] = trial.run_trial("trial-1")
        gets[mode] = agent_gets(fake)
        trial.close()
    legacy, batched = records["legacy"], records["batched-snapshot-v1"]
    assert legacy["status"] == batched["status"] == "ok"
    for key in ("source_event", "old_leader", "new_leader", "fault", "election_s",
                "election_interval_s", "clock_uncertainty_s", "clock_step_error_s"):
        assert legacy[key] == batched[key]
    assert (legacy["observer_mode"], batched["observer_mode"]) == ("legacy", "batched-snapshot-v1")
    # Synthetic request-count result only; not a runtime or recovery measurement.
    assert len(gets["legacy"]) - len(gets["batched-snapshot-v1"]) == 4 * len(NODES)
    assert sum(c[1] == "/snapshot" for c in gets["batched-snapshot-v1"]) == 2 * len(NODES)
    assert not any(c[1] == "/clock" for c in gets["batched-snapshot-v1"])
    assert sum(c[1] == "/health" for c in gets["batched-snapshot-v1"]) == len(NODES)  # post-heal only


@pytest.mark.parametrize("mode", ["snapshot_shape", "snapshot_error"])
def test_bad_snapshot_never_falls_back_and_never_isolates(mode):
    fake = ScriptedHTTP(mode)
    record = controller(fake, observer_mode="batched-snapshot-v1").run_trial("trial-1")
    assert record["status"] == "invalid"
    assert not any(c[1] in ("/isolate", "/clock", "/log", "/health", "/write") for c in fake.calls)


@pytest.mark.parametrize("error", [float("nan"), float("inf")])
def test_batched_invalid_clocks_are_retained_as_json_safe_metadata(error):
    fake = ScriptedHTTP(clock_error=error)
    record = controller(fake, observer_mode="batched-snapshot-v1").run_trial("trial-1")
    assert record["reason"] == "unsynchronized_clock"
    assert set(record["clocks"]["pre"]) == {n.name for n in NODES}
    assert all(c["chrony_error_s"] == repr(error) for c in record["clocks"]["pre"].values())
    assert set(record["health"]["pre"]) == {n.name for n in NODES}
    json.dumps(record, allow_nan=False)


def test_unknown_observer_mode_is_rejected():
    with pytest.raises(ValueError, match="observer"):
        ElectionTrial(CONFIG, token=TOKEN, observer_mode="fallback")
