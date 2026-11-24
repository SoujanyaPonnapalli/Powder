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
            return {"dry_run": self.mode == "dry_run", "watchdog_failures": int(self.mode == "watchdog"),
                    "watchdog_error": None, "active": None, "process_alive": self.mode != "dead"}
        if parsed.path == "/clock":
            elapsed = int((self.now - 100) * 1e9)
            mono = (index + 1) * 100_000_000_000 + elapsed
            return {"wall_ns": WALL + elapsed, "mono_before_ns": mono - 5,
                    "mono_after_ns": mono + 5, "chrony_error_s": self.clock_error}
        if parsed.path == "/log":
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
            offset = int(parse_qs(parsed.query)["offset"][0])
            data = self.logs[index].encode()
            return {"offset": offset, "next_offset": len(data),
                    "size": offset if self.mode == "size_race" else len(data), "text": data[offset:].decode()}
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


def controller(fake, **kwargs):
    return ElectionTrial(CONFIG, token=TOKEN, request=fake, clock=lambda: fake.now, sleep=fake.sleep, **kwargs)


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


@pytest.mark.parametrize("mode", ["dry_run", "watchdog", "dead"])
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
