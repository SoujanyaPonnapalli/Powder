"""No-root safety tests: never run iptables or deploy anything."""
import importlib.util
import json
import os
import subprocess
import threading
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[1] / "infra/tidb/election_agent.py"
_SPEC = importlib.util.spec_from_file_location("calibration_fault_agent", _PATH)
A = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(A)


def config(tmp_path, **extra):
    return {"handle": "test-rf3", "peers": ["10.1.0.2", "10.2.0.3"], "log_file": str(tmp_path / "tikv.log"),
            "audit_file": str(tmp_path / "audit.jsonl"), **extra}


class Clock:
    def __init__(self):
        self.ns = 10_000_000_000

    def __call__(self):
        return self.ns


def test_atomic_peer_only_chain_and_idempotent_fault_with_owned_heal(tmp_path):
    calls = []

    def run(cmd, **kw):
        calls.append((cmd, kw))
        return SimpleNamespace(returncode=1 if "-C" in cmd else 0)

    c = A.FaultController(config(tmp_path), run=run)
    c.initialize()
    initial = calls[-1][1]["input"]
    assert f"-I INPUT 1 -j {c.chain}" in initial and f"-I OUTPUT 1 -j {c.chain}" in initial
    assert "DROP" not in initial
    fault = c.isolate("trial-1", lease_s=10)
    count = len(calls)
    assert c.isolate("trial-1", lease_s=10) == fault and len(calls) == count
    script = calls[-1][1]["input"]
    assert script.count("COMMIT") == 1
    assert script.count("-j DROP") == 4
    assert "0.0.0.0/0" not in script and "-F INPUT" not in script and "-F OUTPUT" not in script
    assert f"-F {c.chain}" in script
    with pytest.raises(ValueError, match="another trial"):
        c.isolate("trial-2")
    with pytest.raises(ValueError, match="does not own"):
        c.heal("trial-2")
    assert c.active is not None
    c.heal("trial-1")
    assert c.active is None and "DROP" not in calls[-1][1]["input"]
    records = [json.loads(s) for s in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [r["event"] for r in records] == ["initialized", "isolated", "healed"]


def test_local_monotonic_lease_heals_without_controller_even_if_wall_clock_changes(tmp_path):
    wall, mono = Clock(), Clock()
    c = A.FaultController(config(tmp_path, dry_run=True), wall=wall, mono=mono)
    c.initialize()
    fault = c.isolate("trial", lease_s=1)
    wall.ns += 3600_000_000_000
    mono.ns += 999_000_000
    c.tick()
    assert c.active is not None
    mono.ns += 1_000_000
    c.tick()
    assert c.active is None and c.last["reason"] == "lease_expired"
    assert fault["lease_deadline_mono_ns"] == 11_000_000_000


@pytest.mark.parametrize("trial,lease", [("bad\nID", 1), ("", 1), ("x", 0), ("x", 16), ("x", float("nan")), ("x", True)])
def test_rejects_bad_trial_ids_and_unbounded_leases(tmp_path, trial, lease):
    c = A.FaultController(config(tmp_path, dry_run=True))
    with pytest.raises(ValueError):
        c.isolate(trial, lease)
    assert c.active is None


@pytest.mark.parametrize("peers", [[], ["8.8.8.8"], ["not-an-ip"], ["::1"]])
def test_refuses_empty_or_public_peer_scope(tmp_path, peers):
    with pytest.raises(ValueError):
        A.FaultController(config(tmp_path, peers=peers))


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_refuses_ambiguous_dry_run_configuration(tmp_path, value):
    with pytest.raises(ValueError, match="JSON boolean"):
        A.FaultController(config(tmp_path, dry_run=value))


def test_lease_stays_armed_if_restore_times_out_after_possible_kernel_commit(tmp_path):
    wall, mono = Clock(), Clock()
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(cmd, 4)
        return SimpleNamespace(returncode=0)

    c = A.FaultController(config(tmp_path), run=run, wall=wall, mono=mono)
    with pytest.raises(subprocess.TimeoutExpired):
        c.isolate("uncertain-apply", lease_s=1)
    assert c.active["event"] == "applying" and "apply_error" in c.active
    mono.ns += 1_000_000_000
    c.tick()
    assert c.active is None and c.last["reason"] == "lease_expired"
    assert "DROP" not in calls[-1][1]["input"]


def test_watched_process_identity_is_not_just_a_reused_pid(tmp_path):
    pid = os.getpid()
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    c = A.FaultController(config(tmp_path, dry_run=True, process_pid=pid, process_start_ticks=ticks))
    assert c.state()['process_alive'] is True
    c.process_start_ticks += 1
    assert c.state()['process_alive'] is False


def test_chrony_bound_requires_sync_and_all_error_terms():
    text = "System time     : 0.0002 seconds slow of NTP time\nRoot delay      : 0.0004 seconds\nRoot dispersion : 0.0003 seconds\nLeap status     : Normal\n"
    assert A.chrony_error(text) == pytest.approx(0.0007)
    assert A.chrony_error(text.replace("Normal", "Not synchronised")) is None
    assert A.chrony_error(text.replace("Root dispersion", "Unknown")) is None
    assert A.chrony_error("") is None


_TOKEN = "offline-test-token-" * 2
_CLOCK_SNAPSHOT = {"wall_ns": 1000, "mono_before_ns": 100, "mono_after_ns": 101,
                   "chrony_error_s": 0.001, "chrony_tracking": "mocked offline"}


@pytest.fixture
def agent_http(tmp_path, monkeypatch):
    def no_subprocess(*args, **kwargs):
        raise AssertionError("HTTP tests must not execute subprocesses")

    controller = A.FaultController(config(tmp_path, dry_run=True), run=no_subprocess)
    monkeypatch.setattr(A, "clock_snapshot", lambda: dict(_CLOCK_SNAPSHOT))
    server = A.ThreadingHTTPServer(("127.0.0.1", 0), A.make_handler(controller, _TOKEN))
    server.daemon_threads = True
    worker = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    worker.start()

    def get(path, authorization="Bearer " + _TOKEN):
        headers = {} if authorization is None else {"Authorization": authorization}
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    try:
        yield SimpleNamespace(controller=controller, get=get)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        assert not worker.is_alive()


def test_snapshot_samples_health_then_clock_then_capture(agent_http, monkeypatch):
    c = agent_http.controller
    c.log_file.write_text("before clock\n")
    events = []
    state, read_chunk = c.state, A._read_log_chunk

    def health():
        events.append("health")
        return state()

    def clock():
        events.append("clock")
        with c.log_file.open("a") as f:
            f.write("after clock\n")
        return dict(_CLOCK_SNAPSHOT)

    def capture(*args):
        events.append("capture")
        return read_chunk(*args)

    monkeypatch.setattr(c, "state", health)
    monkeypatch.setattr(A, "clock_snapshot", clock)
    monkeypatch.setattr(A, "_read_log_chunk", capture)
    status, doc = agent_http.get("/snapshot?offset=0")
    assert status == 200
    assert events == ["health", "clock", "capture"]
    assert list(doc) == ["health", "clock", "capture"]
    assert doc["health"] == state()
    assert doc["clock"] == _CLOCK_SNAPSHOT
    text = "before clock\nafter clock\n"
    assert doc["capture"] == {"offset": 0, "next_offset": len(text), "size": len(text), "text": text}


def test_snapshot_does_not_mutate_or_renew_even_an_expired_lease(agent_http):
    c = agent_http.controller
    mono = Clock()
    c.mono = mono
    c.isolate("read-only", lease_s=1)
    before = json.loads(json.dumps(c.state()))
    audit = c.audit.read_bytes()
    mono.ns += 2_000_000_000
    status, doc = agent_http.get("/snapshot?offset=0")
    assert status == 200 and doc["health"] == before
    assert c.state() == before
    assert c.audit.read_bytes() == audit


@pytest.mark.parametrize("callback", ["clock_snapshot", "_read_log_chunk"])
def test_snapshot_releases_controller_lock_before_slow_callbacks(agent_http, monkeypatch, callback):
    c = agent_http.controller
    original = getattr(A, callback)
    acquired = []

    def checked(*args):
        def probe():
            locked = c.lock.acquire(timeout=0.5)
            acquired.append(locked)
            if locked:
                c.lock.release()

        worker = threading.Thread(target=probe, daemon=True)
        worker.start()
        worker.join(timeout=1)
        return original(*args)

    monkeypatch.setattr(A, callback, checked)
    status, _ = agent_http.get("/snapshot?offset=0")
    assert status == 200 and acquired == [True]


@pytest.mark.parametrize("unhealthy", [None, "watchdog_failures", "process_alive", "trace_directory_exists"])
def test_snapshot_keeps_unhealthy_state_visible_without_changing_health_status(agent_http, monkeypatch, unhealthy):
    state = agent_http.controller.state()
    if unhealthy is not None:
        state[unhealthy] = 1 if unhealthy == "watchdog_failures" else False
    monkeypatch.setattr(agent_http.controller, "state", lambda: dict(state))
    assert agent_http.get("/health") == (503 if unhealthy else 200, state)
    assert agent_http.get("/state") == (200, state)
    status, doc = agent_http.get("/snapshot?offset=0")
    assert status == 200 and doc["health"] == state
    assert doc["clock"] == _CLOCK_SNAPSHOT


@pytest.mark.parametrize("endpoint", ["/snapshot", "/health", "/state", "/clock", "/log"])
@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "not-a-bearer-token"])
def test_observer_routes_require_authentication_before_collecting_data(agent_http, monkeypatch, endpoint, authorization):
    calls = []

    def unexpected(*args):
        calls.append(args)
        raise AssertionError("unauthenticated request collected data")

    monkeypatch.setattr(agent_http.controller, "state", unexpected)
    monkeypatch.setattr(A, "clock_snapshot", unexpected)
    monkeypatch.setattr(A, "_read_log_chunk", unexpected)
    assert agent_http.get(endpoint, authorization) == (403, {"error": "forbidden"})
    assert calls == []


def test_existing_clock_and_unknown_routes_are_unchanged(agent_http):
    assert agent_http.get("/clock") == (200, _CLOCK_SNAPSHOT)
    assert agent_http.get("/unknown") == (404, {"error": "unknown endpoint"})
    assert agent_http.get("/snapshot/arbitrary-path") == (404, {"error": "unknown endpoint"})


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
@pytest.mark.parametrize("query,offset,text", [
    ("", 0, "α\nβ\n"),
    ("?offset=0&limit=2", 0, ""),
    ("?offset=0&limit=3", 0, "α\n"),
    ("?offset=3&limit=3", 3, "β\n"),
    ("?offset=0&limit=0", 0, ""),
    ("?offset=0&limit=-10", 0, ""),
    ("?offset=end", 13, ""),
    ("?offset=13", 13, ""),
])
def test_log_and_snapshot_share_byte_cursor_limit_and_newline_semantics(agent_http, endpoint, query, offset, text):
    data = "α\nβ\npartial".encode("utf-8")
    agent_http.controller.log_file.write_bytes(data)
    status, doc = agent_http.get(endpoint + query)
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": offset, "next_offset": offset + len(text.encode("utf-8")),
                     "size": len(data), "text": text}


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
def test_log_and_snapshot_wait_for_partial_utf8_line_completion(agent_http, endpoint):
    path = agent_http.controller.log_file
    path.write_bytes(b"first\n\xe2\x82")
    status, doc = agent_http.get(endpoint + "?offset=0")
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": 0, "next_offset": 6, "size": 8, "text": "first\n"}
    with path.open("ab") as f:
        f.write(b"\xac\nlast")
    status, doc = agent_http.get(endpoint + "?offset=6")
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": 6, "next_offset": 10, "size": 14, "text": "€\n"}


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
def test_log_and_snapshot_cap_limit_and_read_only_configured_file(agent_http, tmp_path, endpoint):
    text = "x" * 262143 + "\n"
    agent_http.controller.log_file.write_text(text + "later\n")
    other = tmp_path / "other.log"
    other.write_text("must not be returned\n")
    status, doc = agent_http.get(endpoint + f"?offset=0&limit=999999&path={other}")
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": 0, "next_offset": 262144, "size": 262150, "text": text}


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
def test_log_and_snapshot_allow_missing_configured_file(agent_http, endpoint):
    status, doc = agent_http.get(endpoint + "?offset=0")
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": 0, "next_offset": 0, "size": 0, "text": ""}


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
def test_log_and_snapshot_preserve_pre_read_size_when_file_is_appended(agent_http, monkeypatch, endpoint):
    path = agent_http.controller.log_file
    path.write_bytes(b"old\n")

    class AppendOnOpen:
        parent = path.parent
        exists = path.exists
        stat = path.stat

        def open(self, mode):
            with path.open("ab") as f:
                f.write(b"new\n")
            return path.open(mode)

    monkeypatch.setattr(agent_http.controller, "log_file", AppendOnOpen())
    status, doc = agent_http.get(endpoint + "?offset=0")
    chunk = doc["capture"] if endpoint == "/snapshot" else doc
    assert status == 200
    assert chunk == {"offset": 0, "next_offset": 8, "size": 4, "text": "old\nnew\n"}


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
@pytest.mark.parametrize("query", ["offset=-1", "offset=99", "offset=bad", "offset=end&offset=0",
                                   "offset=0&limit=bad", "offset=0&limit=1e9"])
def test_log_and_snapshot_reject_invalid_cursors_and_limits(agent_http, endpoint, query):
    agent_http.controller.log_file.write_text("line\n")
    status, doc = agent_http.get(endpoint + "?" + query)
    assert status == 409
    if endpoint == "/snapshot":
        assert doc == {"error": "snapshot fetch failed", "stage": "capture"}
    else:
        assert set(doc) == {"error"}
        expected = "invalid log offset or log rotated" if query in ("offset=-1", "offset=99") else "invalid literal"
        assert expected in doc["error"]


@pytest.mark.parametrize("endpoint", ["/log", "/snapshot"])
def test_log_and_snapshot_reject_invalid_utf8_complete_lines(agent_http, endpoint):
    agent_http.controller.log_file.write_bytes(b"\xff\n")
    status, doc = agent_http.get(endpoint + "?offset=0")
    assert status == 409
    if endpoint == "/snapshot":
        assert doc == {"error": "snapshot fetch failed", "stage": "capture"}
    else:
        assert "utf-8" in doc["error"]


@pytest.mark.parametrize("stage,exception,status", [
    ("health", RuntimeError, 500),
    ("clock", OSError, 500),
    ("capture", OSError, 409),
    ("capture", ValueError, 409),
    ("capture", RuntimeError, 500),
])
def test_snapshot_fetch_errors_are_bounded_structured_and_do_not_leak_credentials(agent_http, monkeypatch,
                                                                                stage, exception, status):
    calls = []
    state = agent_http.controller.state()

    def callback(name, result):
        def collect(*args):
            calls.append(name)
            if name == stage:
                raise exception("Bearer " + _TOKEN + "x" * 10000)
            return result
        return collect

    monkeypatch.setattr(agent_http.controller, "state", callback("health", state))
    monkeypatch.setattr(A, "clock_snapshot", callback("clock", dict(_CLOCK_SNAPSHOT)))
    monkeypatch.setattr(A, "_read_log_chunk", callback("capture", {}))
    actual_status, doc = agent_http.get("/snapshot?offset=0")
    assert actual_status == status
    assert doc == {"error": "snapshot fetch failed", "stage": stage}
    assert len(json.dumps(doc)) < 100 and _TOKEN not in json.dumps(doc)
    assert calls == ["health", "clock", "capture"][:["health", "clock", "capture"].index(stage) + 1]
