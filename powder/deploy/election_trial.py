"""One source-timed election trial; fleet policy and workloads belong to the caller."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .election_timing import clock_step_error, election_duration, parse_captures


@dataclass(frozen=True)
class Node:
    name: str
    store_id: int
    peer_id: int
    addr: str
    agent_url: str
    region: str


@dataclass(frozen=True)
class TrialConfig:
    region_id: int
    conf_ver: int
    version: int
    nodes: tuple[Node, ...]
    pd_url: str  # Retained metadata; leadership comes from source captures, not PD.
    gateway_url: str
    probe_key: str = "probe"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None  # Never forward an agent bearer to a redirect destination.


def http_json(method, url, *, body=None, headers=None, timeout=3.0):
    """Direct, nonretrying JSON request; ignores environment proxy settings."""
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    request = Request(url, data=data, method=method,
                      headers={"Accept": "application/json", "Content-Type": "application/json", **(headers or {})})
    try:
        with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as response:
            result = json.load(response)
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError("HTTP timeout") from None
        raise
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object")
    return result


class _Invalid(ValueError):
    pass


class ElectionTrial:
    """Keep cursors across trials. A non-ok result must stop the caller's batch.

    ``request(method, url, *, body, headers, timeout)`` returns a JSON dict.
    ``clock``/``deadline`` use monotonic seconds. Deadlines bound measurement;
    mandatory healing and postflight health checks use bounded requests afterward.
    """

    def __init__(self, config: TrialConfig, *, token: str, request=http_json,
                 clock=time.monotonic, sleep=time.sleep, poll_s=0.05,
                 max_clock_error_s=0.0015, max_uncertainty_s=0.005, workers=1,
                 observer_mode="legacy"):
        if observer_mode not in ("legacy", "batched-snapshot-v1"):
            raise ValueError("unsupported observer mode")
        self.observer_mode = observer_mode
        self.config, self.token, self.request = config, token, request
        self.clock, self.sleep, self.poll_s = clock, sleep, poll_s
        self.max_clock_error_s, self.max_uncertainty_s = max_clock_error_s, max_uncertainty_s
        self.nodes = {node.peer_id: node for node in config.nodes}
        if (not self.nodes or len(self.nodes) != len(config.nodes)
                or len({node.name for node in config.nodes}) != len(config.nodes)
                or not math.isfinite(poll_s) or poll_s <= 0):
            raise ValueError("nonempty unique voters and a positive poll interval required")
        self.offsets = {node.name: 0 for node in config.nodes}
        self.captures = {}
        if type(workers) is not int or not 1 <= workers <= len(config.nodes):
            raise ValueError("workers must be between one and the number of voters")
        self.pool = ThreadPoolExecutor(workers) if workers > 1 else None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def _map(self, fn):
        return list(self.pool.map(fn, self.config.nodes)) if self.pool else [fn(n) for n in self.config.nodes]

    def _call(self, method, url, *, body=None, headers=None, deadline=None):
        remaining = 3.0 if deadline is None else min(3.0, deadline - self.clock())
        if remaining <= 0:
            raise TimeoutError("trial deadline")
        return self.request(method, url, body=body, headers=headers or {}, timeout=remaining)

    def _agent(self, node, path, *, body=None, deadline=None):
        return self._call("GET" if body is None else "POST", node.agent_url.rstrip("/") + path,
                          body=body, headers={"Authorization": "Bearer " + self.token}, deadline=deadline)

    @staticmethod
    def _safe_metadata(value):
        if isinstance(value, float) and not math.isfinite(value):
            return repr(value)
        if isinstance(value, dict):
            return {key: ElectionTrial._safe_metadata(item) for key, item in value.items()}
        if isinstance(value, list):
            return [ElectionTrial._safe_metadata(item) for item in value]
        return value

    @staticmethod
    def _check_health(state):
        if (not isinstance(state, dict) or state.get("dry_run") is not False
                or state.get("watchdog_failures") != 0 or state.get("watchdog_error")
                or state.get("active") is not None
                or ("process_alive" in state and state["process_alive"] is not True)
                or ("trace_directory_exists" in state and state["trace_directory_exists"] is not True)):
            raise _Invalid("unhealthy_agent")

    def _health(self, into, deadline=None):
        states = self._map(lambda n: (n, self._agent(n, "/health", deadline=deadline)))
        for node, state in states:
            into[node.name] = self._safe_metadata(state)
        for node, _ in states:
            self._check_health(into[node.name])

    def _read_capture_chunks(self, node, offset, *, first=None, deadline=None):
        events = []
        chunk = first if first is not None else self._agent(node, f"/log?offset={offset}", deadline=deadline)
        while True:
            if (not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str)
                    or any(type(chunk.get(key)) is not int for key in ("offset", "next_offset", "size"))):
                raise _Invalid("invalid_capture_cursor_or_partial_record")
            text, end, size = chunk["text"], chunk["next_offset"], chunk["size"]
            if (chunk["offset"] != offset or end != offset + len(text.encode("utf-8"))
                    or size < offset or (end == offset and size > end)):
                raise _Invalid("invalid_capture_cursor_or_partial_record")
            for event in parse_captures(text):
                if event.peer_id not in self.nodes:
                    continue
                if event.peer_id != node.peer_id:
                    raise _Invalid("capture_source_mismatch")
                events.append(event)
            offset = end
            if end >= size:
                return node, offset, events
            chunk = self._agent(node, f"/log?offset={offset}", deadline=deadline)

    def _ingest_capture_reads(self, reads):
        fresh = []
        for node, offset, events in reads:
            self.offsets[node.name] = offset
            for event in events:
                key = (event.peer_id, event.term)
                if key in self.captures and self.captures[key] != event:
                    raise _Invalid("conflicting_duplicate_capture")
                if key not in self.captures:
                    self.captures[key] = event
                    fresh.append(event)
        return fresh

    def poll_captures(self, *, deadline=None):
        """Drain complete CSV records using byte offsets; return unseen target events."""
        return self._ingest_capture_reads(self._map(lambda node:
            self._read_capture_chunks(node, self.offsets[node.name], deadline=deadline)))

    def snapshot_observation(self, *, deadline, clocks_into, health_into=None):
        """One health->clock->capture bundle per voter; never silently fall back."""
        health = {} if health_into is None else health_into
        def fetch(node):
            offset = self.offsets[node.name]
            response = self._agent(node, f"/snapshot?offset={offset}", deadline=deadline)
            clocks_into[node.name] = self._safe_metadata(response.get("clock"))
            health[node.name] = self._safe_metadata(response.get("health"))
            if set(response) != {"health", "clock", "capture"} or not isinstance(response["capture"], dict):
                raise _Invalid("invalid_observer_snapshot")
            return self._read_capture_chunks(node, offset, first=response["capture"], deadline=deadline)
        reads = self._map(fetch)
        for node in self.config.nodes:
            if health_into is not None:
                self._check_health(health[node.name])
                # Unlike legacy HTTP health, snapshot HTTP200 is not a health verdict.
                if (health[node.name].get("process_alive") is not True
                        or health[node.name].get("trace_directory_exists") is not True):
                    raise _Invalid("unhealthy_agent")
            self._check_clock(clocks_into[node.name])
        self._ingest_capture_reads(reads)
        return clocks_into

    def latest_leader(self, *, after_term=0, exclude_peer_id=None):
        """Latest captured term, never an asynchronous log/PD observation time."""
        candidates = [event for event in self.captures.values()
                      if event.term > after_term and event.peer_id != exclude_peer_id]
        latest = max(candidates, key=lambda event: event.term, default=None)
        if latest and sum(event.term == latest.term for event in candidates) != 1:
            raise _Invalid("ambiguous_leader_term")
        return latest

    def first_replacement_leader(self, *, after_term, exclude_peer_id):
        """Primary endpoint is the first captured replacement, not the highest term.

        Do not discard pre-fault timestamps here: they invalidate the trial in
        election_duration instead of silently selecting a later convenient event.
        """
        candidates = [event for event in self.captures.values()
                      if event.term > after_term and event.peer_id != exclude_peer_id]
        first = min(candidates, key=lambda event: event.wall_ns, default=None)
        if first and sum(event.term == first.term for event in candidates) != 1:
            raise _Invalid("ambiguous_leader_term")
        return first

    def _check_clock(self, snap):
        if not isinstance(snap, dict):
            raise _Invalid("unsynchronized_clock")
        error = snap.get("chrony_error_s")
        if (isinstance(error, bool) or not isinstance(error, (float, int))
                or not math.isfinite(error) or not 0 <= error <= self.max_clock_error_s
                or any(type(snap.get(key)) is not int or snap[key] <= 0
                       for key in ("wall_ns", "mono_before_ns", "mono_after_ns"))
                or not 0 <= snap["mono_after_ns"] - snap["mono_before_ns"] <= self.max_uncertainty_s * 1e9):
            raise _Invalid("unsynchronized_clock")

    def snapshot_clocks(self, *, deadline=None, into=None):
        """Validate synchronization; optional ``into`` retains even a failing snapshot."""
        snapshots = {} if into is None else into
        def fetch(node):
            snap = self._safe_metadata(self._agent(node, "/clock", deadline=deadline))
            snapshots[node.name] = snap
        self._map(fetch)  # Retain/sanitize every fetched node before validating any.
        for node in self.config.nodes:
            self._check_clock(snapshots[node.name])
        return snapshots

    def _isolate(self, node, trial_id, record, deadline):
        def confirmed(fault):
            return (isinstance(fault, dict) and fault.get("trial_id") == trial_id
                    and fault.get("event") == "isolated" and fault.get("dry_run") is False)

        try:
            fault = self._agent(node, "/isolate", body={"trial_id": trial_id, "lease_s": 15}, deadline=deadline)
        except Exception as exc:
            record["isolate_error"] = type(exc).__name__  # Never serialize exception text/secrets.
            fault = None
        if confirmed(fault):
            record["fault_source"] = "isolate"
            return fault
        state = record["isolate_state"] = self._agent(node, "/state")
        for fault in (state.get("active"), state.get("last")):
            if confirmed(fault):
                record["fault_source"] = "state"
                return fault
        raise _Invalid("isolation_unconfirmed")

    def run_trial(self, trial_id: str, *, deadline=None, timeout_s=10.0):
        """Return one JSON-ready ok/censored/invalid record; never retry/discard a trial.

        ``deadline`` is absolute monotonic time, otherwise use ``timeout_s``.
        Measurement is additionally capped at 14 s, below the agent's 15 s lease.
        ``election_s``/interval/uncertainty use source time only; RPC is diagnostic.
        """
        started = self.clock()
        requested = started + timeout_s if deadline is None else deadline
        if not math.isfinite(requested) or requested <= started:
            raise ValueError("a finite future deadline is required")
        end = min(started + 14.0, requested)
        record = {"trial_id": trial_id, "status": "invalid", "censored": False,
                  "region_id": self.config.region_id, "conf_ver": self.config.conf_ver,
                  "version": self.config.version, "pd_url": self.config.pd_url,
                  "old_leader": None, "new_leader": None, "fault": None, "source_event": None,
                  "clocks": {"pre": {}, "post": {}}, "health": {"pre": {}, "post": {}},
                  "diagnostics": {}, "observer_mode": self.observer_mode}
        old = None
        attempted = False
        stage = "preflight"
        try:
            if self.observer_mode == "batched-snapshot-v1":
                self.snapshot_observation(deadline=end, clocks_into=record["clocks"]["pre"],
                                          health_into=record["health"]["pre"])
            else:
                self._health(record["health"]["pre"], end)
                self.poll_captures(deadline=end)
                self.snapshot_clocks(deadline=end, into=record["clocks"]["pre"])
                self.poll_captures(deadline=end)
            baseline = self.latest_leader()
            if baseline is None:
                raise _Invalid("missing_initial_leader_capture")
            old = self.nodes[baseline.peer_id]
            record.update(old_leader=asdict(old), old_source_event=baseline.as_dict())
            stage, attempted = "isolate", True
            fault_requested = self.clock()
            record["diagnostics"]["fault_request_after_start_s"] = fault_requested - started
            record["fault"] = self._isolate(old, trial_id, record, end)
            stage = "observe"
            while True:
                self.poll_captures(deadline=end)
                event = self.first_replacement_leader(after_term=baseline.term, exclude_peer_id=old.peer_id)
                if event is not None:
                    # A faster node's read can precede its transition while a
                    # slower node already returns a later transition. Drain once
                    # more before choosing the first event across voter files.
                    if self.observer_mode == "legacy":
                        self.poll_captures(deadline=end)
                        event = self.first_replacement_leader(after_term=baseline.term, exclude_peer_id=old.peer_id)
                    break
                remaining = end - self.clock()
                if remaining <= 0:
                    raise TimeoutError("leader observation deadline")
                self.sleep(min(self.poll_s, remaining))
            winner = self.nodes[event.peer_id]
            record.update(new_leader=asdict(winner), source_event=event.as_dict())
            record["diagnostics"]["observed_after_fault_request_s"] = self.clock() - fault_requested
            stage = "postclock"
            if self.observer_mode == "batched-snapshot-v1":
                self.snapshot_observation(deadline=end, clocks_into=record["clocks"]["post"])
                event = self.first_replacement_leader(after_term=baseline.term, exclude_peer_id=old.peer_id)
                if event is None:
                    raise _Invalid("missing_replacement_capture")
                winner = self.nodes[event.peer_id]
                record.update(new_leader=asdict(winner), source_event=event.as_dict())
            else:
                self.snapshot_clocks(deadline=end, into=record["clocks"]["post"])
            step = record["clock_step_error_s"] = clock_step_error(event, record["clocks"]["pre"][winner.name])
            if not math.isfinite(step) or step > self.max_clock_error_s:
                raise _Invalid("winner_clock_step")
            bounds = {node.name: max(record["clocks"][when][node.name]["chrony_error_s"]
                                     for when in ("pre", "post")) for node in (old, winner)}
            record.update(election_duration(event, record["fault"], old_clock_error_s=bounds[old.name],
                                           winner_clock_error_s=bounds[winner.name],
                                           max_uncertainty_s=self.max_uncertainty_s))
            stage = "rawput"
            write_started = self.clock()
            record["diagnostics"]["rawput_started_after_fault_request_s"] = write_started - fault_requested
            reply = self._call("POST", self.config.gateway_url.rstrip("/") + "/write", deadline=end,
                               body={"addr": winner.addr, "region_id": self.config.region_id,
                                     "conf_ver": self.config.conf_ver, "version": self.config.version,
                                     "peer_id": winner.peer_id, "store_id": winner.store_id,
                                     "key": self.config.probe_key, "value": trial_id,
                                     "timeout_ms": max(1, min(1000, int((end - write_started) * 1000)))})
            record["diagnostics"]["rawput"] = reply
            if reply.get("ok") is not True:
                raise _Invalid("rawput_unconfirmed")
            record["status"] = "ok"
        except TimeoutError:
            record.update(status="censored", censored=True, reason=stage + "_timeout")
            record["diagnostics"]["censored_after_start_s"] = self.clock() - started
        except _Invalid as exc:
            record.update(status="invalid", reason=str(exc))
        except Exception as exc:
            record.update(status="invalid", reason=stage + ":" + type(exc).__name__)
        finally:
            if stage == "rawput":
                record["diagnostics"]["rawput_controller_elapsed_s"] = self.clock() - write_started
            if attempted:
                try:
                    record["heal"] = self._agent(old, "/heal", body={"trial_id": trial_id})
                    if (record["heal"].get("event") != "healed" or record["heal"].get("trial_id") != trial_id
                            or record["heal"].get("dry_run") is not False):
                        raise _Invalid("healing_unconfirmed")
                    self._health(record["health"]["post"])
                except Exception as exc:
                    record.setdefault("reason", "cleanup_failed")
                    record.update(status="invalid", cleanup_error=type(exc).__name__)
            record["controller_elapsed_s"] = self.clock() - started
        return record
