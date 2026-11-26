#!/usr/bin/env python3
"""Private, authenticated, scoped fault/log/clock agent for election calibration.

Runs as root ONLY on disposable benchmark voters. It owns one empty netfilter
chain, reached first from INPUT/OUTPUT; one atomic restore fills/empties that
chain. A local monotonic lease heals partitions even if the controller is lost.
No endpoint runs arbitrary commands or reads arbitrary paths. See figs-04 plan.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import re
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


class FaultController:
    def __init__(self, config, *, run=subprocess.run, wall=time.time_ns, mono=time.monotonic_ns):
        self.run, self.wall, self.mono = run, wall, mono
        self.peers = sorted(set(config["peers"]))
        if not self.peers or any(not ipaddress.IPv4Address(p).is_private for p in self.peers):
            raise ValueError("peers must be a nonempty fixed list of private IPs")
        handle = str(config["handle"])
        self.chain = "PWE_" + hashlib.sha256(handle.encode()).hexdigest()[:16]
        self.dry_run = config.get("dry_run", False)
        if type(self.dry_run) is not bool:
            raise ValueError("dry_run must be a JSON boolean")
        self.log_file = Path(config["log_file"])
        self.process_pid = config.get("process_pid")
        self.process_start_ticks = config.get("process_start_ticks")
        if self.process_pid is not None and (type(self.process_pid) is not int or self.process_pid <= 0
                or type(self.process_start_ticks) is not int or self.process_start_ticks <= 0):
            raise ValueError("watched process requires a positive PID and start tick")
        self.audit = Path(config["audit_file"])
        self.audit.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.active = None
        self.last = None
        self.watchdog_error = None
        self.watchdog_failures = 0

    def _record(self, record):
        with self.audit.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
            f.flush()

    def _restore(self, body):
        if not self.dry_run:
            self.run(["iptables-restore", "--noflush", "--wait", "2"], input="*filter\n" + body + "COMMIT\n",
                     text=True, capture_output=True, check=True, timeout=4)

    def initialize(self):
        # Called only on a disposable voter. Remove only this handle's old jumps
        # after a crash/restart, then attach the empty owned chain first.
        if not self.dry_run:
            for base in ("INPUT", "OUTPUT"):
                for _ in range(8):
                    found = self.run(["iptables", "-w", "2", "-C", base, "-j", self.chain],
                                     capture_output=True, timeout=4)
                    if found.returncode:
                        break
                    self.run(["iptables", "-w", "2", "-D", base, "-j", self.chain],
                             capture_output=True, check=True, timeout=4)
        self._restore(f":{self.chain} - [0:0]\n-F {self.chain}\n-I INPUT 1 -j {self.chain}\n-I OUTPUT 1 -j {self.chain}\n")
        self._record({"event": "initialized", "wall_ns": self.wall(), "chain": self.chain, "dry_run": self.dry_run})

    def isolate(self, trial_id, lease_s=15):
        if not isinstance(trial_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", trial_id):
            raise ValueError("invalid trial_id")
        if isinstance(lease_s, bool) or not isinstance(lease_s, (int, float)) or not 0 < lease_s <= 15:
            raise ValueError("lease_s must be in (0, 15]")
        with self.lock:
            if self.active:
                if self.active["trial_id"] == trial_id:
                    return dict(self.active)
                raise ValueError("another trial is still isolated")
            rules = f"-F {self.chain}\n" + "".join(
                f"-A {self.chain} -s {p} -j DROP\n-A {self.chain} -d {p} -j DROP\n" for p in self.peers)
            wall_before, mono_before = self.wall(), self.mono()
            # Arm the lease BEFORE the syscall: a timeout/error may occur after
            # the kernel commits the rules, so failure is not proof of no fault.
            self.active = {"event": "applying", "trial_id": trial_id, "wall_before_ns": wall_before,
                           "mono_before_ns": mono_before,
                           "lease_deadline_mono_ns": mono_before + int(lease_s * 1e9), "dry_run": self.dry_run}
            try:
                self._restore(rules)
            except (subprocess.SubprocessError, OSError) as e:
                self.active["apply_error"] = str(e)
                self.last = dict(self.active)
                self._record(self.active)
                raise
            mono_after, wall_after = self.mono(), self.wall()
            self.active.update(event="isolated", wall_after_ns=wall_after, mono_after_ns=mono_after)
            self.last = dict(self.active)
            self._record(self.active)
            return dict(self.active)

    def heal(self, trial_id=None, reason="controller"):
        with self.lock:
            if trial_id is not None and self.active and self.active["trial_id"] != trial_id:
                raise ValueError("trial_id does not own the active fault")
            self._restore(f"-F {self.chain}\n")
            record = {"event": "healed", "trial_id": self.active["trial_id"] if self.active else trial_id,
                      "wall_ns": self.wall(), "mono_ns": self.mono(), "reason": reason, "dry_run": self.dry_run}
            self.active = None
            self.last = record
            self._record(record)
            return record

    def tick(self):
        with self.lock:
            if self.active and self.mono() >= self.active["lease_deadline_mono_ns"]:
                self.heal(reason="lease_expired")

    def state(self):
        with self.lock:
            alive = None
            if self.process_pid is not None:
                try:
                    stat = Path(f"/proc/{self.process_pid}/stat").read_text()
                    fields = stat.rsplit(")", 1)[1].split()
                    start = int(fields[19])
                    alive = start == self.process_start_ticks and fields[0] not in ("Z", "X")
                except (OSError, ValueError, IndexError):
                    alive = False
            return {"active": self.active, "last": self.last, "dry_run": self.dry_run, "chain": self.chain,
                    "watchdog_error": self.watchdog_error, "watchdog_failures": self.watchdog_failures,
                    "process_alive": alive, "trace_directory_exists": self.log_file.parent.is_dir()}

    def close(self):
        self.heal(reason="agent_shutdown")
        if not self.dry_run:
            for base in ("INPUT", "OUTPUT"):
                self.run(["iptables", "-w", "2", "-D", base, "-j", self.chain], capture_output=True, timeout=4)
            self.run(["iptables", "-w", "2", "-X", self.chain], capture_output=True, timeout=4)


def chrony_error(text):
    """Conservative tracking bound: |system offset| + root delay/2 + root dispersion."""
    values = {}
    for key in ("System time", "Root delay", "Root dispersion"):
        m = re.search(rf"^{key}\s*:\s*([-+0-9.eE]+) seconds", text, re.MULTILINE)
        if not m:
            return None
        values[key] = float(m.group(1))
    leap = re.search(r"^Leap status\s*:\s*(.*)$", text, re.MULTILINE)
    if not leap or leap.group(1).strip() != "Normal":
        return None
    return abs(values["System time"]) + abs(values["Root delay"]) / 2 + abs(values["Root dispersion"])


def clock_snapshot(run=subprocess.run):
    try:
        result = run(["chronyc", "-n", "tracking"], capture_output=True, text=True, timeout=3)
        tracking = result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        tracking = ""
    mono_before = time.monotonic_ns()
    wall = time.time_ns()
    mono_after = time.monotonic_ns()
    return {"wall_ns": wall, "mono_before_ns": mono_before, "mono_after_ns": mono_after,
            "chrony_error_s": chrony_error(tracking), "chrony_tracking": tracking}


def _read_log_chunk(log_file, query):
    """Read complete UTF-8 lines from the configured file using byte cursors."""
    q = parse_qs(query)
    size = log_file.stat().st_size if log_file.exists() else 0
    offset = size if q.get("offset") == ["end"] else int(q.get("offset", ["0"])[0])
    if not 0 <= offset <= size:
        raise ValueError("invalid log offset or log rotated")
    limit = min(262144, max(1, int(q.get("limit", ["262144"])[0])))
    data = b""
    if log_file.exists():
        with log_file.open("rb") as f:
            f.seek(offset)
            data = f.read(limit)
    # Never split a log line or UTF-8 sequence between requests. Keep the size
    # sampled before reading: an append may legitimately make next_offset larger.
    cut = data.rfind(b"\n") + 1
    data = data[:cut]
    return {"offset": offset, "next_offset": offset + len(data), "size": size,
            "text": data.decode("utf-8", errors="strict")}


def make_handler(controller, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, doc):
            data = json.dumps(doc, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            if not hmac.compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode()):
                self.reply(403, {"error": "forbidden"})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            parsed = urlparse(self.path)
            if parsed.path == "/clock":
                return self.reply(200, clock_snapshot())
            if parsed.path in ("/health", "/state"):
                state = controller.state()
                failed = (state["watchdog_failures"] or state["process_alive"] is False
                          or not state["trace_directory_exists"])
                return self.reply(503 if parsed.path == "/health" and failed else 200, state)
            if parsed.path == "/snapshot":
                stage = "health"
                try:
                    health = controller.state()
                    # state() owns/releases its lock. Neither chronyc nor the
                    # log read may block the fault watchdog from healing.
                    stage = "clock"
                    clock = clock_snapshot()
                    stage = "capture"
                    capture = _read_log_chunk(controller.log_file, parsed.query)
                except Exception as e:
                    code = 409 if stage == "capture" and isinstance(e, (ValueError, OSError)) else 500
                    # Do not expose exception text: it can contain query values,
                    # paths, or credentials, and need not have bounded length.
                    return self.reply(code, {"error": "snapshot fetch failed", "stage": stage})
                # Success means fetched, not healthy; clients validate health.
                return self.reply(200, {"health": health, "clock": clock, "capture": capture})
            if parsed.path == "/log":
                try:
                    return self.reply(200, _read_log_chunk(controller.log_file, parsed.query))
                except (ValueError, OSError) as e:
                    return self.reply(409, {"error": str(e)})
            return self.reply(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if not self.authorized():
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError("invalid body length")
                doc = json.loads(self.rfile.read(length))
                if self.path == "/isolate":
                    result = controller.isolate(doc.get("trial_id"), doc.get("lease_s", 15))
                elif self.path == "/heal":
                    result = controller.heal(doc.get("trial_id"))
                else:
                    return self.reply(404, {"error": "unknown endpoint"})
                return self.reply(200, result)
            except (ValueError, KeyError) as e:
                return self.reply(409, {"error": str(e)})
            except (subprocess.SubprocessError, OSError) as e:
                return self.reply(500, {"error": str(e)})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    token = config["token"]
    if not isinstance(token, str) or len(token) < 32:
        raise ValueError("an unpredictable bearer token of at least 32 characters is required")
    control = FaultController(config)
    control.initialize()
    server = ThreadingHTTPServer((config.get("listen", "0.0.0.0"), int(config.get("port", 8766))),
                                 make_handler(control, token))
    server.daemon_threads = True
    stopped = threading.Event()

    def watchdog():
        while not stopped.wait(0.1):
            try:
                control.tick()
            except (subprocess.SubprocessError, OSError) as e:
                # Keep retrying rather than silently losing the safety thread.
                with control.lock:
                    control.watchdog_error = str(e)
                    control.watchdog_failures += 1

    threading.Thread(target=watchdog, daemon=True).start()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        stopped.set()
        try:
            control.close()
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
