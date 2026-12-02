#!/usr/bin/env python3
"""Loopback-only, read-only placement advice for a patched PD.

Run with a precomputed per-deployment table: a version-1 score table or a version-2
gradient table (docs/plans/tidb-pd-gradient-repair.md). Missing advice makes PD use
its native safe selection. This process never sends PD operators.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from powder.deploy.pd_gradients import ReloadingTable, load_table  # noqa: E402
from powder.deploy.pd_oracle import OracleError  # noqa: E402

MAX_REQUEST_BYTES = 64 * 1024


def handler_for(table, decision_log=None) -> type[BaseHTTPRequestHandler]:
    """``decision_log``: optional writable text file; one JSON line per answered request."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/v1/recommend":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if length < 0 or length > MAX_REQUEST_BYTES:
                    self.send_error(413)
                    return
                started = time.monotonic()
                request = json.loads(self.rfile.read(length))
                response = table.recommend(request)
            except (ValueError, OracleError) as exc:
                self.send_error(400, str(exc))
                return
            if decision_log is not None:
                decision_log.write(json.dumps({
                    "ts": time.time(), "latency_s": time.monotonic() - started,
                    "region_id": request.get("region_id"), "epoch": request.get("epoch"),
                    "event": request.get("event"), "old_store_id": request.get("old_store_id"),
                    "peers": [p.get("store_id") for p in request.get("peers", []) if isinstance(p, dict)],
                    "candidates": [c.get("store_id") for c in request.get("candidates", []) if isinstance(c, dict)],
                    "model_id": table.model_id, **{k: response.get(k) for k in ("store_id", "score", "tie", "reason")},
                }, allow_nan=False) + "\n")
                decision_log.flush()
            payload = json.dumps(response, allow_nan=False, separators=(",", ":")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, help="precomputed score or gradient table for this PD cluster")
    parser.add_argument("--port", type=int, default=8650)
    parser.add_argument("--decision-log", type=Path, help="append one JSON line per decision to this file")
    parser.add_argument("--reload", action="store_true",
                        help="reload the table when the file changes (write it with pd_gradients.write_table)")
    args = parser.parse_args()
    table = ReloadingTable(args.scores) if args.reload else load_table(args.scores)
    log = args.decision_log.open("a") if args.decision_log else None
    try:
        with HTTPServer(("127.0.0.1", args.port), handler_for(table, log)) as server:
            server.serve_forever()
    finally:
        if log is not None:
            log.close()


if __name__ == "__main__":
    main()
