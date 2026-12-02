"""Keep every PD machine's gradient table complete (docs/plans/tidb-pd-gradient-live.md §4).

The patched PD lists the placements its table does not cover yet at ``GET /pd/api/v1/powder/pending-placements``:
placements a placement choice looked up without an entry, and placements a Powder choice produced. The updater
computes entries only for those and copies the updated file to every PD machine. When nothing is pending it computes
nothing. PD falls back to its native choice for a placement until its entry arrives.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .live_table import LiveTableError, cluster_inputs
from .pd_gradients import GradientTable, update_gradient_table, write_table
from .spec import ClusterSpec

PENDING_PATH = "/pd/api/v1/powder/pending-placements"
STORES_PATH = "/pd/api/v1/stores"


@dataclass
class UpdaterStats:
    polls: int = 0
    computed: int = 0                     # placements computed
    pushes: int = 0
    errors: list[str] = field(default_factory=list)
    lag_s: list[float] = field(default_factory=list)  # first seen pending -> pushed


class TableUpdater:
    def __init__(self, spec: ClusterSpec, table: GradientTable, local_path: Path,
                 fetch: Callable[[str], dict], push: Callable[[Path], None], *, protocol=None, workers: int = 1,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.spec, self.table, self.local_path = spec, table, Path(local_path)
        self.fetch, self.push, self.protocol, self.workers = fetch, push, protocol, workers
        self.clock, self.log = clock, log
        self.stats = UpdaterStats()
        self._first_seen: dict[tuple[int, ...], float] = {}

    def poll_once(self) -> int:
        """One round: returns the number of placements computed and pushed (0 when nothing is pending)."""
        self.stats.polls += 1
        doc = self.fetch(PENDING_PATH)
        model = doc.get("model_id") or ""
        if model and model != self.table.model_id:
            msg = f"PD serves model {model}, updater has {self.table.model_id}: not updating"
            self.stats.errors.append(msg)
            self.log(msg)
            return 0
        pending = sorted({tuple(sorted(int(s) for s in p)) for p in doc.get("pending") or []})
        now = self.clock()
        for p in pending:
            self._first_seen.setdefault(p, now)
        if not pending:
            return 0
        try:
            inputs = cluster_inputs(self.spec, self.fetch(STORES_PATH))
        except LiveTableError as e:  # a store changed: needs a full rebuild with a new model ID
            self.stats.errors.append(str(e))
            self.log(f"table updater: {e}")
            return 0
        unknown = sorted({s for p in pending for s in p} - set(inputs.machines))
        computable = [p for p in pending if not set(p) & set(unknown)]
        if unknown:
            self.log(f"table updater: placements use stores without a machine: {unknown}")
        if not computable:
            return 0
        protocol = self.protocol
        if protocol is None:
            from powder.faults.election_profiles import measured_raft_protocol
            protocol = self.protocol = measured_raft_protocol()
        covered = {e.placement for e in self.table.slots}
        new = [p for p in computable if p not in covered]
        for p in computable:
            if p in covered:
                self._first_seen.pop(p, None)  # PD reported it before it saw the last push
        self.table, added = update_gradient_table(self.table, new, inputs.rates, inputs.signatures, inputs.cost,
                                                  protocol=protocol, workers=self.workers, store_group=inputs.groups)
        if added:
            write_table(self.table, self.local_path)
            self.push(self.local_path)
            done = self.clock()
            for p in new:
                if p in self._first_seen:
                    self.stats.lag_s.append(done - self._first_seen.pop(p))
            self.stats.computed += added
            self.stats.pushes += 1
            self.log(f"table updater: +{added} placements pushed ({len({e.placement for e in self.table.slots})} total)")
        return added

    def run(self, *, interval_s: float = 2.0, stop: Callable[[], bool] = lambda: False,
            sleep: Callable[[float], None] = time.sleep) -> None:
        while not stop():
            try:
                self.poll_once()
            except Exception as e:  # keep serving; PD falls back to native choices meanwhile
                self.stats.errors.append(repr(e))
                self.log(f"table updater error: {e!r}")
            sleep(interval_s)


def runner_fetch(runner, node: str, pd_url: str) -> Callable[[str], dict]:
    """GET a PD API path through ``runner`` on ``node`` (e.g. the controller)."""
    def fetch(path: str) -> dict:
        out = runner.run(node, f"curl -fsS --max-time 10 {pd_url}{path}", timeout=30).stdout
        return json.loads(out)
    return fetch


def runner_push(runner, pd_nodes: list[str], remote_path: str) -> Callable[[Path], None]:
    """Copy the table to every PD node and rename it into place (PD never reads a partial file)."""
    def push(local: Path) -> None:
        tmp = f"{remote_path}.tmp"
        for node in pd_nodes:
            runner.put(node, local, tmp)
            runner.run(node, f"mv -f {tmp} {remote_path}", timeout=30)
    return push
