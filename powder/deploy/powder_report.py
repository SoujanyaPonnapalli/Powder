"""Evidence for a Powder-mode run (docs/plans/tidb-pd-gradient-live.md §7).

Joins the patched PD's choice log lines (``powder placement``, ``powder placement fallback``, ``powder balance``) with
PD's operator lifecycles (``pdlog.parse``): scored vs fallback choices by reason, repair/balance operators that went to
the chosen store, per-store picks, balance/hot-region peer moves, plus the updater's lag and the executor's outcomes
when given. Ranking regret needs exact solves and is computed by the caller with :func:`ranking_regret`.

    python -m powder.deploy.powder_report --pd-log pd.log [--json out.json]
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from . import pdlog
from .pdlog import _FIELD, _HEADER, _unquote, parse_header_ts

MESSAGES = {"powder placement": "placement", "powder placement fallback": "fallback", "powder balance": "balance"}
JOIN_WINDOW_S = 2.0
HOT_PEER_OPS = ("move-hot-write-peer", "move-hot-read-peer")


@dataclass
class Choice:
    ts: float
    kind: str                       # placement | fallback | balance
    region_id: int
    event: str = ""
    old_store: int | None = None
    candidates: list[int] = field(default_factory=list)
    chosen: int | None = None
    score: float | None = None
    tie: bool = False
    capped: bool = False
    reason: str = ""
    model_id: str = ""
    operator: str = ""              # the joined PD operator's name, if any
    followed: bool | None = None    # did that operator go to the chosen store?


def _ints(v: str) -> list[int]:
    v = v.strip("[]")
    return [int(x) for x in v.replace(" ", "").split(",") if x]


def parse_choices(lines: Iterable[str]) -> list[Choice]:
    out = []
    for line in lines:
        m = _HEADER.match(line)
        if not m or _unquote('"' + m.group(5) + '"') not in MESSAGES:
            continue
        kind = MESSAGES[_unquote('"' + m.group(5) + '"')]
        f = {k: _unquote(v) for k, v in _FIELD.findall(line[m.end():])}
        c = Choice(ts=parse_header_ts(m.group(1), m.group(2)), kind=kind, region_id=int(f.get("region-id", 0)),
                   event=f.get("event", ""), reason=f.get("reason", ""), model_id=f.get("model-id", ""))
        if "old-store" in f:
            c.old_store = int(f["old-store"]) or None
        if "source" in f:
            c.old_store = int(f["source"])
        for key in ("candidates", "acceptable"):
            if key in f:
                c.candidates = _ints(f[key])
        if "chosen" in f:
            c.chosen = int(f["chosen"])
        if "score" in f:
            c.score = float(f["score"])
        c.tie, c.capped = f.get("tie") == "true", f.get("capped") == "true"
        out.append(c)
    return out


REPAIR_OPS = ("replace-rule-down-peer", "replace-rule-offline-peer", "add-rule-peer")
BALANCE_OPS = ("balance-region",)


def join(choices: list[Choice], operators: list) -> None:
    """Attach each Powder-relevant operator to the latest choice on its Region of the matching kind made at most
    JOIN_WINDOW_S before it (a choice is logged just before PD creates its operator). Working from the operator
    avoids two artefacts seen live: an operator created just *before* a choice being credited to it, and a choice
    whose operator PD's controller refused (e.g. one already running) being credited with the next choice's."""
    by_region: dict[tuple[int, str], list[Choice]] = {}
    for c in choices:
        if c.kind != "fallback" and c.chosen is not None:
            by_region.setdefault((c.region_id, c.kind), []).append(c)
    for lst in by_region.values():
        lst.sort(key=lambda c: c.ts)
    for op in sorted(operators, key=lambda o: o.t_create):
        name = op.name or op.kind or ""
        kind = "placement" if name.startswith(REPAIR_OPS) else "balance" if name.startswith(BALANCE_OPS) else None
        if kind is None or op.region_id is None or op.to_store is None:
            continue
        prior = [c for c in by_region.get((op.region_id, kind), [])
                 if c.ts - 0.01 <= op.t_create <= c.ts + JOIN_WINDOW_S and not c.operator]
        if prior:
            c = prior[-1]
            c.operator, c.followed = name, op.to_store == c.chosen


@dataclass
class Report:
    choices: dict[str, int]
    fallback_reasons: dict[str, int]
    followed: int
    not_followed: int
    unjoined: int
    picks_per_store: dict[int, int]
    ties: int
    capped: int
    balance_moves: int
    hot_peer_moves: int
    models: list[str]
    updater: dict | None = None
    executor: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_report(pd_log_lines: list[str], *, updater_stats=None, executor_results=None) -> Report:
    choices = parse_choices(pd_log_lines)
    ops = pdlog.parse(pd_log_lines).operators
    join(choices, ops)
    scored = [c for c in choices if c.kind != "fallback"]
    return Report(
        choices=dict(Counter(c.kind for c in choices)),
        fallback_reasons=dict(Counter(c.reason for c in choices if c.kind == "fallback")),
        followed=sum(c.followed is True for c in scored), not_followed=sum(c.followed is False for c in scored),
        unjoined=sum(c.followed is None for c in scored),
        picks_per_store=dict(Counter(c.chosen for c in scored if c.chosen is not None)),
        ties=sum(c.tie for c in scored), capped=sum(c.capped for c in scored),
        balance_moves=sum(1 for o in ops if (o.name or "").startswith("balance-region")),
        hot_peer_moves=sum(1 for o in ops if (o.name or "").startswith(HOT_PEER_OPS)),
        models=sorted({c.model_id for c in choices if c.model_id}),
        updater=asdict(updater_stats) if updater_stats is not None else None,
        executor=[asdict(r) for r in executor_results] if executor_results else None)


def ranking_regret(choices: list[Choice], exact: Callable[[Choice, int], float]) -> list[float]:
    """Per scored choice: exact(chosen) / min over candidates of exact(candidate) - 1. ``exact(choice, store)`` solves
    the post-move placement exactly (e.g. the Markov chain at the table's level)."""
    out = []
    for c in choices:
        if c.kind == "fallback" or c.chosen is None or not c.candidates:
            continue
        values = {s: exact(c, s) for s in c.candidates}
        out.append(values[c.chosen] / min(values.values()) - 1.0)
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pd-log", type=Path, required=True)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    report = build_report(a.pd_log.read_text(errors="replace").splitlines())
    text = json.dumps(report.to_dict(), indent=1, default=str)
    if a.json:
        a.json.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
