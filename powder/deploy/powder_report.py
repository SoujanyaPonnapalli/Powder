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
JOIN_WINDOW_S = 60.0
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


def join(choices: list[Choice], operators: list) -> None:
    """Attach the first operator on the same Region created within JOIN_WINDOW_S after each scored choice."""
    by_region: dict[int, list] = {}
    for op in operators:
        if op.region_id is not None:
            by_region.setdefault(op.region_id, []).append(op)
    for c in choices:
        if c.kind == "fallback" or c.chosen is None:
            continue
        for op in by_region.get(c.region_id, []):
            if c.ts - 1.0 <= op.t_create <= c.ts + JOIN_WINDOW_S and op.to_store is not None:
                c.operator, c.followed = op.name or op.kind, op.to_store == c.chosen
                break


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
