"""Export the election-timeout what-if as gnuplot data for paper/figs/election-timeout/ (LazyLog style).

    python scripts/figs/export_election_timeout_gnuplot.py [outputs/figs/whatif/election_timeout-1x-noprevote-joint-v6.json]

Writes ``paper/figs/election-timeout/data/``:
- ``availability.dat``: timeout (s), nines, 95% CI low, high (headline scenario: loaded hosts + 1.5 s interruption)
- ``elections.dat``: timeout (s), leader elections per RSM per day (headline scenario)
- ``params.gp``: gnuplot variables taken from the results and the ping-pair runs -- gap_s (longest heartbeat gap in
  the loaded run: the shaded region), stall_s (longest heartbeat gap in any run), required (elections per RSM-day
  after real leader failures), best_t / best_nines (the highest point), x range.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "outputs/figs/whatif/election_timeout-1x-noprevote-joint-v6.json"
OUT = ROOT / "paper/figs/election-timeout/data"
HEADLINE = "loaded+interruption"
IDLE_RUN = "pingpair-va-oh-20261201-013343"


def longest_gap_s(run: str) -> float:
    summary = json.loads((ROOT / "outputs/pingpair" / run / "analysis/summary.json").read_text())
    return max(h["streams"]["tcp_in_gap"]["max_ms"] for h in summary["hosts"].values()) / 1e3


def main(argv: list[str]) -> int:
    path = Path(argv[0]) if argv else DEFAULT
    d = json.loads(path.read_text())
    if not d.get("no_pre_vote_model"):
        raise SystemExit(f"{path} is not a no-pre-vote (v6) result")
    rs = d["deployments"]["1x"]["results"]
    head = [r["network"][HEADLINE] for r in rs]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r, h in zip(rs, head):
        lo, hi = h["nines_ci95"]
        rows.append(f"{r['timeout_s']:.6g} {h['nines']:.4f} {lo:.4f} {hi if hi is not None else h['nines']:.4f}")
    (OUT / "availability.dat").write_text("# timeout_s nines ci95_low ci95_high\n" + "\n".join(rows) + "\n")
    (OUT / "elections.dat").write_text("# timeout_s leader_elections_per_rsm_day\n" + "\n".join(
        f"{r['timeout_s']:.6g} {h['total_elections_per_rsm_day']:.6g}" for r, h in zip(rs, head)) + "\n")
    best = max(range(len(rs)), key=lambda i: head[i]["nines"])
    required = sum(r["failure_elections_per_rsm_day"] for r in rs) / len(rs)
    T = [r["timeout_s"] for r in rs]
    params = {
        "gap_s": longest_gap_s(d["measured_gaps_model"]["source_run"]),
        "stall_s": longest_gap_s(IDLE_RUN),
        "required": required,
        "best_t": T[best], "best_nines": head[best]["nines"],
        "xmin": T[0] / 1.25, "xmax": T[-1] * 1.25,
    }
    (OUT / "params.gp").write_text(
        f"# written by scripts/figs/export_election_timeout_gnuplot.py from {path.relative_to(ROOT)}\n"
        + "".join(f"{k} = {v:.6g}\n" for k, v in params.items()))
    print(f"{len(rs)} timeouts -> {OUT}; " + ", ".join(f"{k}={v:.4g}" for k, v in params.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
