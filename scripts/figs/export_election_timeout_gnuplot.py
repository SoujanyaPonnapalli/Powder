"""Export the election-timeout what-if as gnuplot data for paper/figs/election-timeout/ (LazyLog style).

    python scripts/figs/export_election_timeout_gnuplot.py [outputs/figs/whatif/election_timeout-1x-noprevote-joint-v6.json]

Writes ``paper/figs/election-timeout/data/``:
- ``availability.dat``: all 50 RSMs up at once (deployment availability), headline scenario (loaded hosts + 1.5 s
  interruption): timeout (s), then nines, 95% CI low, high twice -- the network events independent per RSM (lower
  bound), then shared by every RSM at once (upper bound). Failures come from the joint MC's measured all-up
  fraction A; the overlay is applied as A * F^N (independent) or A * F (shared), F = mean per-RSM overlay uptime
  factor, N = number of RSMs. Identical where the overlay is 1 (T >= the interruption).
- ``elections.dat``: timeout (s), leader elections per RSM per day (headline scenario)
- ``params.gp``: gnuplot variables taken from the results and the ping-pair runs -- gap_s (longest heartbeat gap in
  the loaded run: the shaded region), stall_s (longest heartbeat gap in any run), required (elections per RSM-day
  after real leader failures), best_t / best_nines (the highest point), x range.
"""

from __future__ import annotations

import json
import math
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
    joint = d.get("joint_model")
    if not joint:
        raise SystemExit(f"{path} has no joint-MC results (run election_timeout.py with --joint-runs)")
    n_rsm = d["deployments"]["1x"]["num_rsms"]

    def nines(u):
        return -math.log10(max(u, 1e-15))

    rows, up = [], {}
    for r, h in zip(rs, head):
        j = joint["per_timeout"][str(r["timeout_s"])]
        a, se, f = j["all_users_up"], j["all_users_up_se"], h["uptime_factor"]
        cols = [f"{r['timeout_s']:.6g}"]
        for k, factor in (("independent", f ** n_rsm), ("shared", f)):
            u, s_u = 1 - a * factor, se * factor
            cols += [f"{nines(u):.4f}", f"{nines(u + 1.96 * s_u):.4f}", f"{nines(max(u - 1.96 * s_u, 1e-15)):.4f}"]
            up.setdefault(k, []).append(nines(u))
        rows.append(" ".join(cols))
    (OUT / "availability.dat").write_text(
        "# timeout_s | all-up nines, ci95 low, high: independent per RSM | shared by all RSMs\n" + "\n".join(rows) + "\n")
    (OUT / "elections.dat").write_text("# timeout_s leader_elections_per_rsm_day\n" + "\n".join(
        f"{r['timeout_s']:.6g} {h['total_elections_per_rsm_day']:.6g}" for r, h in zip(rs, head)) + "\n")
    best = max(range(len(rs)), key=lambda i: up["independent"][i])
    required = sum(r["failure_elections_per_rsm_day"] for r in rs) / len(rs)
    T = [r["timeout_s"] for r in rs]
    params = {
        "gap_s": longest_gap_s(d["measured_gaps_model"]["source_run"]),
        "stall_s": longest_gap_s(IDLE_RUN),
        "required": required,
        "best_t": T[best], "best_nines": up["independent"][best], "n_rsm": n_rsm,
        "xmin": T[0] / 1.25, "xmax": T[-1] * 1.25,
    }
    (OUT / "params.gp").write_text(
        f"# written by scripts/figs/export_election_timeout_gnuplot.py from {path.relative_to(ROOT)}\n"
        + "".join(f"{k} = {v:.6g}\n" for k, v in params.items()))
    print(f"{len(rs)} timeouts -> {OUT}; " + ", ".join(f"{k}={v:.4g}" for k, v in params.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
