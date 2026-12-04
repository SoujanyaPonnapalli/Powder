"""Fleet-ILP ablation grid (docs/plans/ilp-ablation.md): arms x seeds x (scale, price) as subprocesses.

    python scripts/ablation_sweep.py --scales 1 --seeds 0 1 2 --parallel 4          # stage A
    python scripts/ablation_sweep.py --scales 30 --seeds 0 1 2 --parallel 4         # stage B
    python scripts/ablation_sweep.py --cold --arms FULL SIMPLE --seeds 0            # stage 4 (fresh caches)
    python scripts/ablation_sweep.py --smoke                                         # debug: 1x rho0, 2 budgets

Each job runs scripts/pilot_fleet_frontier.py for one (scale, price) and writes
``<out>/<arm>/s<seed>/rows/x<k>-<price>.json``; finished jobs are skipped. Warm runs share one MC cache
(``--private-exact``: cached values only save compute, they never count as scored for another arm). Per job
the child's own rusage (``os.wait4``) gives CPU seconds; it goes to ``<arm>/s<seed>/jobs/``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The ablation ran before the defaults changed (2026-12-04): pin its arms to the settings they used.
OLD_FULL = ["--full-pipeline", "--lp-solver", "highs"]
OLD_SIMPLE = ["--lp-solver", "highs", "--exact-runs", "100000"]

ARMS: dict[str, list[str]] = {
    "FULL": [*OLD_FULL, "--validate-variants", "--validate-baselines"],   # also yields NO-TB, NO-LAT-TB and OLD
    "NO-CONS": [*OLD_FULL, "--no-consolidate"],
    "NO-LOOP": [*OLD_FULL, "--rounds", "1"],
    "NO-IMPROVE": [*OLD_FULL, "--no-improve"],
    "NO-RAND": [*OLD_FULL, "--no-random-passes"],
    "ONE-FLEET": [*OLD_FULL, "--single-fleet"],
    "SIMPLE": [*OLD_SIMPLE, "--simple", "--u-score", "downtime", "--tiebreak-nines", "0"],
    "SIMPLE-TU": [*OLD_SIMPLE, "--simple", "--tiebreak-nines", "0"],      # SIMPLE with the centroid-table machine score
    "SIMPLE-TU-TB": [*OLD_SIMPLE, "--simple"],                            # the proposed pipeline: SIMPLE-TU + cost tie-break
    # The simplified pipeline, Gurobi everywhere, 500k exact runs per candidate (docs/plans/ilp-gap-ablation.md)
    "G500K": ["--simple", "--exact-runs", "500000", "--validate-variants"],
    "GAP": ["--simple", "--exact-runs", "500000", "--validate-variants"],       # with --mip-gaps
    "TB0.005": ["--simple", "--exact-runs", "500000", "--validate-variants", "--tiebreak-nines", "0.005"],
    "TB0.001": ["--simple", "--exact-runs", "500000", "--validate-variants", "--tiebreak-nines", "0.001"],
}


def arm_dir(arm: str, gap: float | None) -> str:
    return arm if gap is None else f"{arm}@gap{gap:g}"


def job_cmd(a, arm: str, seed: int, k: float, price: str, out: Path, cache: Path, threads: int,
            gap: float | None = None) -> list[str]:
    return [sys.executable, "scripts/pilot_fleet_frontier.py", "--scales", f"{k:g}", "--prices", price,
            "--seed", str(seed), "--output", str(out.relative_to(ROOT)), "--cache-dir", str(cache),
            "--workers", "1", "--gurobi-threads", str(threads), "--mc-threads", str(threads),
            "--private-exact", "--validate-runs", str(a.validate_runs), "--validate-runs-scaled",
            "--budget-fractions", *[f"{f:g}" for f in a.budget_fractions], *ARMS[arm],
            *(["--mip-gap", f"{gap:g}"] if gap is not None else [])]


def run_job(a, arm: str, seed: int, k: float, price: str, gap: float | None, lock: threading.Lock) -> dict | None:
    out = Path(a.output) / arm_dir(arm, gap) / f"s{seed}"
    row = out / "rows" / f"x{k:g}-{price}.json"
    if row.exists():
        return None
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="ablation-cache-")) if a.cold else None
    cache = tmp or Path(a.output) / "cache"
    cmd = job_cmd(a, arm, seed, k, price, out, cache, a.threads, gap)
    t = time.time()
    with open(out / "logs" / f"x{k:g}-{price}.log", "w") as logf:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    info = {"arm": arm, "mip_gap": gap, "seed": seed, "scale": k, "price": price, "cold": a.cold, "threads": a.threads,
            "returncode": proc.returncode, "wall_s": time.time() - t,
            "cpu_s": ru.ru_utime + ru.ru_stime, "maxrss_kb": ru.ru_maxrss, "cmd": cmd[1:]}
    (out / "jobs" / f"x{k:g}-{price}.json").write_text(json.dumps(info, indent=1) + "\n")
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    with lock:
        print(f"{time.strftime('%H:%M:%S')} {arm_dir(arm, gap):18s} s{seed} x{k:g} {price}: rc {proc.returncode}, "
              f"{info['wall_s']:.0f}s wall, {info['cpu_s']:.0f} CPU-s", flush=True)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scales", type=float, nargs="+", default=[1])
    ap.add_argument("--prices", nargs="+", default=["rho0", "rho1"])
    ap.add_argument("--budget-fractions", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0])
    ap.add_argument("--validate-runs", type=int, default=500_000, help="1x count; scaled like the exact batches")
    ap.add_argument("--mip-gaps", type=float, nargs="*", default=None,
                    help="Gurobi gap study: run every arm at each gap (output <arm>@gap<g>)")
    ap.add_argument("--parallel", type=int, default=4, help="jobs at once")
    ap.add_argument("--threads", type=int, default=None, help="Gurobi and MC threads per job (cores / parallel)")
    ap.add_argument("--cold", action="store_true", help="fresh cache per job (timing), output <output>-cold")
    ap.add_argument("--smoke", action="store_true", help="1x rho0 seed 0, budgets 0.2 1.0, 20k validation runs")
    ap.add_argument("--output", default=str(ROOT / "outputs/ilp-ablation"))
    a = ap.parse_args()
    if a.smoke:
        a.scales, a.prices, a.seeds, a.budget_fractions, a.validate_runs = [1], ["rho0"], [0], [0.2, 1.0], 20_000
        a.output += "-smoke"
    if a.cold:
        a.output += "-cold"
    a.output = str(Path(a.output).resolve())
    a.threads = a.threads or max(1, (os.cpu_count() or 1) // a.parallel)
    gaps = a.mip_gaps or [None]
    jobs = [(arm, s, k, p, g) for k in a.scales for s in a.seeds for g in gaps for arm in a.arms for p in a.prices]
    print(f"{len(jobs)} jobs, {a.parallel} at a time, {a.threads} threads each -> {a.output}", flush=True)
    lock = threading.Lock()
    with ThreadPoolExecutor(a.parallel) as pool:
        infos = list(pool.map(lambda j: run_job(a, *j, lock), jobs))
    failed = [i for i in infos if i and i["returncode"]]
    print(f"done: {sum(1 for i in infos if i)} run, {len(failed)} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
