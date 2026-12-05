#!/usr/bin/env python3
"""How surprising is each exec #9 run's log-derived availability if the deployment-matched MC is right?

    python3 scripts/exec09_mc_surprise.py outputs/tidb/GoldenFalcon outputs/tidb/QuietOtter --runs 500000

Re-runs the joint estimator of scripts/exec09_mc_match.py (same model, seeds 1009 + i) with per-run output, i.e. the
model's distribution of one 12 h run's mean partition unavailability, and places each observed value in it
(``P(X >= observed)``, quantile). Also tests the election law against the run's own crash elections. Writes
``outputs/exec09-mc-match/surprise.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from powder.faults import FaultLibrary  # noqa: E402
from powder.faults.convert import scenario_network_config  # noqa: E402
from powder.faults.election_profiles import timeout_scaled_raft_protocol  # noqa: E402
from powder.faults.joint_mc import deployment_job, run_deployment_job  # noqa: E402
from powder.deploy.spec import load_catalogue, parse_spec  # noqa: E402
from powder.simulation import NodeReplacementStrategy  # noqa: E402
from scripts.exec09_mc_match import FAILURE_TIMEOUT_S, machine_configs  # noqa: E402


def per_run(placements, by_id, protocol, strategy, horizon, network, runs, seed, threads, chunk=2_000):
    spans = [(lo, min(runs, lo + chunk)) for lo in range(0, runs, chunk)]

    def one(span):
        job = deployment_job(placements, [], by_id, protocol, strategy, horizon, network, runs=span[1] - span[0],
                             seed=seed + span[0])
        job["record_runs"] = True
        return run_deployment_job(job)["user_unavailability_runs"]
    with ThreadPoolExecutor(threads) as tp:
        return np.concatenate([np.asarray(x) for x in tp.map(one, spans)])


def live_elections(exp: Path) -> list[float]:
    s = json.loads((exp / "summary.json").read_text())["log_availability"]
    return [b - a for r in s["rsms"].values() if r["class"] == "user"
            for a, b, c in r["intervals"] if c == "no_leader" and b - a >= 2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--runs", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=1009)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    lib = FaultLibrary.load()
    protocol = timeout_scaled_raft_protocol(10.0)
    strategy = NodeReplacementStrategy(failure_timeout=FAILURE_TIMEOUT_S)
    out, elections = {}, []
    for rd in a.run_dirs:
        match = json.loads((ROOT / "outputs" / "exec09-mc-match" / f"{rd.name}.json").read_text())
        exp = rd / "experiments" / match["experiment"]
        spec = parse_spec(rd / "spec.yaml")
        cat = load_catalogue(spec.catalogue)[0]
        placements, horizon = match["placements"], match["horizon_s"]
        by_id = machine_configs(spec, cat, lib, horizon, {m for p in placements for m in p})
        network = scenario_network_config(lib, spec.scenario).as_network_config(engine=True)
        x = per_run(placements, by_id, protocol, strategy, horizon, network, a.runs, a.seed, a.threads)
        obs = match["log_mean_unavailability"]
        q = np.percentile(x, [5, 25, 50, 75, 95, 99])
        out[rd.name] = {"runs": len(x), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                        "p_zero": float(np.mean(x == 0)), "quantiles_5_25_50_75_95_99": q.tolist(),
                        "observed_log": obs, "p_at_least_observed": float(np.mean(x >= obs)),
                        "observed_quantile": float(np.mean(x < obs)),
                        "observed_client": match["client_unavailability"],
                        "p_at_least_client": float(np.mean(x >= match["client_unavailability"]))}
        elections += live_elections(exp)
        r = out[rd.name]
        print(f"{rd.name}: model mean {r['mean']:.3e} sd {r['sd']:.3e} median {q[2]:.3e} 95% {q[4]:.3e} | "
              f"observed {obs:.3e} = quantile {r['observed_quantile']:.3f}, P(X>=obs) {r['p_at_least_observed']:.3f}")
    # the election law vs the runs' own crash elections (all RF5)
    law = protocol.election_time_dist._by_size[5]
    v = np.array([c.value for c in law.components])
    w = np.array(law.weights, float)
    w /= w.sum()
    mu, sd = float(v @ w), float(math.sqrt(((v - v @ w) ** 2) @ w))
    e = np.array(elections)
    z = (e.mean() - mu) / (sd / math.sqrt(len(e)))
    out["elections"] = {"live_n": len(e), "live_mean": float(e.mean()), "live_sd": float(e.std(ddof=1)),
                        "law_mean": mu, "law_sd": sd, "z_mean": float(z),
                        "law_p_at_least_live_mean": float(0.5 * math.erfc(z / math.sqrt(2)))}
    print(f"elections: live n={len(e)} mean {e.mean():.2f} sd {e.std(ddof=1):.2f} | law mean {mu:.2f} sd {sd:.2f} | z {z:.2f}")
    (ROOT / "outputs" / "exec09-mc-match" / "surprise.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
