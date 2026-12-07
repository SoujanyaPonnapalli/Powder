#!/usr/bin/env bash
# Fig 11, 5.5-nine target, Markov-screened arm (docs/plans/figs-06-sensitivity-ondemand-joint.md): RF3/RF5 candidates
# scored by the NO_ORPHANS Raft CTMC (steady state, machine faults only), RF7 and baselines by 30-day exact MC; every
# ILP pick re-scored by 30-day exact MC. Fresh caches (no MC scores reused). Then the joint-checked selection.
# Gurobi workers: WORKERS (default 2); the WLS licence counts every session, including other VMs on it.
set -euo pipefail
OUT=outputs/figs/sensitivity-ondemand-markov
SLA=${SLA:-5.5}
THREADS=${THREADS:-$(nproc)}
mkdir -p "$OUT/logs"
echo "${GIT_REV:-unknown}" > "$OUT/logs/commit.txt"
date +%s > "$OUT/logs/t0"
python scripts/pilot_fleet_frontier.py --tier ondemand --scales 2 2.8 4 --prices rho1 \
  --budgets-usd 10.1 10.4 10.8 11.3 12.25 13.5 16 20 31 36 42 50 60 --cheapest-budgets --validate-runs 1000000 \
  --screen markov --markov-rfs 3 5 --markov-quality NO_ORPHANS --rounds 50 \
  --workers ${WORKERS:-2} --mc-threads $((THREADS / ${WORKERS:-2})) --resume --gurobi-threads 8 \
  --output "$OUT" --cache-dir "$OUT/cache" > "$OUT/logs/sweep.log" 2>&1 \
  || { echo "sweep failed" > "$OUT/logs/FAILED"; exit 1; }
python scripts/figs/sensitivity_joint.py --rows "$OUT/rows" --sla-nines "$SLA" --joint-runs 1000000 \
  --threads "$THREADS" --output "$OUT/sensitivity-joint-sla$SLA.json" > "$OUT/logs/select.log" 2>&1 \
  || { echo "selection failed" > "$OUT/logs/FAILED"; exit 1; }
echo $(( $(date +%s) - $(cat "$OUT/logs/t0") )) > "$OUT/logs/wall_s"
echo done > "$OUT/logs/DONE"
