#!/usr/bin/env bash
# Fig 11, 5.5-nine target: rerun the fleet ILP for the pessimistic multipliers with budgets extended past $31/h
# (docs/plans/figs-06-sensitivity-ondemand-joint.md, "5.5-nine target"), then the joint-checked selection.
# Run on the CPU VM from the repo root, with the exact-MC caches of the first run in $OUT/cache.
# Gurobi workers: WORKERS (default 2); the WLS licence counts every session, including other VMs on it.
set -euo pipefail
OUT=outputs/figs/sensitivity-ondemand-ext
SLA=${SLA:-5.5}
THREADS=${THREADS:-$(nproc)}
mkdir -p "$OUT/logs"
echo "${GIT_REV:-unknown}" > "$OUT/logs/commit.txt"
date +%s > "$OUT/logs/t0"
python scripts/pilot_fleet_frontier.py --tier ondemand --scales 2 2.8 4 --prices rho1 \
  --budgets-usd 10.1 10.4 10.8 11.3 12.25 13.5 16 20 31 36 42 50 60 --cheapest-budgets --validate-runs 1000000 \
  --workers ${WORKERS:-2} --mc-threads $((THREADS / ${WORKERS:-2})) --resume --gurobi-threads 8 \
  --output "$OUT" --cache-dir "$OUT/cache" > "$OUT/logs/sweep.log" 2>&1 \
  || { echo "sweep failed" > "$OUT/logs/FAILED"; exit 1; }
python scripts/figs/sensitivity_joint.py --rows "$OUT/rows" --sla-nines "$SLA" --joint-runs 1000000 \
  --threads "$THREADS" --output "$OUT/sensitivity-joint-sla$SLA.json" > "$OUT/logs/select.log" 2>&1 \
  || { echo "selection failed" > "$OUT/logs/FAILED"; exit 1; }
echo $(( $(date +%s) - $(cat "$OUT/logs/t0") )) > "$OUT/logs/wall_s"
echo done > "$OUT/logs/DONE"
