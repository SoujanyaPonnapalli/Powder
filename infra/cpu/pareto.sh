#!/usr/bin/env bash
# Baseline-anchored Pareto frontiers (docs/plans/figs-05-pareto-frontiers.md). Run ON the 32-vCPU VM from the repo
# root (cpu_vm.sh copies it there): 1x/30x x rho0/rho1, machines-only and machines + 1 Mibit/s replication, as two
# concurrent invocations of 4 configurations each, sharing one MC cache (merged on save). Sampling as in the
# 2026-11-17 sensitivity run (--min-batches 3, --rounds 15, plain MC); validation 1M runs/placement at 1x (scaled).
set -euo pipefail
cd "$(dirname "$0")"
[[ -d powder ]] || cd ../..
. .venv/bin/activate
OUT=outputs/figs/pareto
mkdir -p $OUT/logs
cat COMMIT > $OUT/logs/commit.txt 2>/dev/null || git log -1 --format=%h > $OUT/logs/commit.txt
nproc > $OUT/logs/nproc.txt
COMMON=(--scales 1 30 --prices rho0 rho1
        --budget-fractions 0.1 0.15 0.2 0.3 0.5 --baseline-budgets --skip-near 0.1 --min-cost-anchors
        --min-batches 3 --rounds 15 --validate-runs 1000000 --validate-runs-scaled --validate-baselines
        --workers 4 --mc-threads 8 --gurobi-threads 8 --cache-dir $OUT/cache)
t0=$(date +%s)
PYTHONUNBUFFERED=1 python scripts/pilot_fleet_frontier.py "${COMMON[@]}" --output $OUT/machines \
  > $OUT/logs/machines.log 2>&1 &
p1=$!
PYTHONUNBUFFERED=1 python scripts/pilot_fleet_frontier.py "${COMMON[@]}" --write-gb-per-s 1.31072e-4 \
  --output $OUT/network > $OUT/logs/network.log 2>&1 &
p2=$!
rc=0
wait $p1 || rc=1
echo "machines $(( $(date +%s) - t0 )) rc=$rc" >> $OUT/logs/wall.txt
wait $p2 || rc=$((rc + 2))
echo "network $(( $(date +%s) - t0 )) rc=$rc" >> $OUT/logs/wall.txt
echo "rc=$rc" > $OUT/logs/DONE
