#!/usr/bin/env bash
# Pareto frontiers with TiDB gate RSMs (docs/plans/figs-05-pareto-frontiers.md, Follow-up C). Run ON a 32-vCPU VM
# from the repo root, with the role of that VM:
#
#   bash infra/cpu/pareto_gates.sh A   # machines-only 1x+30x (rho0, rho1) + network 30x rho0
#   bash infra/cpu/pareto_gates.sh B   # network 1x (rho0, rho1) + network 30x rho1 + on-demand 1x+30x (rho0, rho1)
#   bash infra/cpu/pareto_gates.sh X1  # 1x only, no network pricing: all machines (with spot) + on-demand only
#
# 12 configurations over two VMs, three 30x configurations each. Every point's availability = mean user-RSM
# availability x schema metadata x system tables (both gates: outages counted beyond the 45 s schema lease, RF
# chosen by the ILP). Sampling as in the 2026-11-17 sensitivity run; validation 1M runs/placement at 1x (scaled).
# Seed outputs/figs/pareto-gates/cache with outputs/figs/pareto/cache first (same engine and seeds).
set -euo pipefail
cd "$(dirname "$0")"
[[ -d powder ]] || cd ../..
. .venv/bin/activate
ROLE=${1:?usage: pareto_gates.sh A|B|X1}
OUT=outputs/figs/pareto-gates
mkdir -p $OUT/logs
cat COMMIT > $OUT/logs/commit-$ROLE.txt 2>/dev/null || git log -1 --format=%h > $OUT/logs/commit-$ROLE.txt
nproc > $OUT/logs/nproc-$ROLE.txt
COMMON=(--budget-fractions 0.1 0.15 0.2 0.3 0.5 --baseline-budgets --skip-near 0.1 --min-cost-anchors
        --min-batches 3 --rounds 15 --validate-runs 1000000 --validate-runs-scaled --validate-baselines
        --gate meta:45 --gate system:45 --mc-threads 8 --gurobi-threads 8 --cache-dir $OUT/cache)
NET=(--write-gb-per-s 1.31072e-4)

run() {  # name, then pilot args
  local name=$1; shift
  PYTHONUNBUFFERED=1 python scripts/pilot_fleet_frontier.py "${COMMON[@]}" "$@" > $OUT/logs/$name.log 2>&1 &
  echo "$name $!" >> $OUT/logs/pids-$ROLE.txt
}

t0=$(date +%s)
case $ROLE in
  A)
    run machines --scales 1 30 --prices rho0 rho1 --workers 4 --output $OUT/machines
    run network-x30-rho0 --scales 30 --prices rho0 --workers 1 "${NET[@]}" --output $OUT/network
    ;;
  B)
    run network-x1 --scales 1 --prices rho0 rho1 --workers 2 "${NET[@]}" --output $OUT/network
    run network-x30-rho1 --scales 30 --prices rho1 --workers 1 "${NET[@]}" --output $OUT/network
    run ondemand --scales 1 30 --prices rho0 rho1 --workers 4 --tier ondemand --output $OUT/ondemand
    ;;
  X1)
    run machines-x1 --scales 1 --prices rho0 rho1 --workers 2 --output $OUT/machines
    run ondemand-x1 --scales 1 --prices rho0 rho1 --workers 2 --tier ondemand --output $OUT/ondemand
    ;;
  *) echo "role must be A, B or X1" >&2; exit 2 ;;
esac
rc=0
while read -r name pid; do
  wait "$pid" || rc=1
  echo "$name $(( $(date +%s) - t0 )) s" >> $OUT/logs/wall-$ROLE.txt
done < $OUT/logs/pids-$ROLE.txt
echo "rc=$rc" > $OUT/logs/DONE-$ROLE
