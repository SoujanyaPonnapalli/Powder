#!/usr/bin/env bash
# Fig 11 rerun driver (docs/plans/figs-06-sensitivity-ondemand-joint.md), run on the CPU VM from the repo root:
#   1. fleet ILP (product availability) for every assumed multiplier m on the on-demand catalogue, absolute budgets;
#   2. as soon as the 4x row exists: joint MC (1M runs, no gates) of every 4x deployment -> the SLA target
#      = best joint nines at 4x, rounded down to 0.05 (target.json);
#   3. after all rows: joint-checked selection + 1x truths (sensitivity_joint.py) at that target.
set -euo pipefail
OUT=outputs/figs/sensitivity-ondemand
THREADS=${THREADS:-$(nproc)}
mkdir -p "$OUT/logs"
git_rev=${GIT_REV:-unknown}; echo "$git_rev" > "$OUT/logs/commit.txt"
date +%s > "$OUT/logs/t0"

python scripts/pilot_fleet_frontier.py --tier ondemand --scales 0.25 0.35 0.5 0.7 1 1.4 2 2.8 4 --prices rho1 \
  --budgets-usd 10.1 10.4 10.8 11.3 12.25 13.5 16 20 31 --cheapest-budgets --validate-runs 1000000 \
  --workers 9 --mc-threads 8 --gurobi-threads 4 --resume \
  --output "$OUT" --cache-dir "$OUT/cache" > "$OUT/logs/sweep.log" 2>&1 &
SWEEP=$!

until [[ -f $OUT/rows/x4-rho1.json ]] || ! kill -0 $SWEEP 2>/dev/null; do sleep 30; done
[[ -f $OUT/rows/x4-rho1.json ]] || { echo "sweep exited before the 4x row" > "$OUT/logs/FAILED"; exit 1; }
python scripts/joint_validate.py "$OUT/rows/x4-rho1.json" --no-gates --runs 1000000 --threads "$THREADS" \
  > "$OUT/logs/joint-x4.log" 2>&1
python - "$OUT" <<'EOF'
import json, math, sys
out = sys.argv[1]
j = json.load(open(f"{out}/joint/x4-rho1.json"))
best = max(j.items(), key=lambda kv: kv[1]["joint"]["nines"])
target = math.floor(best[1]["joint"]["nines"] / 0.05) * 0.05
rec = {"rule": "best joint nines among the 4x deployments (1M runs, no gates), rounded down to 0.05",
       "target_nines": round(target, 2), "from_budget": best[0], "best_joint": best[1]["joint"]["nines"],
       "per_budget": {k: {"cost_per_hour": v["cost_per_hour"], "validated_nines": v["validated_nines"],
                          "joint_nines": v["joint"]["nines"], "all_users_up": v["joint"]["all_users_up"]}
                      for k, v in j.items()}}
json.dump(rec, open(f"{out}/target.json", "w"), indent=1)
print(json.dumps(rec, indent=1))
EOF

wait $SWEEP || { echo "sweep failed" > "$OUT/logs/FAILED"; exit 1; }
TARGET=$(python -c "import json; print(json.load(open('$OUT/target.json'))['target_nines'])")
python scripts/figs/sensitivity_joint.py --rows "$OUT/rows" --sla-nines "$TARGET" --joint-runs 1000000 \
  --threads "$THREADS" > "$OUT/logs/select.log" 2>&1
echo $(( $(date +%s) - $(cat "$OUT/logs/t0") )) > "$OUT/logs/wall_s"
echo done > "$OUT/logs/DONE"
