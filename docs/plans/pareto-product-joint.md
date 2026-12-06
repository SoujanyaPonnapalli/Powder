# Pareto figure on the simplified pipeline: product-availability ILP, joint-MC scoring

Status: PLANNED 2026-12-06, awaiting approval. Branch `pareto-g500k`.

## Request
Simplified fleet ILP (Gurobi, 500k exact runs per candidate). For every baseline (RF 3/5/7, random and min-cost
placement) two ILP points: (1) max availability at the baseline's cost, (2) min cost at the baseline's availability.
The ILP optimizes / constrains the **product** of RSM availabilities; every deployment (ILP and baseline) is then scored
with the joint Monte Carlo (docs/plans/joint-final-estimator.md). Figure in the Pareto style with the names
"Powder placement", "Random placement", "Min cost placement".

## Model
- Pipeline: the default simplified one (knapsack fleets, coverings + randomized passes, centroid-table machine score,
  exact MC 500k runs on every candidate, one Gurobi ILP, cost tie-break 0.01 nines), 50 RSMs, capacity 5, 720 h,
  scenario `canonical-central-az-aware@v3`, catalogue od1000-spot1000, no network cost, no gates.
- `--objective product` (new): the ILP minimizes sum_j -log(a_j) x_j (= maximizes prod a_j) instead of
  sum_j (1 - a_j) x_j. The min-cost anchor caps sum -log a at the baseline's own product (its placements' exact
  scores, the scorer the ILP uses). At these availabilities -log a = (1 - a) + O(u^2): the two objectives agree to
  ~1e-5 relative, so this is exact rather than a behavior change (tests/test_ilp_product_objective.py has a case at
  low availability where they differ).
- Points: `--baseline-budgets` (an ILP at each of the 6 baseline costs) + `--min-cost-anchors` (min cost subject to
  each baseline's product); fractions 0.1 0.15 0.2 0.3 0.5 (`--skip-near 0.1`) bracket the min-cost searches, as in
  the original figure. 1x faults, rho0 and rho1, seed 0.
- Scoring: `--joint-runs 1000000`: every ILP and baseline deployment, 1M joint runs (shared machine and region/AZ
  fault timelines). Plotted metric: fraction of time **all RSMs are up** (the quantity the product approximates);
  the mean-over-RSMs joint figure and the 1M-run per-placement validation are rendered too.

## Commands (c7i.8xlarge, one VM)
```
python scripts/pilot_fleet_frontier.py --scales 1 --prices rho0 rho1 --objective product \
  --budget-fractions 0.1 0.15 0.2 0.3 0.5 --baseline-budgets --skip-near 0.1 --min-cost-anchors \
  --validate-runs 1000000 --validate-baselines --joint-runs 1000000 \
  --workers 2 --mc-threads 15 --gurobi-threads 8 \
  --output outputs/figs/pareto-product/machines --cache-dir outputs/figs/pareto-product/cache
python scripts/figs/render.py pareto outputs/figs/pareto-product/machines all-up powder
python scripts/figs/render.py pareto outputs/figs/pareto-product/machines joint-mean powder
python scripts/figs/render.py pareto outputs/figs/pareto-product/machines validated powder
```
2 workers (Gurobi WLS overage above ~3 concurrent), 30 of 32 vCPUs busy (sshd headroom); rows copied off the VM as
each finishes.

## Compute
Cold MC cache: candidate MC ~75k CPU-s per curve at 7 budgets, ~110k at 11; per-placement validation ~35k CPU-s;
joint scoring ~1k CPU-s per deployment x ~44. Total ~300k CPU-s: ~3 h on 32 vCPUs, ~$5. Hard cap $12, 5 h backstop.
Untested combination: min-cost anchors on the simplified pipeline; debugged on the VM.
