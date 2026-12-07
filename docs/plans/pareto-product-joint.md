# Pareto figure on the simplified pipeline: product-availability ILP, joint-MC scoring

Status: DONE 2026-12-06 (approved; results below). Branch `pareto-g500k`.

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

## Results (2026-12-06)
c7i.8xlarge, 09:00-11:47 UTC (~$4), VM torn down and verified. The VM was unreachable over ssh for ~15 min during
the final validation + joint scoring (CPU starvation); it recovered and both rows finished. Figures:
`outputs/figs/pareto-product/pareto-machines-{all-up-,joint-mean-,}powder.png`, tables alongside (`.md`).

All-up (joint MC, fraction of time all 50 RSMs are up) vs mean-RSM validation (1M per placement), nines:

| prices | baseline | $/h | all-up | mean | Powder at its cost: $/h, all-up, mean | Powder min cost: $/h, all-up, mean |
|---|---|---|---|---|---|---|
| rho0 | RF3 random | 11.70 | 3.45 | 4.95 | 10.39, 4.69, 6.02 | 3.01, 3.49, 4.80 |
| rho0 | RF3 min cost | 2.76 | 2.62 | 4.10 | 2.75, 2.97, 4.34 | 2.68, 2.70, 4.11 |
| rho0 | RF5 random | 20.17 | 4.43 | 5.93 | 14.00, 4.71, 6.05 | 4.65, 4.52, 5.71 |
| rho0 | RF5 min cost | 5.33 | 4.18 | 5.69 | 5.00, 4.52, 5.72 | 3.44, 4.15, 5.41 |
| rho0 | RF7 random | 27.73 | 4.54 | 6.03 | 17.33, 4.71, 6.05 | 9.23, 4.68, 6.02 |
| rho0 | RF7 min cost | 7.82 | 4.35 | 5.84 | 7.28, 4.65, 5.99 | 3.59, 4.30, 5.53 |
| rho1 | RF3 random | 12.47 | 3.46 | 4.90 | 11.22, 4.66, 6.00 | 2.94, 3.44, 4.75 |
| rho1 | RF3 min cost | 2.65 | 2.50 | 4.02 | 2.64, 2.90, 4.28 | 2.52, 2.62, 4.03 |
| rho1 | RF5 random | 22.82 | 4.43 | 5.93 | 18.86, 4.69, 6.03 | 6.36, 4.55, 5.81 |
| rho1 | RF5 min cost | 5.17 | 4.10 | 5.62 | 4.87, 4.39, 5.75 | 3.50, 4.12, 5.42 |
| rho1 | RF7 random | 30.22 | 4.54 | 6.03 | 20.94, 4.70, 6.04 | 14.71, 4.68, 6.01 |
| rho1 | RF7 min cost | 7.62 | 4.30 | 5.78 | 7.09, 4.55, 5.90 | 3.87, 4.19, 5.56 |

- Max availability at the baseline's cost beats every baseline on both metrics (all-up +0.16 to +1.24 nines), at
  0-38% lower cost (the 0.01-nine cost tie-break).
- Min cost at the baseline's availability saves 3-77%. On all-up it lands within -0.11..+0.14 nines of the baseline;
  on the mean metric it falls short by up to 0.31 nines (RF7/RF5 min-cost baselines): the ILP meets the target on its
  own (optimistic, selection-on-noise) scores. A margin on the target, or a re-check with validation, would close it.
