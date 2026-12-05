# Fig (scalability): optimizer cost vs savings at matched joint availability, 1 to 100k RSMs

Status: IN PROGRESS. Supersedes the untracked draft `figs-05-ilp-scalability-matched-rf5.md` (5 slots per
machine, N <= 1000, budget-grid matching on exact MC).

## User decisions (2026-12-04)
- Sweep the number of RSMs N from 1 to 10,000, and up to 100,000 if runtime permits.
- Capacity 500: a machine can hold replicas of up to 500 RSMs.
- No budget cap. The ILP finds the minimum-price deployment that is at least as available as `rf5-blind`. The
  earlier $15/h per 50 RSMs ratio no longer applies.
- The availability match uses the **joint** simulator (`powder/faults/joint_mc.py`).
  - If the ILP deployment's joint availability is below `rf5-blind`'s, tighten the product (per-RSM) bound and
    re-solve the ILP.
- Record the runtime of every component:
  - ILP solve
  - MC candidate generation
  - joint simulation
  - each re-ILP
- Both pricings: `rho0` (independent) and `rho1` (reliability-correlated).
- Monthly reconfiguration: compare one solve's VM cost with the savings per month.
- Run on a VM. The user waived pre-launch approval for this study.

## Pipeline (logic on main `aea1cd5`; driver `scripts/figs/scalability_joint.py`)
Settings, per (N, price), each run sequential:
- 1x fault rates.
- Catalogue tier `all`.
- Raft with Exp(0.2/s) elections.
- Node replacement after 600 s.
- Exactly as `scripts/pilot_fleet_frontier.py`.

1. **baseline**:
   - `rf5-blind` = `experiment_sizing.baseline(rf=5, cheap=False, seed=0)`.
   - Its product availability is the 500k-run exact MC per distinct placement.
   - Its joint availability is the **target**.
2. **candidates** (MC candidate generation), the default simplified pipeline:
   - 16 k-means clusters with a centroid-table machine score.
   - Gurobi knapsack fleets at {0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0} x `rf5-blind`'s $/h.
   - A covering plus 4 randomized packing passes per fleet.
   - `rf5-blind`'s placements are added as columns.
   - Exact MC (500k runs) on every candidate.
3. **ilp**:
   - `pilot_fleet_frontier.cost_tiebreak` with `cap_ppm = N (1 - target) 1e6`. This minimizes $/h subject to
     summed per-RSM unavailability <= N (1 - target), which is the product bound at the target.
   - Budget = `rf5-blind`'s $/h, so never costlier than the baseline.
   - Warm start from `rf5-blind`.
4. **joint**: the chosen deployment's joint availability.
5. **reilp**: if joint < target:
   - Set the cap to `N (1 - target) x (product unavail / joint unavail) x 0.95`. This assumes the deployment's
     joint/product ratio carries over to the next deployment.
   - Re-solve and re-score jointly.
   - If a re-solve is infeasible, back off geometrically halfway to the last feasible cap.
   - At most 3 re-ILPs.
   - If none matches, the point is drawn hollow (unmatched).

No caching: each configuration uses a fresh temp cache directory, deleted afterwards.

## Joint MC
- Each run is one year (the catalogue horizon) on shared fault timelines.
- 500k runs per deployment, fixed seed (common random numbers between `rf5-blind` and the ILP deployments).
- Only distinct placements are simulated, with the user-RSM mean weighted by multiplicity. With no gate RSMs:
  - The mean over users is linear in per-user availability.
  - RSMs on the same machines have the same law.
  - So this is the same estimand, and the cost does not grow with N for repeated placements.
- No gate RSMs (main's default). Consequence: the joint mean has the same expectation as the product mean, so the
  gaps found are MC noise (different seeds, 500k runs each), not correlation.
- s.e. = spread of per-chunk (2,000-run) weighted means.

## Figure (`scripts/figs/render_scalability_joint.py`)
- One panel per pricing; log-log; x = RSMs.
- Blue: optimizer VM cost per solve, in $/month at monthly reconfiguration. Computed as optimizer wall seconds
  (candidates + exact MC + ILP + joint + re-ILPs) x VM $/h. The rf5-blind baseline scoring is not counted: it is
  the reference, not the optimizer.
- Orange: savings per month = (`rf5-blind` $/h - matched ILP $/h) x 730.
- A CSV with every component's wall seconds is written next to the figure.

## Outputs
- `outputs/figs/scalability/joint-matched/rows/<price>-n<N>.json`
- `scalability.{png,pdf,csv}`

## Results
(filled in after the run)
