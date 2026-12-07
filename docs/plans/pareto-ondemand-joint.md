# Pareto figure, on-demand only, matched on joint availability with the scalability solver

Status: PLAN, awaiting approval (2026-12-07). Supersedes the min-cost points of `pareto-product-joint.md`: those met
the target on optimistic per-placement scores and missed the baseline's joint mean by up to 0.31 nines.

## User request (2026-12-07)
- Rerun the Pareto figure without spot VMs.
- Fix the joint-availability misses of the min-cost points.
- Use the scalability experiments' solving technique:
  - Markov screening for RF3/RF5 and MC only for RF7.
  - Then the joint availability simulation.

## Model (driver `scripts/figs/pareto_joint.py`; helpers from `scripts/figs/scalability_joint.py`)
Settings, as in `pilot_fleet_frontier.py` / the scalability study:
- 1x fault rates.
- Catalogue tier **ondemand**: no spot machines anywhere, including baselines and candidates. Each row records a
  `spot` count, which must be 0.
- N = 50 RSMs, capacity 5.
- Raft with Exp(0.2/s) elections.
- Node replacement after 600 s.
- 30-day horizon.
- Prices rho0 and rho1.

Per price:
1. **Baselines**:
   - The grid is RF 3/5/7 x {random, min cost} placement (`experiment_sizing.baseline`, seed 0), 6 per price.
   - Product availability: 500k-run exact MC per placement, then re-scored to 5M.
   - Joint availability: 5M runs on shared fault timelines. It gives the mean over RSMs and the all-RSMs-up
     fraction.
2. **Candidates**, shared by the 6 baselines and built with the scalability pipeline:
   - 16 k-means clusters plus a centroid-table machine score.
   - Gurobi knapsack fleets at {0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0} x the dearest baseline's $/h, and at each
     baseline's $/h.
   - A covering plus 4 randomized packing passes per fleet.
   - Every baseline's placements are added as columns.
   - The pool is capped at 5,000 by an alternating cheapest / lowest-downtime quota per RF.
   - Screening:
     - RF3/RF5: Markov steady state, NO_ORPHANS, with a 1.5x pessimism factor.
     - RF7: 500k-run exact MC.
3. **Powder at the baseline's cost (max availability)**:
   - Gurobi maximizes summed availability with budget = the baseline's $/h.
   - Winner's-curse guard: every pick is re-scored to 10 x 500k fresh-seed runs, and the ILP re-solves until all
     picks are re-scored.
   - Then the joint MC.
   - If the pick loses to the baseline on joint availability, the point shown is the best joint mean among the
     deployments evaluated at <= the baseline's cost: the ILP pick, the matched min-cost picks and the baseline.
     The row records this as `fallback`.
4. **Powder at the baseline's availability (min cost)**:
   - `guarded_min_cost` with cap = N(1 - max(baseline product availability, baseline joint mean)) (user decision
     2026-12-07: start from the stricter of the two), budget = the baseline's $/h, and a
     warm start from the baseline.
   - Joint MC of the result.
   - **Matched** means it is at least the baseline on *both* the joint mean and all-up, with no tolerance. The joint
     MC uses common random numbers (seed 2e9 for every deployment).
   - On a miss, re-ILP:
     - New cap = the pick's summed unavailability x min over the two metrics of (baseline joint unavailability /
       pick joint unavailability) x 0.95.
     - If a cap is infeasible, back off geometrically to the last feasible cap.
     - At most 5 re-ILPs.
   - If nothing matches, the point is not drawn and the row records `fallback: baseline`. The baseline is always a
     column, so this means no cheaper match was found.

Joint MC detail: distinct placements are simulated once, with the mean weighted by multiplicity. Every job is
unsharded at N=50, so all-up is reported.

## Figure
- `python scripts/figs/export_pareto_gnuplot.py outputs/figs/pareto-ondemand-joint all-up pareto-ondemand`
  writes `paper/figs/pareto-ondemand/data/`.
- Then run `gnuplot pareto.gp` in `paper/figs/pareto-ondemand/`, in LazyLog style.
- The axis ranges are set from the data.
- There is also a joint-mean version.

## Commands (VM c7i.48xlarge, us-west-2, on demand $8.568/h)
```
POWDER_CPU_TYPE=c7i.48xlarge POWDER_CPU_HANDLE=pareto-od POWDER_CPU_MAX_MIN=180 infra/cpu/cpu_vm.sh up
POWDER_CPU_HANDLE=pareto-od infra/cpu/cpu_vm.sh setup
POWDER_CPU_HANDLE=pareto-od infra/cpu/cpu_vm.sh run 'setsid nohup python scripts/figs/pareto_joint.py \
  --prices rho0 rho1 --tier ondemand --mc-threads 184 --gurobi-threads 32 \
  > outputs/figs/pareto-ondemand-joint/run.log 2>&1 < /dev/null &'
# every 5 min: fetch outputs/figs/pareto-ondemand-joint (rows + run.log), check process alive + free memory
POWDER_CPU_HANDLE=pareto-od infra/cpu/cpu_vm.sh down    # then status, to verify nothing is left
```
- 184 MC threads out of 192 vCPUs leave 8 free, for sshd and the watcher.
- There is one Gurobi process at a time, within the WLS session limit.

## Compute limits
- Estimate:
  - Per price: about 10 min of Markov/MC screening (scalability N=100 to 300 screened 1.3k to 2.3k candidates in
    4 to 8 min).
  - 12 baseline and pick joint runs per price, at about 20 s each, plus up to 30 re-ILP joint runs.
  - Re-scoring MC.
  - Total: about 30 to 45 min per price, 1 to 1.5 h overall, **about $10 to 15**.
- Hard limits:
  - Instance backstop after 180 min, about $26 at most.
  - Stop and report if the run passes $30 or 2.5 h.
- Local smoke test (2026-12-07, small run counts, RF3 only, both prices, Markov path):
  - It ran end to end in 30 s.
  - One rho1 min-cost miss matched after 1 re-ILP.
  - No spot machines.

## Outputs
- `outputs/figs/pareto-ondemand-joint/rows/x1-{rho0,rho1}.json`.
- `run.log`.
- `paper/figs/pareto-ondemand/`.
