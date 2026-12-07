# Sensitivity figure (Fig 11) rerun: 1,000 on-demand machines, current fleet ILP, joint-model check

Status: **DONE 2026-12-05** (results below; VM torn down and verified). Previously: APPROVED 2026-12-05. User decisions: "Do the new ILP generation, optimize product availability,
and then plot joint availability" -- i.e. the current default candidate generation (open question 1 below), the ILP
objective stays the per-RSM independence product (no gates, open question 2), and the plotted truth is the joint
estimate at 1x. Violation rule: the default (joint point estimate < SLA). Stage 1 started locally. Branch `sensitivity-ondemand-joint` (off
`main` 11fbe49).

## Revision 2026-12-05 (after stage 1; supersedes the SLA, grid and VM size below)
- Stage 1 (m = 1, fraction grid, local) was stopped after 2 budgets. On-demand only, every budget below
  $11.08/h was infeasible (cheapest feasible fleet ~$9.8/h, from the RF3 cheapest-first baseline), and $11.08/h
  already validated at 5.84 nines. The 1x on-demand frontier spans ~5.4-6.0 nines, so a 5-nine SLA never binds.
  Partial output: `outputs/figs/sensitivity-ondemand-stage1-fractions/` (its exact cache is reused).
- **SLA target (user decision):** a test at the high-fault end sets it. Joint MC (1M runs, no gates, seed 2e9) of
  every 4x deployment; target = the best joint nines at 4x rounded down to 0.05 (`target.json`). Then for every m,
  pick the cheapest deployment whose product (validated) availability meets the target, check it with the joint
  estimator at m (seed 3e9), and re-select on a violation, as below.
- **Budgets (user decision):** absolute, shared by every m: `--budgets-usd 10.1 10.4 10.8 11.3 12.25 13.5 16 20 31`
  plus `--cheapest-budgets` (adds the RF 3/5/7 cheapest-first costs, ~$9.79 / $17.5 / $24.9 at 1x).
- **VM (user decision: VM):** c7i.16xlarge (64 vCPU, ~$2.86/h), `POWDER_CPU_HANDLE=sens-ondemand`,
  `POWDER_CPU_MAX_MIN=390`, hard cap $20 total. Driver: `scripts/figs/run_sensitivity_ondemand.sh` (all 9 m in
  parallel; 4x joint test as soon as its row lands; then selection at the target).
- Note: without gates the joint *mean* has the same expectation as the product; the joint run also reports the
  all-RSMs-up fraction (`all_users_up`), which is much lower. The target uses the mean.

## Question
Fig 11 asks what happens when the operator's assumed fault rates are m x the truth (the truth is 1x). The last run
(2026-11-17, `outputs/figs/sensitivity-new/`, section "Sensitivity with the new scoring" of
`figs-01-whatif-modeling-scale-sensitivity.md`) used three things that are now out of date: the 2,000-machine
spot + on-demand catalogue, the old pipeline (min-batches 3, ILP <-> MC loop), and per-placement validation only.
This rerun changes three things:
1. **Catalogue:** the 1,000 on-demand machines only (`--tier ondemand` on
   `machines-od1000-spot1000-seed0-az`).
2. **Optimizer:** the current default fleet-ILP pipeline (merged 44cf1ff): Gurobi knapsack fleets, a
   deterministic covering plus randomized packing passes ranked by the centroid-table score, exact MC on every
   candidate (max(100k, 500k/sqrt(m)) runs), one Gurobi ILP, then the 0.01-nines cost tie-break.
3. **Joint-model check:** a deployment is accepted only if the joint estimator (`powder/faults/joint_mc.py`, all
   RSMs on shared fault timelines) at the **assumed** rates m also meets the SLA. If it does not, we re-select.

## Fixed inputs (same as the 2026-11-17 run unless noted)
- Scenario `canonical-central-az-aware@v3`, rho1 prices, 50 RSMs, capacity 5, 720 h horizon, Raft with
  Exp(0.2/s) elections, node replacement after 600 s, and region/AZ outages unscaled.
- SLA **5.0 nines**. The 1x on-demand frontier from the earlier pipeline (`outputs/figs/pareto-gates/ondemand`)
  reached 5.39 nines at $9.79/h, so 5 nines lies inside the range.
- No gate RSMs, as in Fig 11 (see open question 2).

## Grid
- m in **{0.25, 0.35, 0.5, 0.7, 1, 1.4, 2, 2.8, 4}**.
- Budget fractions **{0.1, 0.125, 0.15, 0.175, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.75}** plus `--cheapest-budgets`.
  These are denser than in the last run around the on-demand SLA cost, which is about 0.3-0.35 at 1x. Stage 1
  checks that this grid brackets the SLA.
- `--validate-runs 1000000`: each budget's final deployment is re-scored at rates m on independent seeds.

## Selection with the joint check (new: `scripts/figs/sensitivity_joint.py`)
For each m:
1. Sort the saved deployments (`new_ilp`, feasible) by $/h. Candidates are the deployments whose validated
   availability at rate m is at least the SLA.
2. Starting from the cheapest candidate, run the joint MC **at rates m**: 1M runs, base seed 3e9 (disjoint from
   the optimizer seeds, the validation seeds and `joint_validate`'s 2e9).
3. If the joint point estimate is at least 5.0 nines, **accept**. Otherwise record a *joint violation*
   (deployment, joint nines with its 95% CI) and move to the next-cheapest candidate. Repeat until one passes.
4. If no saved deployment passes, re-run the pipeline for that m once, with budget fractions extended past the
   largest that passed validation ({1.0, 1.25, 1.5}), and repeat steps 1-3 (stage 4). If that also fails, report
   the point as "SLA unreachable at m".
5. **Truth** for the accepted deployment, scored at 1x: (a) joint MC, 1M runs, seed 4e9 (the headline); (b) the
   existing per-placement independent 1M-run truth (`sensitivity.py`, `SEED_OFFSET`), so the result can be
   compared with the old Fig 11.

Output: `outputs/figs/sensitivity-ondemand/sensitivity-joint.json`. It has one record per m: the accepted
deployment, its cost, believed/validated/joint-at-m nines, every rejected deployment with its joint value, and both
truths with CIs.

Note: without gates, the joint mean is the same estimand as the per-RSM mean, because sharing machines changes no
marginal law (`joint-final-estimator.md`). A joint violation therefore means that a fresh, whole-deployment estimate
at the operator's own rates disagrees with the optimizer's scores (winner's curse or rare-event noise). It does not
come from correlation. The joint run's per-run variance is higher because of shared region outages, which is why it
uses 1M runs.

## Figure
The layout matches Fig 11. Top: true nines (joint at 1x, 95% CI) vs m, with the SLA line and the violating region
shaded. Points that needed re-selection get a hollow marker at the first pick's joint-at-m value. Bottom: $/h vs m.
An optional grey overlay shows the 2026-11-17 mixed-catalogue curve. Rendering: `render.py sensitivity-joint`,
output `outputs/figs/sensitivity-ondemand/sensitivity-joint.{png,svg}`.

## Code (stage 0; no experiment compute)
- `scripts/figs/sensitivity_joint.py`: the selection loop above. It reuses `joint_availability`,
  `common.machines(m, price)` and `sensitivity.py`'s truth function. `--joint-runs`, `--sla-nines`, `--threads`,
  `--rows`. The joint function is injectable for tests.
- `scripts/joint_validate.py`: add `--rate-scale` (score a row's deployments at rates other than the row's), so
  the 1x truth can also be recomputed on its own.
- `render.py`: a `sensitivity-joint` panel.
- Tests (`tests/test_sensitivity_joint.py`, using a stub joint function): the cheapest candidate passes; one
  violation followed by acceptance; none passes, which requests the stage-4 re-run; validated-below-SLA
  deployments are skipped; the seeds are disjoint.

## Stages and commands
0. Code + tests (local): `python -m pytest tests/test_sensitivity_joint.py tests/test_joint_mc.py`.
1. **m = 1 locally (8 cores, ~1 h, $0).** This checks the grid and timing, and gives the m = 1 point:
   ```
   python scripts/pilot_fleet_frontier.py --tier ondemand --scales 1 --prices rho1 \
     --budget-fractions 0.1 0.125 0.15 0.175 0.2 0.25 0.3 0.35 0.4 0.5 0.75 --cheapest-budgets \
     --validate-runs 1000000 --workers 1 --mc-threads 8 --gurobi-threads 8 \
     --output outputs/figs/sensitivity-ondemand --cache-dir outputs/figs/sensitivity-ondemand/cache
   ```
   Gate: some validated deployment is below 5 nines and some is above. If not, I adjust the fractions and report
   before stage 2.
2. **The other 8 m values on a VM.** `infra/cpu/cpu_vm.sh` on a c7i.8xlarge (32 vCPU, ~$1.4/h),
   `POWDER_CPU_HANDLE=sens-ondemand`, `POWDER_CPU_MAX_MIN=420`. The command is the same with
   `--scales 0.25 0.35 0.5 0.7 1.4 2 2.8 4 --workers 4 --mc-threads 8 --gurobi-threads 8 --resume`.
   Estimate 3-5 h (the 2026-11-17 sweep took 75 min; the simplified pipeline uses ~3x the CPU), about $5-8.
   **Hard cap $20**: I tear down and report if spend would pass it.
3. Joint selection + truth on the same VM, right after stage 2 (~30-60 min at 32 threads; 9 m x 2-4 joint runs
   of 1M at ~1 min each, plus 1M per-placement truths):
   `python scripts/figs/sensitivity_joint.py --rows outputs/figs/sensitivity-ondemand/rows --joint-runs 1000000 --threads 32`.
   Then rsync the results back, run `down`, and verify teardown.
4. Conditional: the extended-budget pipeline re-run for any m with no passing deployment (same VM if it is still
   up; counted in the same $20 cap).
5. Render, write the results section here, and commit on this branch. Merging into local main happens only when
   you ask.

Fallback: stage 2 can also run locally (~16-24 h, $0) if you prefer no VM.

## Open questions
1. **"New ILP Markov generation strategy":** I read this as the current default candidate generation
   (knapsack fleets + coverings + randomized passes ranked by the centroid-table MC score, exact MC on every
   candidate). Main has no separate Markov-based candidate generator; Markov is used only by the legacy
   random-menu comparison and by PD's gradient table. If you mean something else, such as unmerged work on
   another branch, point me to it.
2. **Gates:** should the run add TiDB gates (`--gate meta:45 --gate system:45`)? With gates, the joint check
   also tests the gate-overlap and correlation effects. Without them it is purely an independent re-check.
   Default: no gates, as in Fig 11.
3. **Violation rule:** a joint point estimate below 5.0 nines (default; stricter for the operator). The
   alternative is the joint 95% upper bound below 5.0, i.e. a statistically clear miss.
4. **Where to run:** VM (default, about $5-8, cap $20) or local only.

## Checklist
- [x] 0 code + tests (`tests/test_sensitivity_joint.py` 6/6; render smoke on synthetic data)
- [x] 1 m = 1 local, grid check -> failed usefully (5 nines never binds on-demand); revised above
- [x] 2 VM sweep (all 9 m; x0.35 rerun alone after a Gurobi licence error)
- [x] 3 4x joint test (target 5.40) + joint selection + truths
- [x] 4 conditional re-runs: none needed (0 joint violations)
- [x] 5 figure + results + commit

## Results (2026-12-05, `outputs/figs/sensitivity-ondemand/`, code at 0f8ae9c)

Figure: `outputs/figs/sensitivity-ondemand/sensitivity-joint.{png,svg}`. Data: `sensitivity-joint.json`,
`target.json`, rows in `rows/`, 4x joint test in `joint/x4-rho1.json`, logs in `logs/`.

**Target from the 4x test.** Joint MC (1M runs, no gates) of the 12 saved 4x deployments ($9.79-26.78/h) gave 4.59-5.44
nines. The best was 5.442 at $26.78/h, so the target is **5.40 nines**. At 4x, joint and validated product agree to
<= 0.013 nines at every budget. As expected without gates, the joint mean is not lower than the product. The
all-RSMs-up fraction is much lower: 0.9989-0.9999 at 4x and 0.99988-0.99998 at 1x (about 4 nines).

| m | $/h | RF mix | validated @ m | joint @ m | true joint @ 1x (95% CI) | per-placement truth | candidates |
|---|---|---|---|---|---|---|---|
| 0.25 | 9.79 | 50x RF3 | 6.05 | 6.04 | 5.39 [5.38, 5.39] | 5.38 | 12 |
| 0.35 | 9.79 | 50x RF3 | 5.89 | 5.89 | 5.39 [5.38, 5.40] | 5.39 | 12 |
| 0.5 | 9.79 | 50x RF3 | 5.74 | 5.74 | 5.40 [5.39, 5.40] | 5.39 | 12 |
| 0.7 | 9.79 | 50x RF3 | 5.58 | 5.58 | 5.40 [5.40, 5.41] | 5.40 | 12 |
| 1 | 10.08 | 50x RF3 | 5.68 | 5.67 | 5.68 [5.67, 5.69] | 5.69 | 11 |
| 1.4 | 10.08 | 50x RF3 | 5.51 | 5.51 | 5.67 [5.66, 5.69] | 5.68 | 11 |
| 2 | 10.36 | 50x RF3 | 5.44 | 5.44 | 5.77 [5.76, 5.78] | 5.78 | 10 |
| 2.8 | 12.89 | 50x RF3 | 5.43 | 5.43 | 5.87 [5.83, 5.92] | 5.91 | 6 |
| 4 | 22.81 | 50x RF5 | 5.42 | 5.42 | 6.01 [5.99, 6.02] | 6.01 | 2 |

- **No joint violations.** At every m the cheapest deployment that validated at the target also passed the joint
  check at the assumed rates, on fresh seeds. Joint and product differ by <= 0.01 nines throughout, so no re-selection
  or pipeline re-run was triggered.
- **Optimistic side (m <= 0.7).** Every m picks the cheapest feasible on-demand fleet ($9.79/h, 50x RF3), whose true
  availability is 5.39-5.40 nines, i.e. at the target. 0.25-0.5x miss by <= 0.01 nines (CI upper bound 5.39-5.40). On
  this catalogue an optimistic operator loses almost nothing, because there is nothing cheaper to buy. In the
  2026-11-17 spot + on-demand run, the same error cost 0.6-1.3 nines.
- **Pessimistic side (m > 1).** Over-provisioning: true availability rises to 6.01 nines and cost rises from
  $10.08/h at 1x to $12.89/h at 2.8x (+28%) and $22.81/h at 4x (+126%, the switch to RF5).
- **1x** pays $10.08/h for 5.68 nines. The $9.79/h fleet validates at ~5.39 at 1x, just under the target.
- Joint 1x truth vs per-placement truth: <= 0.04 nines apart (2.8x has the widest CI).

**Run notes.** VM c7i.16xlarge 07:05-12:11 UTC (5.1 h, ~$14.6 of the $20 cap); torn down, `status` empty, instance
terminated. The 9-worker sweep lost x0.35 at its last budget to `GurobiError: Overage for too long, 3 active sessions`
(WLS licence session limit). Rerun alone with the same cache (`outputs/figs/sensitivity-ondemand-x035/`, 4 min) and
its row copied into `rows/`. The driver therefore wrote `logs/FAILED` after the 4x test, and the selection was run by
hand at `--sla-nines 5.4`.

## Rerun at a 5.7-nine target (2026-12-06, user decision)

The user wanted a higher target so that it can be violated. Decisions: 5.7 nines; multipliers that cannot reach it
within the saved budgets (max $31/h) are marked unreachable (no new ILP runs). It is re-selection only, from the same
rows, run locally (8 cores, ~50 min, $0):
`python scripts/figs/sensitivity_joint.py --sla-nines 5.7 --threads 8 --output outputs/figs/sensitivity-ondemand/sensitivity-joint-sla5.7.json`.
Same seeds as the 5.4 run, so deployments picked by both get identical estimates. Figure:
`outputs/figs/sensitivity-ondemand/sensitivity-joint-sla5.7.{png,svg}` (`render.py sensitivity-joint <json>` now names
the figure after the JSON and shades unreachable m in grey).

| m | $/h | validated @ m | joint @ m | true joint @ 1x (95% CI) | meets 5.7 |
|---|---|---|---|---|---|
| 0.25 | 9.79 | 6.05 | 6.04 | 5.39 [5.38, 5.39] | no (-0.31) |
| 0.35 | 9.79 | 5.89 | 5.89 | 5.39 [5.38, 5.40] | no (-0.31) |
| 0.5 | 9.79 | 5.74 | 5.74 | 5.40 [5.39, 5.40] | no (-0.30) |
| 0.7 | 10.09 | 5.83 | 5.84 | 5.67 [5.65, 5.68] | no (-0.03) |
| 1 | 10.35 | 5.77 | 5.78 | 5.77 [5.75, 5.78] | yes |
| 1.4 | 11.82 | 5.71 | 5.73 | 5.86 [5.85, 5.88] | yes |
| 2 | 22.97 | 5.72 | 5.71 | 6.01 [5.99, 6.02] | yes |
| 2.8 | -- | max 5.59 | | unreachable within $31/h | |
| 4 | -- | max 5.44 | | unreachable within $31/h | |

- The target is now violated on the whole optimistic side. Assuming 0.25-0.5x the true rates, the operator buys the
  cheapest fleet, believing 5.74-6.04 nines, and truly gets 5.39-5.40 (0.3 nines short). At 0.7x the miss is 0.03
  nines, which is outside the CI.
- There are still 0 joint violations. At the assumed rates, joint and validated product agree to within 0.02 nines, so the
  joint check never rejects a pick. The misses come from wrong input rates, not from the estimator.
- Pessimistic: 1.4x costs +14% and 2x +122% over 1x ($22.97 vs $10.35/h) for 5.86 and 6.01 true nines. At 2.8x and 4x
  the optimizer cannot reach 5.7 believed nines within $31/h at all.
- Plain Monte Carlo throughout (no stratified or importance sampling; `is_beta` 1.0; the deployment engine rejects
  stratified jobs).

## 5.5-nine target, with the pessimistic end re-optimized (2026-12-06, user decision)

- Re-pick all 9 m at 5.5 nines from the saved rows, locally (`sensitivity-joint-sla5.5.json`).
- Rerun the ILP for 2x, 2.8x and 4x with budgets extended to $36/$42/$50/$60 (RF7 range) so 4x can reach 5.5 if any
  fleet does (the best at $31/h was 5.44). Same seed and grid otherwise, and the first run's exact caches, so the old
  budgets reproduce. Then a joint-checked selection at 5.5 on those rows. Driver: `scripts/figs/run_sensitivity_ext.sh`
  -> `outputs/figs/sensitivity-ondemand-ext/`. VM c7i.16xlarge, `POWDER_CPU_HANDLE=sens-ext`, `POWDER_CPU_MAX_MIN=240`,
  2 Gurobi workers, cap $12.
- **Markov-screened arm (user decision 2026-12-06):** "Monte Carlo no orphans for 3, 5 node RSMs", with a 30-day
  testing window. New `pilot_fleet_frontier.py --screen markov`: RF3/RF5 candidates without an MC score get the
  NO_ORPHANS Raft CTMC steady state (machine faults only; Pardiso, RF5 ~20 s, RF3 ~0.03 s), and their unavailability
  is x1.5 in the max-availability ILP. RF7 and baselines use exact MC. Every ILP pick is re-scored by exact MC (`--rounds 50`).
  All MC (candidate re-scores, validation, joint check, truths) uses the catalogue's 30-day horizon (720 h), as every
  run in this plan already did. Scope: 2x/2.8x/4x, same budgets as the extension, target 5.5, fresh caches.
  Driver `scripts/figs/run_sensitivity_markov.sh` -> `outputs/figs/sensitivity-ondemand-markov/`. VM c7i.32xlarge (128
  vCPU, ~$5.71/h), `POWDER_CPU_HANDLE=sens-markov`, after the extension frees its Gurobi sessions; cap $15.

## Results at the 5.5-nine target (2026-12-07)

The first 6 multipliers come from the original rows, re-picked locally
(`outputs/figs/sensitivity-ondemand/sensitivity-joint-sla5.5.json`). 2x, 2.8x and 4x were re-optimized with budgets
up to $60/h (`outputs/figs/sensitivity-ondemand-ext/`). Paper figure, LazyLog style:
`paper/figs/sensitivity/sensitivity-{avail,cost,key}.pdf` + `sensitivity-figure.tex` (exporter
`scripts/figs/export_sensitivity_gnuplot.py`). Metric: mean RSM availability from the joint MC (not all-RSMs-up;
that rerun is planned in `figs-07-sensitivity-all-up.md`).

| m | $/h | validated @ m | joint @ m | true joint @ 1x (95% CI) | meets 5.5 |
|---|---|---|---|---|---|
| 0.25 | 9.79 | 6.05 | 6.04 | 5.39 [5.38, 5.39] | no |
| 0.35 | 9.79 | 5.89 | 5.89 | 5.39 [5.38, 5.40] | no |
| 0.5 | 9.79 | 5.74 | 5.74 | 5.40 [5.39, 5.40] | no |
| 0.7 | 9.79 | 5.58 | 5.58 | 5.40 [5.40, 5.41] | no |
| 1 | 10.08 | 5.68 | 5.67 | 5.68 [5.67, 5.69] | yes |
| 1.4 | 10.08 | 5.51 | 5.51 | 5.67 [5.66, 5.69] | yes |
| 2 | 11.12 | 5.53 | 5.52 | 5.84 [5.82, 5.85] | yes |
| 2.8 | 19.16 | 5.53 | 5.53 | 5.97 [5.95, 5.98] | yes |
| 4 | -- | max 5.46 | | unreachable | |

- The extension did not change 2x or 2.8x: they pick the same deployments as before. The larger budgets add
  RF5/RF7 mixes up to $40/h at 2x, 2.8x and 4x, but the ILP never spends more.
- 4x plateaus at 5.46 validated nines from ~$33/h, whether the budget is $36 or $60 (RF7 price-blind is 5.43 at
  $43.8/h). At 4x assumed rates, 5.5 is unreachable on this catalogue, not merely over budget.
- Still 0 joint violations.
- Run notes. VM sens-ext (c7i.16xlarge), 22:53-00:33 UTC (~$4.8), torn down and verified. The first attempt lost
  2.8x/4x to the Gurobi WLS limit, because the other session's `cpu-scal` VM holds a session too. It was resumed
  from the cache with one worker. The Markov-screened arm was not run: it is superseded by the all-RSMs-up plan.
