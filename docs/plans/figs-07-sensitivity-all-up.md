# Fig 11 on joint availability (all 50 RSMs up), scalability-study strategy

Status: **APPROVED 2026-12-07.** User decisions: target **4.4 nines all-up** (the old 5.5 was on the per-RSM mean;
5.5 all-up is unreachable at every m here); NO_ORPHANS Markov for RF3 and RF5; minimize cost for the joint target;
the ILP takes the product availability as its bound, then re-solves to meet the joint target. Code done
(`scripts/figs/sensitivity_all_up.py`, tests `tests/test_sensitivity_all_up.py`, smoke at 10 RSMs). Budget cap
$60/h (effectively none: nothing used more than $40/h). Candidate fleets at the absolute budgets
$10.1-42/h plus the RF 3/5/7 baselines as columns, rather than scalability's fractions of rf5-blind's cost. Those
fractions put nothing below ~$11/h into the pool, and the min-cost picks at optimistic m are ~$9.8/h. Branch `sensitivity-ondemand-joint` (main merged
in at aa282cd).

## Request (user, 2026-12-07)
"Joint availability is the fraction of time all 50 RSMs are up, calculated by the joint model." Rerun the
sensitivity figure for assumed fault rates 0.25x-4x, with the ILP optimizing for this, using the same strategy as
the scalability graphs (`docs/plans/figs-06-scalability-joint.md`, branch `scalability-joint`). Until then the
current graph (per-RSM mean, 5.5-nine target) is drawn in LazyLog style (`paper/figs/sensitivity/`).

## Metric
- **Joint availability** = `all_users_up` of `powder/faults/joint_mc.joint_availability`. This is the fraction of
  the 720 h horizon during which every one of the 50 user RSMs can commit, with all RSMs on shared machine and
  region/AZ fault timelines. 95% CI from the per-chunk spread.
- Every RSM slot is simulated: 50 slots, not just the distinct placements. The scalability driver's
  distinct-placement shortcut gives the per-RSM mean only, not all-up.
- **Product availability** (the ILP's quantity, as on main's `--objective product`) = prod_j a_j over the 50 RSMs,
  with per-placement exact MC (or the Markov screen). It ignores the overlap of outages, so it sits below all-up:
  shared region outages hit several RSMs at once.

## Run (2026-12-07)
- VM `sens-allup`: c6i.32xlarge (128 vCPU, ~$5.44/h; c7i has no 128-vCPU size), up 00:57 UTC.
- RF5 Markov screening costs ~45-60 core-s per chain here (hyperthreads; ~20 s locally), ~65 min per multiplier,
  so ~10 h for all nine. User raised the cap to **$60**, then **$200** (backstop re-armed to 2026-12-08 13:39 UTC, ~36.5 h after launch).

## Strategy (scalability_joint.py, adapted per assumed multiplier m)
Fixed: on-demand tier (1,000 machines), rho1, 50 RSMs, capacity 5, 720 h, scenario
`canonical-central-az-aware@v3`, Raft Exp(0.2/s) elections, node replacement after 600 s, no gates.

Per m (machines' fault rates x m; region/AZ outages unscaled, as before):
1. **baseline**: `rf5-blind` at rates m (`experiment_sizing.baseline(rf=5, cheap=False, seed=0)`). Its $/h is
   the budget cap, and its placements are columns and the warm start.
2. **candidates**: the default simplified generation. Knapsack fleets at fractions {0.1, 0.2, 0.3, 0.4, 0.5, 0.75,
   1.0} x rf5-blind's $/h, a covering plus 4 randomized passes per fleet. **Screening**: RF3/RF5 by the NO_ORPHANS
   Raft CTMC (steady state, machine faults only, Pardiso; unavailability x1.5 in the ILP); RF7 and baselines by
   500k-run exact MC.
3. **ilp**: min-cost ILP (`cost_tiebreak`) with summed per-RSM unavailability <= -ln(T) (the product bound
   prod a_j >= T; at these values sum u_j = -ln prod a_j to 1e-5). Winner's-curse guard (`min_batches 10`):
   every pick is re-scored to 10 fresh-seed 500k-run batches (5M runs) and the ILP re-solves, up to 200 rounds.
4. **joint check at m**: all-up of the pick at rates m, 5M runs, seed 3e9.
5. **re-ILP** when all-up < T: cap x (product unavail / all-up unavail) x 0.95, at most 3 times; on an infeasible
   solve, back off halfway to the last feasible cap. If none passes, the point is "unreachable within rf5-blind's
   cost".
6. **truth**: all-up of the final pick at 1x, 5M runs, seed 4e9.

## Target T (one value for every m)
Default: **rf5-blind's all-up joint availability at 1x** (5M runs). This is the scalability study's match ("as
available as RF5 price-blind"), measured once at the true rates. From the runs so far, expected values are:
- cheapest on-demand fleet: ~3.9 all-up nines at 1x;
- best 4x deployment within $31/h: ~3.8 at 4x;
- rf5-blind on-demand: probably ~4.3-4.7.

So optimistic m should miss and 2.8x-4x are probably unreachable within rf5-blind's cost (~$31/h). Alternative: a
fixed T you name (e.g. 4.2). Stage 1 prints rf5-blind's value before anything else runs.

## Code
- `scripts/figs/sensitivity_all_up.py` (new). It uses `scalability_joint`'s flow (candidates, guarded min-cost ILP,
  joint check, re-ILP) with: `--scales` (rate multiplier); all-up as the matched metric with every slot simulated;
  cap `-ln T`; `--screen markov` (this branch's `pilot_fleet_frontier.MarkovScreen`); the 1x truth step. Rows:
  `outputs/figs/sensitivity-all-up/rows/x<m>-rho1.json`, with every component's wall/CPU seconds.
- Exporter + gnuplot: `export_sensitivity_gnuplot.py` gains an `--metric all-up` reader. Same LazyLog figure:
  (a) all-up nines (true at 1x and expected at m) vs m with the target, (b) $/h vs m.
- Tests: all-up cap arithmetic; re-ILP back-off; unreachable path (stubbed solver and joint); smoke at N=5.

## Stages
0. Code + tests, local.
1. Local smoke: m = 1, N = 50, 100k exact / 200k joint runs (~30-45 min, $0). Gives rf5-blind's all-up at 1x (the
   default T), so you can confirm T before stage 2.
2. VM: c7i.32xlarge (128 vCPU, ~$5.71/h), `POWDER_CPU_HANDLE=sens-allup`, the 9 m **sequentially with one Gurobi
   session**, because the WLS licence is shared with the scalability VM (`cpu-scal`) and 3 sessions trip "Overage".
   Estimated cost per m:
   - screening ~12k candidates (RF5 Markov ~20 core-s each, RF7 MC): ~100k core-s;
   - guard + ILP rounds;
   - 2-5 joint runs of 5M (~1 min each).
   That is ~25-35 min per m, **~4-5.5 h, ~$23-31; hard cap $35**, backstop 6 h. Cheaper variant: Markov for RF3
   only (RF5 by MC, ~4x cheaper per RF5 candidate), ~2.5-3.5 h, ~$15-20.
3. Fetch, tear down + verify, export + gnuplot + preview check, results here, commit.

## Open questions
1. Target: rf5-blind's all-up at 1x (default), or a number?
2. Screening: RF3+RF5 Markov (default, as you asked), or RF3-only Markov to save ~$10?
3. Budget cap: rf5-blind's $/h at each m (scalability's rule; makes 2.8x-4x likely unreachable), or a higher
   fixed cap (e.g. $60/h, RF7 range)?

## Product bound 4.15 (user, 2026-12-07 07:45 UTC)
The first sweep used the product bound B = T = 4.4. Its rows are on the VM in `rows-pb4.4/` and
`logs/run-pb4.4.log`:

| m | $/h | product | all-up at m | all-up at 1x |
|---|---|---|---|---|
| 0.25 | 9.79 | 4.403 | 4.787 | 3.980 |
| 0.35 | 9.87 | 4.402 | 4.833 | 4.222 |
| 0.5 | 10.47 | 4.401 | 4.826 | 4.484 |
| 0.7 | 17.58 | 4.400 | 4.798 | 4.636 |

At m = 1 the first solve was infeasible. Product >= 4.4 needs every RSM at about 6.1 nines, and even rf7-blind
reaches only 4.29. All-up sits about 0.4 nines above the product, because shared region/AZ outages count once,
not once per RSM. So 4.4 all-up was reachable; only the bound was too strict.

User decision: the first ILP uses product bound **4.15** at every m (`--product-bound-nines 4.15`). If a pick's
joint (all-up) availability at m is below 4.4, the bound is raised by the re-ILP rule and the ILP is solved again.
If 4.15 itself is infeasible, the bound is loosened by the best baseline's product/all-up ratio (commit 9ebbe65).
Relaunched at 07:45 UTC on all nine m, reusing the per-m Markov/exact caches. 1.4x had about 40 min of
screening done when the old run was stopped; that work was not saved.
