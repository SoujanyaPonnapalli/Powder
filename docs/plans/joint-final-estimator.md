# Joint final availability estimator (all RSMs on shared fault timelines, gates past their lease)

Status: IMPLEMENTED 2026-12-04 (branch `joint-estimator`). User decision: "Just do the final estimator only" -- the
joint Monte Carlo re-scores final deployments; the optimizer (fleet ILP, candidate scoring) is unchanged.

## Question
Fleet-ILP results score each RSM alone and fold the gate RSMs (TiDB schema metadata `meta`, system tables
`system`; `--gate NAME:T`) in as an independence product, `user mean x prod_g (1 - post-T tail_g)`. Two things the
product cannot see: (1) a gate outage that overlaps a user RSM's own outage costs nothing extra (the product counts
it twice); (2) gate and user outages are correlated through shared machines and shared region/AZ outages. The joint
estimator measures the composite directly.

## Model
- One run = one horizon (720 h) of the whole deployment: every user RSM (one per ILP slot, so a placement used by
  `x_j` RSMs is simulated `x_j` times) and every gate RSM, each by the ordinary engine (Raft-like protocol, node
  replacement strategy, scenario network outages), all on the same run seed.
- Shared fault timelines (`SharedStreams`, `rust/powder-mc/src/sim/simulator.rs`): a node on machine `m` draws its
  transient-failure, recovery and data-loss clocks from the stream keyed by (run seed, `m`); every region / AZ /
  global outage process draws from the stream keyed by (run seed, domain). Each stream is consumed in an order fixed by
  that machine's (domain's) own history, so all RSMs on `m` see identical fault instants, and each RSM's marginal law
  is exactly the independent engine's. Replacement nodes (after data loss), syncs, elections and strategy delays stay
  on the RSM's own stream (a replacement is a fresh unit; PD would not put every RSM's replacement on one machine).
- A user RSM is down at t when it cannot commit, or some gate has been unable to commit for longer than its lease T at
  t: a gate's maximal cannot-commit episode `[s, e)` with `e - s > T` blocks `[s + T, e)` (the same post-threshold
  tail the ILP's thresholded gate score uses, now as a set rather than a number). Deployment availability of a run =
  mean over user RSMs of their up fraction; the estimate is the mean over runs, s.e. from the per-run spread.
- Not modelled: PD (it can be passed as one more gate with its own T, but its semantics differ); the deployment's
  own request mix (every user RSM counts equally, as in the ILP objective).

## Code
- Engine: `rust/powder-mc/src/deployment.rs` (`mode: "deployment"` jobs; interval algebra), `SharedStreams` and
  `MetricsCollector::record_intervals` (exact cannot-commit intervals). The default mode is untouched: without
  shared streams every draw comes from the run generator in the original order (all 300+ engine tests pass).
- Python: `powder/faults/joint_mc.py` (`joint_availability`, chunked over threads, pooled s.e.; also reports the
  users' own availability, each gate's unavailability and tail, the overlap, and the independence product from the
  same runs).
- `scripts/joint_validate.py ROWS...`: re-scores the final deployments of existing pilot rows;
  `pilot_fleet_frontier.py --joint-runs N` attaches it to every validated deployment of a new run.
- Tests: `tests/test_joint_mc.py`.

## Verification
1. Analytic: deterministic clocks, union of an 8 s own outage with a 13 s post-lease gate tail overlapping 3 s -> 18 s
   down, exactly; a lease longer than the episode blocks nothing (lease strictly exceeded).
2. Sharing: two RSMs on one machine get identical availability in every run; a gate on the user's own machine (lease
   0) adds nothing; a gate on another machine in the same region shares the region outages, one in another region
   does not.
3. Marginal identity vs the independent engine (`validate` / `validate_gate`, disjoint seeds), real catalogue
   machines and scenario network: at 1x, 1M runs, RF3 user unavailability 2.80e-5 +- 4.1e-6 vs 3.29e-5 +- 4.4e-6, RF7
   gate tail 2.3e-8 +- 1.1e-8 vs 9.6e-9 +- 6.8e-9; at 30x, 200k runs, 2.456e-2 +- 2.8e-4 vs 2.481e-2 +- 2.8e-4 and
   8.0e-5 +- 1.4e-5 vs 5.6e-5 +- 1.1e-5 (all within 1.4 sigma).
4. Cost: ~20 us per RSM-run; a 52-RSM deployment takes ~3-5 min per 1M runs on 8 cores.

## Variance note
The 50 user RSMs of one run share region outages, so the per-run deployment mean is much more variable than 50
independent RSMs: per run, the joint estimator's effective sample is smaller than per-placement validation's at the
same run count. Gate tails (post-45 s) are rare-event quantities at 1x (~1e-8 of the horizon); use >= 1M runs.

## Results (pareto-gates rows, 1x, 1M joint runs per deployment, 34 deployments)
Per-deployment records: `outputs/figs/pareto-gates/{machines,ondemand}/joint/x1-rho{0,1}.json`.
- Users' own availability vs the rows' independent 1M-run validation (24 deployments): mean z = +0.14, |z| <= 2.03:
  the marginal identity holds deployment by deployment.
- Joint (mean over RSMs, with gates) vs the independence product from the same runs: +0.008 nines mean, 0 to +0.034.
  Two effects: meta and system sit on the same 7 machines in these rows, so their post-45 s tails coincide (the
  product counts them twice), and most of a gate's long outages overlap user outages (regional outages), e.g. 1.9e-8
  of a 2.4e-8 tail.
- Joint vs the rows' validated composite: +0.019 mean (-0.014 to +0.112); the joint CI covers the validated value at
  7/24. The users agree, so the gap is the gate tails: rare-event estimates (1e-9 to 1e-7 of the horizon, +-50-100%)
  from different seeds -- e.g. the ondemand rho0 gate placement (shared by 6 budgets) has 3.5e-8 validated vs 2.4e-9
  joint -- plus the double counting above.
- Believed (optimizer) minus joint: +0.049 nines mean, up to +0.261 (the low-budget RF3-heavy points).
- Conclusion at 1x: the gates cost at most a few hundredths of a nine; the product is conservative, not optimistic.

## All RSMs up at once (200k runs, 3 deployments, machines rho0)
| budget | mean over RSMs | all up (measured) | product prod a_i | sum 1 - sum u_i |
|---|---|---|---|---|
| $2.76/h (50 x RF3) | 4.324 | 2.916 | 2.626 | 2.625 |
| $11.11/h (RF5/RF7) | 6.020 | 4.685 | 4.323 | 4.323 |
| $15.71/h (50 x RF7) | 6.048 | 4.703 | 4.351 | 4.350 |
Correlated outages (shared regions/AZs and machines) overlap, so the measured all-up unavailability is 0.43-0.51 of
the sum; all-up is 1.3-1.4 nines below the mean (log10 50 = 1.7 if independent).
