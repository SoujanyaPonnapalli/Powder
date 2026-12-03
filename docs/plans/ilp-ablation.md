# Fleet ILP ablation: which pipeline stages matter

Status: DONE at 1x (2026-12-03). User: hard cap $50; no local smoke, debug on the VM; knapsack fleets stay in every
arm; then (2026-12-03) only 1x matters, 30x stopped after seeds 0-1 (partial rows kept locally, not committed).

## Question
The fleet ILP (`scripts/pilot_fleet_frontier.py`, `docs/plans/ilp-fleet-sampling.md`) stacks about ten stages.
Which of them improve the *independently validated* availability or cost of the chosen deployment, and by how much
per CPU-second? The aim is a much simpler algorithm that keeps the frontier.

## What existing results already say (no new runs)
From `outputs/pilot-ilp-rate-scale/lattice-tiebreak/rows/` (1x and 30x, rho0 and rho1, 10 budgets each):
- Lattice ascent over the main ILP: within +-0.01 nines at 34 of 40 points; +0.16 at 30x rho1 20%, +0.03 at 30x
  rho0 26%/30x rho1 26% (the plan doc also reports +0.27 at 1x rho1 10% from an earlier run).
- Cost tie-break: moves nines by <= 0.01 by construction; its cost saving is not summarized yet.
- Compute is dominated by the Gurobi main ILP at 30x (390-1,116 s per hard budget), not by MC.
These are believed (optimizer-seed) scores, not independent ones, so they cannot settle the question alone.

## Model and fixed inputs (unchanged from the current pipeline)
Catalogue `machines-od1000-spot1000-seed0-az`, scenario `canonical-central-az-aware@v3`, N = 50 RSMs, capacity
5 slots, R = 0 (machine cost only), Raft election Exp(0.2/s), node replacement after 600 s, region/AZ outages on.
Fault scales {1x, 30x}; prices {rho0, rho1}; budget fractions {0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0} of the
random-menu ILP's unrestricted cost. Gurobi 13.0.3, 120 s per solve, MIP gap 1e-5. `--min-batches 1`.

## Arms (each a set of flags on the same script)
| arm | removes | how |
|---|---|---|
| FULL | nothing | current defaults |
| NO-TB | cost tie-break | free: FULL's pre-tie-break deployment (`max_availability`) |
| NO-LAT-TB | lattice ascent + tie-break | free: FULL's `main_ilp` deployment |
| NO-CONS | consolidation columns | `--no-consolidate` (exists) |
| NO-LOOP | ILP <-> exact-MC re-solve loop | `--rounds 1`: one ILP on table scores |
| NO-IMPROVE | same-AZ swap ascent on the table | new `--no-improve` |
| NO-RAND | randomized packing passes | new `--no-random-passes` (coverings only) |
| ONE-FLEET | fleet diversity (sizes x repeats) | new `--single-fleet`: one min-u fleet per budget, at size ceil(5N/cap) clamped to [k_min, k_max] |
| SIMPLE | table, clusters, swaps, loop, consolidation, lattice, tie-break | new `--simple`: knapsack fleets + covering + randomized passes, exact MC on every candidate, one ILP solve |
| OLD | fleets altogether | free: the random-menu ILP rows every run already computes |

| SIMPLE-TU | as SIMPLE, but with the centroid-table machine score u | `--simple` (isolates the u definition) |

SIMPLE's machine score is the machine's own expected down fraction, u_m = (lambda_t x mean recovery + lambda_p x
600 s) / 3600 (`--u-score downtime`), so it needs no clusters and no MC; SIMPLE-TU keeps the table-based u.
SIMPLE is the candidate replacement algorithm; the leave-one-out arms say what SIMPLE loses if it falls short.

## Seeds
Candidate-generation seed in {0, 1, 2} (new `--seed`, offsets the packing and consolidation RNGs; k-means and
fleets are deterministic). Differences between arms are paired by (scale, price, budget, seed).

## Scoring the outcome
- **Validated nines**: every final deployment (and FULL's NO-TB and NO-LAT-TB deployments, and OLD's) is re-scored by
  `validate` on seeds disjoint from every optimizer batch, 5x exact runs per placement (500k at 1x, 100k at 30x).
  Expected deployment-level s.e. about 0.003-0.005 nines.
- **Optimism**: believed minus validated nines per arm (more candidates and more re-solves may pick more lucky
  draws).
- **Private exact scores** (`--private-exact`): with a shared cache, the old code treated every cached placement
  as exactly scored, so one arm would silently use another arm's MC. Now a cached value only replaces re-running
  the identical seeded batch once *this* run asks for it.
- **Compute**: CPU-seconds per configuration (`cpu_s`), Gurobi seconds, number of exact-MC placements and table
  entries requested. Caches are shared across arms (scores are a deterministic function of placement and seed),
  so wall time is not comparable; the request counts are, and a final cold timing of FULL vs SIMPLE (one seed,
  fresh caches) gives comparable CPU time.

## Decision rule (stated before running)
A stage is **instrumental** if removing it lowers validated nines by >= 0.03 at some budget in >= 2 of 3 seeds, or
the mean over budgets by >= 0.01, or raises cost by >= 3% where nines are equal within 0.01. Otherwise it is a
candidate to drop. SIMPLE is accepted if it meets the same bar against FULL at every (scale, price).

## Code changes (one branch, `ilp-ablation`, off local main)
`scripts/pilot_fleet_frontier.py`: `--seed`, `--no-improve`, `--no-random-passes`, `--single-fleet`, `--simple`,
and validation of the NO-TB / NO-LAT-TB / OLD deployments when `--validate-runs` > 0. Defaults reproduce today's output
exactly (checked by a 1x rho0 single-budget run against the cached row). New driver `scripts/ablation_sweep.py`
runs the arm x seed x config grid, 4 runs at a time with 8 Gurobi / 8 MC threads each, writes
`outputs/ilp-ablation/<arm>/s<seed>/rows/*.json`, and a summary table + figure (`render_ilp_ablation.py`).
The uncommitted `--mip-gap noise` work in the working tree is kept as is (default off).

## Stages
1. **Smoke on the VM** (`--smoke`): 1x rho0, budgets {0.2, 1.0}, seed 0, every arm, 20k validation runs.
2. **VM stage A:** 1x, both prices, all arms, 3 seeds. 2 x 7 x 3 = 42 runs, est. ~1.5-2 h wall.
3. **VM stage B:** 30x, both prices, all arms, 3 seeds. 42 runs, est. ~6-8 h wall (Gurobi-bound). I report stage A
   first; if stage A already shows a component is useless at 1x, it still runs at 30x (30x is where the extras
   showed gains).
4. **Cold timing:** FULL vs SIMPLE, seed 0, all four configs, fresh caches, sequential. ~2 h.

## VM and cost limits
`infra/cpu/cpu_vm.sh`, c7i.8xlarge (32 vCPU, 64 GB, ~$1.4/h), `POWDER_CPU_HANDLE=ilp-ablation`,
`POWDER_CPU_MAX_MIN=720` backstop per launch. Expected total ~12-14 h, ~$20; hard cap $50 (I stop and report if the
projection exceeds it). I start it, watch it, and run `down` + `status` myself at the end of each sitting; it never
runs unattended overnight.

## Commands (after approval)
```
POWDER_CPU_HANDLE=ilp-ablation POWDER_CPU_MAX_MIN=720 infra/cpu/cpu_vm.sh up && infra/cpu/cpu_vm.sh setup
infra/cpu/cpu_vm.sh run "python scripts/ablation_sweep.py --smoke"                                 # stage 1
infra/cpu/cpu_vm.sh run "python scripts/ablation_sweep.py --scales 1 --seeds 0 1 2 --parallel 4"   # stage A
infra/cpu/cpu_vm.sh run "python scripts/ablation_sweep.py --scales 30 --seeds 0 1 2 --parallel 4"  # stage B
infra/cpu/cpu_vm.sh run "python scripts/ablation_sweep.py --cold --arms FULL SIMPLE --seeds 0"     # stage 4
infra/cpu/cpu_vm.sh fetch outputs/ilp-ablation && infra/cpu/cpu_vm.sh down && infra/cpu/cpu_vm.sh status
```

## Checklist
- [x] plan approved (2026-12-02)
- [x] flags + driver + summary + tests (`scripts/ablation_sweep.py`, `scripts/summarize_ilp_ablation.py`)
- [x] stage 1 smoke (VM)
- [x] stage A (1x): 48/48 jobs, 1 h 48 min
- [~] stage B (30x): stopped by the user after seeds 0-1 (only 1x matters)
- [x] cold timing (1x, FULL vs SIMPLE-TU, seed 0)
- [x] summary (`outputs/ilp-ablation/summary-x1.md`, `points-x1.csv`); recommendation below
- [x] SIMPLE-TU + cost tie-break as one arm (`SIMPLE-TU-TB`, 2026-12-03, see below)

## Results at 1x (2026-12-03)

VM c7i.8xlarge 17:45-02:27 UTC (~8.7 h, ~$12.5), torn down and verified. 3 seeds x 2 prices x 7 budgets = 42 paired
points per arm. Validation s.e. median 0.006 nines; FULL's own seed-to-seed range per point is median 0.027, max
0.091 nines, so single-seed differences below ~0.05 are noise.

| arm | mean d nines | points where >= 2 seeds drop >= 0.03 | cost ratio at equal nines | rule verdict | reading |
|---|---|---|---|---|---|
| NO-TB | +0.020 | 0 | 1.12 | instrumental (cost) | the tie-break buys 5-33% $/h for 0.01-0.05 nines: keep |
| NO-LAT-TB | +0.015 | 0 | 1.13 | instrumental (cost, i.e. the tie-break) | vs NO-TB lattice ascent changes nothing: drop |
| NO-CONS | +0.009 | 1 (rho0 10%, -0.04 all seeds) | 1.01 | instrumental | small; moot without table estimates |
| NO-LOOP | +0.001 | 1 (rho1 20%) | 1.02 | instrumental | marginal, 6x less CPU |
| NO-IMPROVE | +0.005 | 2 | 1.03 | instrumental | marginal |
| NO-RAND | -0.033 | 4 | 1.09 | instrumental | keep randomized passes |
| ONE-FLEET | -0.050 | 7 | 1.17 | instrumental | keep fleet diversity |
| OLD | -0.207 | 12 (+6 infeasible) | 1.47 | instrumental | keep fleets |
| SIMPLE | -0.035 | 5 | 1.12 | instrumental | the cheap downtime u is too crude |
| **SIMPLE-TU** | **+0.037** | **0** | 1.10 | instrumental (cost only) | best availability; lacks the tie-break |

SIMPLE-TU (knapsack fleets, coverings + randomized passes, centroid-table machine score u, exact MC on every
candidate, one ILP) never loses >= 0.03 nines at any point and gains +0.15-0.17 at the 10% budgets (all seeds, both
prices). Its only failed criterion is cost (+10%), the same size as removing the tie-break alone (NO-TB +12%).
Inference, not yet measured: SIMPLE-TU + tie-break would pass. Optimism (believed - validated) is +0.12 nines for
SIMPLE-TU vs +0.05 for FULL (more candidates scored, more selection on noise); validated numbers already include it.

Cold timing (fresh caches, 32 threads, 7 budgets): FULL 3.7-5.3k CPU-s, 230-290 s wall (+0.6k setup);
SIMPLE-TU 12.5-14.0k CPU-s, 420-470 s wall (+0.3k setup) -- 2.7-3.3x the CPU, about 60-70 s wall per budget.
Exact MC on ~2,200 candidates per budget is the whole cost (Gurobi 12 s total).

Partial 30x (seeds 0-1, not part of the verdict): same ordering; SIMPLE-TU +0.044 mean, never below -0.01.

**Recommended simplified pipeline:** fleets (knapsack, sizes x repeats) -> coverings + randomized packing passes
(u from the 16-cluster centroid table) -> exact MC on every candidate -> one Gurobi ILP -> one cost tie-break solve.
Dropped: centroid-table placement estimates, swap ascent, ILP <-> MC loop, consolidation columns, lattice ascent.


### SIMPLE-TU-TB (the proposed pipeline as one arm, 2026-12-03)

6 jobs on a fresh VM (03:18-03:59 UTC). Check: all 42 pre-tie-break deployments are identical to SIMPLE-TU's
(deterministic MC seeds). Versus FULL: mean +0.019 nines, worst per-config mean +0.015, cost ratio 0.95 at equal
nines (cheaper), +0.13/+0.15 nines at the 10% budgets. It still trips the strict rule at one point: rho1 30%
(seeds 0/1 at -0.043/-0.050, mean -0.026, at 3-10% higher cost); rho0 20% has a -0.081 seed (mean -0.040). SIMPLE-TU
alone had no such point, so the losses come from the tie-break giving up its 0.01 believed nines on scores that
are optimistic by ~0.13 nines (selection on MC noise): the trade can cost more in validated nines than it allows.
