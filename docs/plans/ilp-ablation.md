# Fleet ILP ablation: which pipeline stages matter

Status: APPROVED 2026-12-02 (user: hard cap $50; no local smoke, debug on the VM; knapsack fleets stay in every arm).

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
- [ ] stage 1 smoke
- [ ] stage A (1x)
- [ ] stage B (30x)
- [ ] cold timing
- [ ] summary table, figure, recommendation
