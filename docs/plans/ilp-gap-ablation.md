# Gurobi MIP-gap ablation: does solver tolerance change the true availability?

Status: DONE 2026-12-04 (results below). Approved 2026-12-04, revised. User: Gurobi everywhere (fleet knapsacks and budget grid too), 500k exact runs
per candidate instead of 100k (no re-scoring), a new Pareto curve, and test the other new options; no HiGHS-vs-Gurobi
check.

## Question
The fleet ILP solves to a relative MIP gap of 1e-5. The candidate scores it optimizes are Monte Carlo estimates with
~3% relative error each, so proving optimality to 1e-5 may buy nothing real. How does the **validated** (independent
seed) availability and cost of the chosen deployment change as the gap is loosened, and what solver time does it save?

## What theory already bounds (believed scores only)
The max-availability objective is summed unavailability U. A relative gap g guarantees U_incumbent <= U_opt / (1 - g),
so the believed loss is at most -log10(1 - g) nines: 0.0004 at 1e-3, 0.004 at 1e-2, 0.046 at 0.1, 0.155 at 0.3. The
tie-break (min cost under an unavailability cap) gets cost <= opt / (1 - g). The validated loss can be smaller (a
looser solve picks fewer noise-inflated columns) or larger; that is what this measures.

## Model and fixed inputs
The proposed simplified pipeline, `SIMPLE-TU-TB` (docs/plans/ilp-ablation.md): knapsack fleets, coverings +
randomized passes, centroid-table machine score, exact MC on every candidate, one Gurobi ILP, then the cost tie-break
(0.01 nines). 1x fault rates only; rho0 and rho1; budget fractions {0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0}; N = 50,
capacity 5; Gurobi 13.0.3, 120 s per solve, 8 threads. The gap applies to both the main and the tie-break solve.

## Revised runs (2026-12-04)
1. `G500K`: SIMPLE-TU-TB, Gurobi everywhere, `--exact-runs 500000`: the new Pareto curve (vs FULL and SIMPLE-TU-TB at
   100k from the ablation). It is also the gap study's g = 1e-5 reference.
2. `GAP@gap<g>`: the same pipeline at g in {1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3}; pools and MC scores are G500K's.
3. `TB0.005`, `TB0.001`: tie-break tolerance 0.005 / 0.001 nines instead of 0.01 (the tie-break misfired at 100k).
All at 1x, rho0 + rho1, 7 budgets, seeds 0-2, validation 500k runs per placement. 6 + 36 + 12 = 54 jobs; G500K first
(it fills the 500k cache), then the rest. Estimate ~3.3 h + ~1.5 h on a fresh c7i.8xlarge (~$7.5; study total ~$22).

## Original grid (100k pipeline; superseded by the revised runs)
- MIP gap g in {1e-5 (current, the reference), 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1}.
- Seeds {0, 1, 2}. Candidate pools and their exact MC scores are identical across gaps for a given (seed, price), so
  every difference is the solver's alone (paired design).
- 7 gaps x 3 seeds x 2 prices = 42 runs.

## Measurements
- Validated nines and $/h of the final deployment and of the pre-tie-break (max-availability) deployment
  (`--validate-variants`), 500k runs per placement on seeds disjoint from the optimizer's. Validation seeds are a
  function of the placement, so identical placements across gaps get identical validated scores.
- Per solve: Gurobi runtime, achieved gap, status (`times.gurobi_solves`); per run: total ILP seconds.
- Summary: per gap, mean and worst paired delta vs g = 1e-5 in validated nines, cost ratio, Gurobi seconds, and how
  often the chosen deployment is identical to the reference.

## Expected outcome, stated before running
At 1x the simplified pipeline's Gurobi time is already small (~12 s per 7 budgets, cold timing), so the study is
mainly about availability, not compute. I expect no validated change up to g = 1e-2 and a measurable loss only near
0.1-0.3.

## Commands (on the VM already up for SIMPLE-TU-TB; reuses its MC cache)
```
infra/cpu/cpu_vm.sh run "python scripts/ablation_sweep.py --arms GAP --mip-gaps 1e-5 1e-4 1e-3 1e-2 3e-2 0.1 0.3 \
  --scales 1 --seeds 0 1 2 --parallel 4"
python scripts/summarize_ilp_ablation.py --root outputs/ilp-ablation --reference GAP@gap1e-05 --tag=-gap  # after fetch
```
`GAP` = `--simple --validate-variants` (SIMPLE-TU-TB plus validation of the pre-tie-break deployment).

## Compute and cost
MC is cached from the SIMPLE-TU-TB run, so each job is candidate generation + two small ILPs + validation (~1.5-3k
CPU-s). Estimate ~1.5 h on the c7i.8xlarge, ~$2-3; the VM's 4 h backstop (07:18 UTC) covers it. Cap: within the
study's $50 (spent so far ~$13.5). I watch it and tear the VM down myself.

## Results (2026-12-04)

54/54 jobs on a c7i.8xlarge, 00:51-04:55 UTC; VM torn down and verified. Figure: `outputs/ilp-ablation/pareto-x1.png`.

**G500K (new Pareto curve) vs the full pipeline (100k):** mean +0.047 validated nines, worst per-config mean +0.044,
no point where >= 2 seeds lose >= 0.03, cost ratio 0.95 at equal nines -- the first arm that passes the ablation's
pre-registered rule. +0.23 nines at both 10% budgets. Optimism (believed - validated) +0.051 nines, down from +0.129
at 100k (as low as FULL's). Versus the 100k simplified pipeline (which also used HiGHS knapsacks, so solver and run
count change together): +0.03 mean, +0.08-0.10 at 10%. Cost per curve: 68-78k CPU-s cold (~36-40 min wall on 32
cores), about 5x the 100k pipeline; MC is all of it (Gurobi ~20 s per curve).

**MIP gap (vs G500K at 1e-5), 42 paired points each:**

| gap | mean d nines | worst d | pre-tie-break d | cost ratio | same final deployment | Gurobi s / curve |
|---|---|---|---|---|---|---|
| 1e-4 | +0.000 | +0.000 | +0.000 | 1.000 | 41/42 | 18.6 |
| 1e-3 | +0.000 | -0.001 | -0.000 | 1.000 | 40/42 | 18.4 |
| 1e-2 | +0.001 | -0.029 | -0.005 | 0.994 | 17/42 | 12.3 |
| 3e-2 | +0.002 | -0.032 | -0.004 | 0.991 | 11/42 | 9.7 |
| 0.1 | -0.005 | -0.098 | -0.015 | 0.989 | 6/42 | 5.5 |
| 0.3 | -0.164 | -0.435 | -0.084 | 0.674 | 3/42 | 3.3 |

Up to 3e-2 the validated availability is unchanged (deployments differ from 1e-2 on, but within MC noise); 0.1
starts to lose (pre-tie-break -0.015); 0.3 is clearly worse. No solve hit the 120 s limit. At 1x the gap cannot buy
meaningful time: Gurobi is ~20 s of a ~40 min curve.

**Tie-break tolerance (vs 0.01 nines):** 0.005 -> +0.008 nines at +7% $/h; 0.001 -> +0.013 nines at +16% $/h. The
0.01 tie-break itself (G500K final vs pre-tie-break) saves 14% $/h for -0.015 validated nines; at 100k it was 17% for
-0.019, with points losing >= 0.03 falling from 9 to 4 of 42 at 500k.

**Recommendation:** keep G500K as the pipeline (Gurobi everywhere, 500k runs); the gap can stay at 1e-5 (or 1e-3,
identical results); the tie-break tolerance is a cost/availability dial, 0.01 remains a reasonable default.
