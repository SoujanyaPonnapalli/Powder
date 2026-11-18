# Up-to-date cost vs availability Pareto frontiers anchored on the baselines

Status: **approved (2026-11-18)**. Branch `pareto-frontier` (off `main` at 40b86b0), worktree
`../Powder-pareto`. Nothing below has been run yet.

## Goal

Cost vs availability frontiers, made with the current pipeline (Ford's planned cadence, `canonical-central-az-aware@v3`,
re-selection scoring + independent validation), for:

- fault rates **1x and 30x**
- **independent prices (rho0)** and **reliability-ranked prices (rho1)** ("uncorrelated" / "correlated" cost)
- two cost models: **machines only** (no network cost), and **machines + replication traffic** at 1 Mibit/s per partition

That is 8 configurations: 2 fault scales x 2 price models x 2 cost models.

Construction, per configuration:

1. **Baselines:** the two fixed-RF baselines at RF 3, 5 and 7 (6 points):
   - *price-blind*: region-balanced, random machine order
   - *cheapest-first*: region-balanced, cheapest machines first (`experiment_sizing.baseline`)
2. **Max-availability ILP point per baseline b:** maximize availability with budget = cost(b).
3. **Min-cost ILP point per baseline b:** minimize cost subject to availability >= availability(b).
4. **Pareto curve:** the non-dominated envelope of the 12 ILP points, with the 6 baselines drawn next to it. Arrows go
   from each baseline to its two ILP points: one up (same cost, more availability), one left (same availability, less cost).

## Fixed inputs (unchanged from the current pipeline)

| Input | Value |
|---|---|
| Catalogue | `machines-od1000-spot1000-seed0-az` (2,000 machines, 720 h horizon) |
| Scenario | `canonical-central-az-aware@v3` (Ford planned cadence; region/AZ outages on, not scaled by the fault multiplier) |
| Deployment | 50 RSMs, capacity 5 replicas per machine; Raft with election Exp(0.2/s); node replacement after 600 s |
| Candidate generation | fleet knapsacks + packing + 16-centroid table (`docs/plans/ilp-fleet-sampling.md`) |
| ILP | main ILP + consolidation columns + lattice ascent + 0.01-nine cost tie-break; Gurobi 120 s limit per solve, 15 rounds |
| Scoring | re-selection batches (`--min-batches 3`): exact MC runs per batch are `max(20k, 100k/sqrt(scale))`, i.e. 100k at 1x and 20k at 30x |

These are the settings of the 2026-11-17 sensitivity run.

**Reported availability** of every plotted point, baselines included, comes from **independent validation** on seeds
disjoint from all optimizer batches: 1M runs per unique placement at 1x and 200k at 30x. 30x runs carry about 30x more
fault events, so 200k runs give a comparable relative s.e. at a fifth of the cost. Believed (optimizer) values are stored
next to them.

**Network cost:**
- Each RSM leader sends **1 Mibit/s = 131,072 B/s = 1.31072e-4 decimal GB/s** to each follower. This is the existing
  `--write-gb-per-s` convention: per follower, uniform leader.
- Prices: `price-transfer/aws-us@2026-10-21`. Same-AZ traffic is free; inter-AZ and inter-region traffic is billed.
- The ILP budgets, the baselines' costs and the min-cost objective all use total $/h (machines + replication).
- Magnitude from the existing 1x rho1 baselines: +$0.87/h (RF 3), +$1.74/h (RF 5), +$2.63/h (RF 7), against $2.65-30/h of
  machines. If you meant 1 MiB/s, these become 8x larger: +$7-21/h.

## Algorithm details

The base is the existing `scripts/pilot_fleet_frontier.py`. All new behavior is opt-in through flags, so default runs
reproduce the committed results.

**Budgets.**
- The ILP runs at each of the **6 baseline costs**. `--baseline-budgets` generalizes today's `--cheapest-budgets`.
- It also runs at a coarse search grid of fractions {0.1, 0.15, 0.2, 0.3, 0.5} of the random-menu ILP's unrestricted
  cost. The grid serves only the min-cost search.
- A grid budget within 10% of a baseline budget is dropped. That leaves about 9-11 max-availability solves per
  configuration.
- Each solve keeps its candidate pool in memory for step 3.

**Max-availability point** = the ILP row at budget cost(b). This is exactly today's pipeline at that budget, including:
- *carry-forward*: if a cheaper budget found a better deployment, it is reported instead
- *cost tie-break*: the cheapest deployment within 0.01 nines of the best

So the point's cost can be below cost(b).

**Min-cost point**, for baseline b with validated availability A_b:
1. Target: summed RSM unavailability <= 50 x (1 - A_b).
2. Find B_hi, the cheapest solved budget whose ILP deployment meets the target, and B_lo, the next solved budget below it.
   B_hi always exists: cost(b) is itself a solved budget, and b's placements are columns in every pool. If b's believed
   score is below its validated score, B_hi can still miss; then the point is recorded as infeasible, not dropped.
3. Run `cost_tiebreak` with an absolute cap. The ILP minimizes total $/h subject to that cap and budget <= B_hi.
   - Candidates: pool(B_hi) ∪ pool(B_lo) ∪ the chosen placements of every budget <= B_hi.
   - Warm start: B_hi's deployment, which is feasible.
   - Unscored placements enter at 1.5x their estimated unavailability. Picks get exact batches, and the ILP re-solves
     until every pick is exact and within the cap.
   - Code change: `cost_tiebreak` takes an optional `cap_ppm` instead of "tolerance relative to the best".
4. Validate as above. Validation can land slightly below A_b, because the constraint uses believed scores. It is reported
   as measured, with its s.e.

**Outputs.** Rows `outputs/figs/pareto/{machines,network}/rows/x{1,30}-rho{0,1}.json` with:
- the existing fields
- `baselines[*].validated`
- `anchored[b] = {max_availability: row, min_cost: row, target, b_hi, b_lo}`

## Figures

- `outputs/figs/pareto/pareto-machines.{svg,png}` and `pareto-network.{svg,png}`. Each is a 2x2 grid: rows 1x / 30x,
  columns rho0 / rho1.
- In each panel:
  - x: $/h; y: validated nines with 95% CI whiskers
  - baselines: hollow markers, blind and cheapest-first in different shapes, labelled RF 3/5/7
  - ILP points: filled markers, "max-avail @ cost(b)" and "min-cost @ A(b)", each joined to its baseline by a thin arrow
  - ILP Pareto envelope: a step line
- Search-grid points are stored but not drawn.
- Renderer: `python scripts/figs/render.py pareto outputs/figs/pareto/{machines,network}` (shared figure style; reads
  only the row JSON). It also writes a `pareto-<mode>.md` table: baseline vs both ILP points, with cost savings.

## Compute

- **VM:** one `c7i.8xlarge` (32 vCPU, 64 GB, ~$1.43/h on demand) in us-west-2 via `infra/cpu/cpu_vm.sh` with
  `POWDER_CPU_HANDLE=pareto`. That handle gets its own state file and tags, so it does not touch other runs.
- **Driver** (new `infra/cpu/pareto.sh`, run on the VM): two concurrent invocations sharing one MC cache directory. The
  cache merges on save, and availability does not depend on price or cost model.
  ```
  pilot_fleet_frontier.py --scales 1 30 --prices rho0 rho1 \
    --budget-fractions 0.1 0.15 0.2 0.3 0.5 --baseline-budgets --skip-near 0.1 --min-cost-anchors \
    --min-batches 3 --rounds 15 --validate-runs 1000000 --validate-runs-scaled --validate-baselines \
    --workers 4 --mc-threads 8 --gurobi-threads 8 \
    --output outputs/figs/pareto/machines --cache-dir outputs/figs/pareto/cache
  # second invocation, same flags plus:  --write-gb-per-s 1.31072e-4  --output outputs/figs/pareto/network
  ```
- **Time estimate:**
  - 1x configurations: about 30-45 min each. The 2026-11-17 x1-rho1 run took 25 min for 12 budgets.
  - 30x configurations dominate. On 8 cores the earlier v2 run took 55-63 min for 7 budgets. Re-selection batches roughly
    double that, and about 10 budgets plus 6 min-cost solves add more. Gurobi often hits its limit at 30x.
  - Expected wall time on the VM: **3-4 h**, about **$5-7**.
- **Limits:**
  - Backstop self-termination after **330 min** (`POWDER_CPU_MAX_MIN=330`).
  - Rows are written per configuration and fetched every ~30 min while it runs.
  - If a 30x configuration has not finished by 4.5 h, I stop, fetch what finished, and report, rather than extend.
  - Hard cap: **$10** of compute.
- **Teardown:** `cpu_vm.sh down` then `status`, which must list nothing. Never left running unattended.

## Stages (each waits for the previous one)

1. **Code + tests (local, no cloud):**
   - flags `--baseline-budgets`, `--skip-near`, `--min-cost-anchors`, `--validate-baselines`, `--validate-runs-scaled`
   - `cost_tiebreak(cap_ppm=...)`
   - B_hi/B_lo selection as a pure function
   - `render.py pareto`
   - Unit tests: anchor selection, the absolute-cap path, and that the renderer round-trips a synthetic row. Existing
     tests stay green.
2. **Local smoke (8 local cores, < 10 min):** `--scales 1 --prices rho0 --num-rsms 10 --budget-fractions 0.3
   --baseline-budgets --min-cost-anchors --rounds 3 --validate-runs 20000`. Then the same with `--write-gb-per-s`. Check:
   - every anchored point exists
   - min-cost cost <= baseline cost
   - max-availability cost <= baseline cost
3. **VM run** as above. Then fetch, tear down, verify teardown.
4. **Render + commit:** figures, rows, logs (commit hash, wall time) and a results section in this plan.

## Checklist

- [x] 1 code + tests (`tests/test_pareto_anchors.py`)
- [x] 2 local smoke (machines-only and network; 10 RSMs, 2-3 min each)
- [ ] 3 32-vCPU VM run (8 configurations), fetched, VM torn down and verified
- [ ] 4 figures + results written up

## Decisions (user, 2026-11-18)

- **Network rate:** 1 Mibit/s per follower (1.31072e-4 GB/s). **Network figure:** all four (scale x price) panels.
- **Plotted points:** 6 baselines + 12 anchored ILP points per panel. Search-grid points are not drawn (no `--show-grid`).
- **Sampling identical to the sensitivity run** (user requirement): fleet/centroid-table candidate menus, plain-MC
  re-selection batches (`--min-batches 3`, `max(20k, 100k/sqrt(m))` runs per batch, `is_beta=1`), `--rounds 15`,
  0.01-nine tie-break. Nothing newer supersedes it: importance sampling broke at 30x in the 2026-11-13 scoring benchmark,
  and `paired_mc` (uncommitted, TiDB PD replacement races) is not a frontier scorer.
- **Only deviation** (reporting, not selection): validation runs scale like the batches, 1M at 1x and 200k at 30x.
  Grid-only points are not validated.

## Implementation notes (2026-11-18)

- **Min-cost search never goes above the baseline's cost.** The smoke run found one case (network, 1x rho1, RF3
  cheapest-first) where the baseline's single-batch believed score was below its validated score, so no budget at or
  below its cost met the target. The search had moved to a higher budget and returned a point costing more than the
  baseline. Such a point now falls back to the max-availability deployment at the baseline's cost, with
  `target_met: false`; the table marks it `*`.
- Validation now reports the s.e. of the deployment mean (pooled over chunks and placements) and `nines_ci95`. The
  renderer draws these as whiskers.
