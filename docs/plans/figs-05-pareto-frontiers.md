# Up-to-date cost vs availability Pareto frontiers anchored on the baselines

Status: **run 2026-11-18; 7 of 8 configurations done** (network 30x rho0 unfinished at the 4.5 h limit). Branch `pareto-frontier` (off `main` at 40b86b0), worktree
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
- [x] 3 32-vCPU VM run: 7/8 configurations; stopped at the 4.5 h limit; fetched (rows, logs, warm MC caches); VM torn down and verified
- [x] 4 figures + results written up
- [ ] network 30x rho0 (rerun alone with the committed caches: `--scales 30 --prices rho0 --write-gb-per-s 1.31072e-4`)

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

## Results (2026-11-18, `outputs/figs/pareto/`)

**Run.**
- Commit `b46ecb5` on a c7i.8xlarge, 8 configurations concurrently, from 09:03 to 13:36 UTC.
- The first launch (`6253daa`) crashed after 6 min: a wrong field name in the new validation s.e. Its logs are in
  `failed-1/`.
- Per-configuration wall time: 1x 53-88 min; 30x 3.4-4.4 h. Concurrency slowed everything down. So did baseline
  validation, which repeats identical placements across price models and cost models.
- Network 30x rho0 did not finish by the 4.5 h limit (5 of 6 min-cost anchors done), so the VM was stopped as planned.
  Its panel reads "not finished". The warm MC caches are committed, so it can be rerun alone.
- VM total: about 5.1 h, about $7.3. Teardown verified: no instance or VPC tagged `pareto`.

**Outputs.** `pareto-{machines,network}.{png,svg}`, with tables in `pareto-{machines,network}.md`. All values are
validated nines (1M runs per placement at 1x, 200k at 30x).

**Same cost, more availability (max-availability ILP at the baseline's cost):**
- At the price-blind baselines' costs, the ILP reaches the frontier's plateau: about 6.0 nines at 1x (vs 4.9 / 5.93 / 6.03
  for RF 3 / 5 / 7) and about 4.5 nines at 30x (vs 1.96 / 3.81 / 4.50). It also usually costs less than the budget:
  the tie-break stops buying once availability saturates.
- At the cheapest-first baselines' costs the gains are smaller at 1x: +0.1-0.3 nines. At 30x they are large: RF5
  2.43 -> 3.29-3.51 nines, RF7 3.75 -> 4.36-4.42 nines.

**Same availability, lower cost (min-cost ILP at the baseline's availability):**

| Baseline | Saving |
|---|---|
| Price-blind | 47-76% |
| Cheapest-first RF5 | 1-39% (16-39% except network 1x rho1, 1%) |
| Cheapest-first RF7 | 0-56% |
| Cheapest-first RF3 | 3-5% (already near the cheapest possible deployment) |

- Network cost: 1 Mibit/s adds $0.9 / $1.7 / $2.6 per hour per RF 3 / 5 / 7 deployment. Savings change little;
  replication-aware placements keep followers in the same region where they can.

**Caveats.**
- **Min-cost points often land just under their target.** 13 of 42 have a 95% CI entirely below the baseline's
  validated availability:
  - most by 0.01-0.1 nines, typically against the near-saturated RF7 price-blind target;
  - three by more: 1x RF5 price-blind 5.93 -> 5.77 (machines rho1) and 5.72 (network rho0); 1x RF7 cheapest-first
    5.84 -> 5.56 (network rho0).

  The constraint uses the optimizer's 3-batch scores. Minimizing cost under that constraint picks placements whose
  scores are optimistic (the same winner's-curse effect as on the max-availability side), so a margin or an
  upper-confidence-bound constraint would be needed to guarantee the target.
- **17 of 42 min-cost points are the B_hi budget's deployment itself.** The ILP over the bracketing pools found nothing
  cheaper that was verified. Example: 30x rho0 RF7 cheapest-first ($7.81, 0% saving, but 4.38 vs 3.93 nines). A
  denser budget grid near such targets would tighten them.
- One max-availability point is marginally below its baseline: 1x rho1 RF5 cheapest-first, 5.61 vs 5.62 nines, at
  $4.50 vs $5.17. The tie-break traded 0.01 nines for cost.

## Follow-up A: on-demand-only frontier, cluster cost only (`--tier` done 2026-11-18; run folded into Follow-up C)

**Question.** What does the frontier look like without spot instances? Spot machines are 69-99% of every current
solution. They cost about 40% of their on-demand twins, and their interruptions dominate permanent failures.

**Change (code only).**
- New flag `--tier ondemand` in `pilot_fleet_frontier.py`. It filters the catalogue to its 1,000 on-demand machines
  (`tier == "ondemand"`) before anything else runs: baselines, random-menu ILP, clusters, fleets, ILP.
- Rows record the tier. The default (all 2,000 machines) is unchanged.
- Test: the filter keeps only on-demand ids.
- Local smoke: 10 RSMs, as in stage 2.

**Run.**
- 4 configurations: 1x / 30x x rho0 / rho1, machines only (no `--write-gb-per-s`).
- All other flags are identical to the machines run (same sampling, anchors and validation):
  ```
  pilot_fleet_frontier.py --tier ondemand --scales 1 30 --prices rho0 rho1 \
    --budget-fractions 0.1 0.15 0.2 0.3 0.5 --baseline-budgets --skip-near 0.1 --min-cost-anchors \
    --min-batches 3 --rounds 15 --validate-runs 1000000 --validate-runs-scaled --validate-baselines \
    --workers 4 --mc-threads 8 --gurobi-threads 8 \
    --output outputs/figs/pareto/ondemand --cache-dir outputs/figs/pareto/cache
  ```
- The shared exact cache is keyed by machine ids, so on-demand placements already scored are reused.
- Optional on the same VM: the missing network 30x rho0 configuration (Follow-up B).
- The min-cost constraint stays as is (believed scores), so the points compare directly with the spot-inclusive
  frontier. The known shortfall is reported, not fixed here.

**Compute.**
- One c7i.8xlarge (32 vCPU, ~$1.43/h).
- 4 configurations instead of 8, so less contention. The 30x configurations dominate: 3.4-4.4 h each under 8-way
  sharing, an estimated 2-3 h here.
- Backstop: self-termination after 270 min. Stop at 4 h of run time.
- Hard cap: $7 for A alone, $9 with B.
- Teardown verified as before.

**Output.** `outputs/figs/pareto/pareto-ondemand.{png,svg,md}`, the same 2x2 layout.

## Follow-up C: TiDB metadata gates optimized by the ILP (code done 2026-11-18; not run)

**Decisions (user, 2026-11-18).**
- Model both the schema metadata and the system tables.
- Their replicas are placed by the ILP like every other replica.
- Regenerate every curve with them: machines-only, network (including the missing 30x rho0), and the new
  on-demand-only curve.
- Code changes only for now; nothing is run.

**Model: two shared "gate" RSMs.**
- **G1, schema metadata** (the `m` key range). TiDB must reload schema within the 45 s DDL lease, otherwise writes
  fail with 8027. Only the post-threshold tail counts: sum over outage episodes of max(d - 45 s, 0)
  (`episode_threshold_seconds`, Phase 1 of `tidb-write-availability-dependencies.md`).
- **G2, system tables** (`mysql.*`).
  - All system-table Regions are pinned by one label-constraint placement rule to exactly the chosen stores, as the
    exec #7 `machine_class=system` rule does. They therefore share one replica set and fail together, so one RSM
    models all of them. The model only needs at least one of them to be on the write path, not which one.
  - Evidence that one is: at G3, cluster-wide 8027 errors appeared when `tidb_mdl_info` / `tidb_background_subtask`
    lost voters.
  - 8027 is the lease error, so G2 also uses T = 45 s. Configurable: `--gate system:0` counts every second.
- **Reported availability** = (mean user-RSM availability) x (1 - tail(G1)/H) x (1 - tail(G2)/H), assuming
  independence.
- **Validated s.e.:** delta method over the user and gate estimates. Gate s.e. comes from >= 16 independent chunks,
  because the engine reports only the mean tail.

**Optimization.**
- `solve_unique_cost_gurobi(gates=...)` adds one binary per gate candidate, with exactly one chosen per gate.
- Gate machines are billed, but gate replicas take **no** partition slots: metadata Regions are tiny (MBs) next
  to a user partition (`gate_uses_capacity=True` opts in). Smoke finding: with slots, the cheapest-first RF3 fleet
  (every slot full) could not host gates within its own budget.
- Gate unavailability enters the summed unavailability `num_rsms` times. For availabilities near 1,
  mean x prod(gates) ~= 1 - mean unavailability - sum of gate unavailability, so the objective stays linear and is
  the composite.
- The min-cost cap and the cost tie-break cap use the same composite.
- **Gate candidates:**
  - the best `--gate-candidates` (300) placements of the budget's pool, by thresholded exact score where known and
    the centroid-table estimate otherwise;
  - the table estimate is plain availability, so it never overstates a gate;
  - any RF in {3, 5, 7}, which the ILP chooses (PingCAP's example uses 5 for metadata);
  - selected gate placements get the same three-batch exact MC (thresholded, cached per T) before a solution counts.
- Gate choices stay open in the lattice ascent, the cost tie-break and the min-cost anchors.
- **Baselines** place their gates by their own policy: the baseline's first two placements, as PD would place them.
- **Network curves** bill gate machines, not gate traffic, which is negligible for metadata.
- The random-menu ILP reference rows are user-only (`gates_not_modeled`). They are not plotted.

**Code.**

| Where | What |
|---|---|
| `powder/faults/gurobi_ilp.py` | `gates`, `gate_weight`, `gate_warm_start`; `PlacementSolution.gate_selected` |
| `powder/faults/mc_scoring.py` | `node_config_batch_sampler(episode_threshold_seconds=)` |
| `scripts/pilot_fleet_frontier.py` | `--gate NAME:T[:RFS]`, `--gate-candidates`, `--tier`, `Exact(threshold_s=)`, `validate_gate`, `compose_validated`; gate-aware solve loop, lattice ascent, tie-break, anchors and summaries |
| `scripts/figs/render.py` | footnote states the composite |
| `tests/test_gate_rsms.py` | 9 tests, including one with the real engine |

**Run plan (needs approval and authorization of paid VMs).**
- Two c7i.8xlarge VMs, handles `pareto-gates-a` and `pareto-gates-b`, each running `infra/cpu/pareto_gates.sh A|B`.
- 12 configurations in total, three 30x configurations per VM:

| VM | Configurations |
|---|---|
| A | machines-only 1x/30x x rho0/rho1; network 30x rho0 |
| B | network 1x rho0/rho1; network 30x rho1; on-demand 1x/30x x rho0/rho1 |

- Seed `outputs/figs/pareto-gates/cache` with the committed `outputs/figs/pareto/cache`; user-RSM scores carry over
  (same engine and seeds).
- Estimate: 3.5-4.5 h per VM, about $12-13 in total.
- Limits:
  - backstop self-termination after 330 min;
  - stop at 5 h of run time and report whatever finished;
  - hard cap $16;
  - fetch every 20 min;
  - teardown verified for both handles.
- Local smoke (2026-11-18, passed): 10 RSMs, both gates, `--rounds 3`, 20k validation; machines-only x1 rho0
  (2 min) and on-demand x1 rho1 (2 min). All anchored points were present, composite = user x gates, ILP points cost
  <= their baselines, the on-demand rows have no spot ids, and both figures rendered. The ILP gives the gates RF7
  placements on machines it already pays for (tail beyond 45 s about 9+ nines at 1x). Gates lower weak baselines:
  cheapest-first RF3 drops from 3.83 to 3.43 validated nines.
- Outputs:
  - `outputs/figs/pareto-gates/pareto-{machines,network,ondemand}.{png,svg,md}`
  - the user-only curves stay in `outputs/figs/pareto/` for comparison

### Run X1 (user request 2026-11-18): 1x, no network pricing, with and without spot

- `infra/cpu/pareto_gates.sh X1` on one c7i.8xlarge (handle `pareto-x1`): machines-only x1 rho0/rho1 (all machines)
  and on-demand-only x1 rho0/rho1, both gates, the same flags as above.
- MC cache seeded from `outputs/figs/pareto/cache` (`exact-x1-b3-is1.json`, `table-x1.json`).
- Limits: estimate 1-1.5 h; backstop 150 min; stop at 2.5 h; cap $4; teardown verified.

#### Results X1 (2026-11-18, `outputs/figs/pareto-gates/`)

**Run.**
- Commit `ed3b169` on a c7i.8xlarge, 23:17-23:46 UTC (all machines 22 min, on-demand 29 min), rc=0.
- About 40 min of VM time, about $1. Teardown verified (nothing tagged `pareto-x1`).

**Outputs.** Figures `pareto-machines` (all machines, with spot) and `pareto-ondemand` (no spot), with tables
alongside. Availability = mean RSM x schema metadata x system tables (outages beyond 45 s), independently
validated.

**Gates.**
- The ILP places them on RF7 in 85 of 96 picks (otherwise RF5, or RF3 twice). Gate availability is >= 5.2 nines with
  spot and >= 6.9 nines on-demand.
- Baselines place them by their own policy and get gates as weak as 4.2 nines.
- Against the user-only curves (`outputs/figs/pareto/`, all machines):
  - the baselines lose 0.01-0.36 nines, most for cheapest-first RF3 (4.10 -> 3.74);
  - the max-availability ILP points change by -0.10 to +0.06 nines, within noise for most.
  - So the gates widen the ILP's advantage over the baselines.

**With vs. without spot.**

| | Cheapest point | Ceiling |
|---|---|---|
| With spot | $2.5-2.8/h at 3.7-4.3 nines | about 6.0 nines from about $10/h |
| On-demand only | about $9.8/h, already 5.3-5.9 nines | about 6.0 nines (no higher) |

- Spot buys the cheap end of the curve; the plateau is the same.
- Savings of the min-cost ILP against the baselines are similar in both settings: 37-81% vs. price-blind and RF5/RF7
  cheapest-first, 0-5% vs. cheapest-first RF3.

**Caveat.** The min-cost shortfall persists: 16 of 24 min-cost points have a 95% CI entirely below their target. The
fix (constrain on a pessimistic bound) is not yet implemented.
