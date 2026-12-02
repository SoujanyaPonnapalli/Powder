# Plan: Gradient-ranked PD repair, verified by Monte Carlo

Status: proposed 2026-12-01; **no deployment, PD rebuild or paid run authorized**. Refines the reactive half of
`docs/plans/tidb-pd-daily-plan-and-reactive-mc.md` (§2) and replaces the static per-placement score table of
`docs/plans/tidb-pd-ilp-integration.md` / `infra/tidb/patches/pd-powder-repair.patch` with a gradient table. PD's
eligibility filters, placement rules, operator builder and native fallback stay authoritative.

## 0. Decisions

1. **Rank PD's candidates with precomputed Markov sensitivities, not online solves.** After a placement is created, compute
   for every Region placement the steady-state availability and its gradient with respect to every peer's rates. On a
   failure, score each PD-eligible candidate with a dot product (microseconds). No Markov or MC solve runs in the 200 ms hook.
2. **Ties are not re-solved.** If candidates differ by less than the tie threshold (§3), choose by cost per hour, then
   PD's region score. (Every candidate of one Region moves the same bytes, so bytes cannot break a tie.) Correctness is restored later by step 3, not by spending the hook's deadline.
3. **Verify after the repair with Monte Carlo.** Recompute each affected Region's availability and check the fleet-level
   targets. On a violation, run a time-budgeted local search whose MC-scored alternatives feed a restricted ILP that cannot
   move unaffected Regions; only if that is infeasible re-run the global solve (§4).
4. **Multiple failures.** RF >= 5: reuse the single-removal gradients and ignore the cross term. RF = 3 with two peers
   down has no quorum, so PD cannot repair it (no leader, no heartbeats; `tidb-pd-ilp-integration.md` §0). Wait until a
   peer returns; that is then a single failure. TiKV unsafe recovery is an operator action, out of scope.
5. **Model level per RF (decided 2026-12-02):** RF=3 NO_ORPHANS, RF=5 COLLAPSED_PIPELINE, RF=7 SIMPLIFIED. Single-thread
   cost of one (placement, peer) gradient entry with the prototype: 0.04 s, 0.72 s and 3.6 s. RF=5 COLLAPSED_PIPELINE
   ranked the same as NO_ORPHANS (§5a) at ~1/40 of NO_ORPHANS' single-thread cost (31 s). RF=7 COLLAPSED_PIPELINE did not
   finish in 180 s and NO_ORPHANS exceeds 64 GB. Rate binning is rejected: it merged almost no classes and moved
   unavailability by 3-13%, about 1e5 times the differences between candidates.

6. **Goal of the scores is ranking PD's candidates, not estimating the new Region's availability.** First-order
   predictions are off by up to ~190% in absolute terms (§5.2) while ranking stays near-exact. Absolute availability is
   established by the MC verification of §4.

## 1. What is precomputed

For one Region placement P (its peers' physical machines, sorted store IDs):

- Build the chain for P with **every peer in its own rate class** (merging identical peers would make their individual
  gradients unavailable; if two are identical, split the class gradient evenly, which is exact to first order).
- One forward solve gives pi and a0 = A(P).
- One **adjoint** solve gives h from `Q h = -(r - a0 * 1)` (r = liveness indicator; pin one entry, because Q's rows sum to
  zero and a constant shift of h does not change the result). Then for every peer p and every rate theta it uses,
  `dA/dlog(theta) = pi * (theta * dQ/dtheta) * h`, a sparse product. `theta * dQ/dtheta` is the part of Q that uses theta;
  composite rates (e.g. COLLAPSED's timeout+spawn+sync) need the chain rule.
- **Reference point (decided from §5.2):** for each peer p, expand around a *typical* machine of p's region, the machine
  closest to the region's median log failure and recovery rates, put in p's slot with the other peers unchanged.
  Expanding around the failed machine itself is cheaper (one chain per placement) but ranks worse when the failed machine is
  atypical (RF=3: Kendall tau down to 0.91, worst menu regret 6.2%); the typical-machine reference gave tau >= 0.998.
- Use the **linear** expansion in the rates (failure, recovery, data loss). Data-loss rates can be exactly 0, and the
  mixed log/linear form ranked worse in §5.2.
- Stored per (placement, peer p): `{U_ref, rates of the reference, gradient g_p w.r.t. failure/recovery/data-loss rate}`
  plus `model_id`. Stored per store: labels and its rates, from the physical machine mapping already used by
  `scripts/export_pd_oracle_scores.py`. (Spawn, sync and timeout are identical across the catalogue; add them as
  parameters if a deployment varies them.)

**Cost: 2 solves (forward + adjoint) per (placement, peer), i.e. 2·RF per placement.** Many Regions share a store set:
the archived 50-Region deployments (`outputs/figs/deployments/rows/`) have 10 distinct placements each.

Online score for replacing p with candidate c: `U ~= U_ref + g_p . (theta_c - theta_ref)` (unavailability; lower is better).
Two peers p1, p2 down (RF >= 5): rank p1's candidates with p1's entry. §5.3 showed the second peer's replacement does not
change the order.

## 2. After every placement change

A repair changes P to P' = P - {p} + {c}. P' needs its own entries (RF entries, 2 solves each). Single-thread prototype
cost per placement: 0.1 s at RF=3, 3.6 s at RF=5, 25 s at RF=7. Entries are independent, so they run in parallel across
cores. Building the derivative matrices in the same pass as Q and reusing the forward factorization for the adjoint should
roughly halve these (not yet measured). Compute them in the background. Until they exist, a second failure in that
Region uses P's entry for the failed slot (its other peers differ by one machine, the same approximation §5.3 validated),
or PD's native ranking if that entry is invalid.

## 3. On failure: the hook path

1. PD filters candidates as today (isolation, rules, capacity, state) and sends the existing v1 request. Down or offline
   peers come from the request's flags.
2. The oracle looks up P (sorted peer store IDs, all labels must match). Missing entry, model mismatch, epoch change,
   learner/witness/pending peer: defer to PD (unchanged rules). Change one rule: for RF >= 5 allow other *down* peers
   (decision 4); still defer for other *pending* peers.
3. Score every candidate. Rank by score; treat `U_c <= U_best * (1 + tie_rel)` as equal (default `tie_rel` = 0.01)
   and break ties by cost per hour, then PD's region score, then store ID.
4. **Herding guard.** One store failure triggers thousands of Region repairs with overlapping survivors, and a clearly
   better store would be chosen by all of them. Cap the oracle's picks per target store per repair wave (count in the
   oracle; fall through to the next-ranked candidate). Implemented: a wave is the last `window_s` = 600 s of decisions;
   a store may take another Region while it holds fewer than `max(min_cap = 4, ceil(0.25 * (wave size + 1)))`;
   repeated requests for the same Region replace its earlier pick. If every candidate is capped, defer to PD.
5. Log `{region, epoch, P, failed peers, candidates, scores, choice, tie flag, fallback reason, model_id, latency}`.

**Tie threshold (decided 2026-12-02):** 1% of the best candidate's predicted unavailability, stored in the table.
§5a's worst ranking regret with the typical-machine reference was 0.11%, well inside it.

**Hard isolation is PD's job.** The Markov chain has no region/AZ outage model. Correlated-failure diversity comes from
PD's isolation filter (candidates are already in the best isolation tier) and from the MC verification below.

## 4. After the repair: verify against the fleet targets, then repair the plan locally

**Affected Regions** are those whose peer set changed in this repair wave (normally every Region that had a peer on the
failed store), plus any still waiting for repair. All other Regions are **unaffected** and keep their placement and their
last certified availability.

**Fleet targets** are the constraints the active placement was solved with in `solve_transition_gurobi`, recorded with the
placement: per-machine `capacity`, the all-in hourly `budget`, and its availability target, either
`max_unavailability_ppm` (summed per-Region unavailability) or `min_single_access` / `min_full_access` (shared fault
trajectory, `CandidateTimeline`).

1. **Recompute each affected Region's availability with MC**, including region/AZ outages (scenario
   `canonical-central-az-aware@v3`), with the certification rules of `powder/faults/mc_scoring.py` (>= 100k runs, up to 10M,
   stop once the confidence interval clears or misses the Region's `target_nines`). Regions with the same new store set
   share one MC run. Asynchronous; ~0.3 s per 100k runs per core.
2. **Check the fleet targets** with the affected Regions' new values and the unaffected Regions' stored values. Use the
   lower confidence bound for new values so an uncertain estimate cannot pass. Summed-ppm form: arithmetic. Composed form:
   re-simulate only the affected Regions on the *same stored* fault trajectory (same seeds) and recompute single/full
   access with the unaffected Regions' stored per-interval outcomes. Capacity and budget: arithmetic on the new placement.
   If every target holds, stop.
3. **If a target is violated, local search** under a **configurable wall-time budget** (`local_search_budget_s`):
   for the affected Regions, generate alternatives that move one peer (then two) to PD-eligible stores, and score each with
   MC, racing alternatives of one Region on common random numbers (`powder/faults/paired_mc.py`, `PairedRace`). Every
   scored alternative is kept, whether or not it is best on its own.
4. **Restricted ILP over the local-search results.** Run `solve_transition_gurobi` with the same fleet targets, capacity
   and budget, where each affected Region's menu is {its current placement} + its scored alternatives, and each
   unaffected Region's menu is **only its current placement** (it cannot move but still uses capacity, budget and its share
   of the availability target). Migration cost of each alternative comes from the existing transition-cost model, so the ILP
   trades availability against moves. Execute the chosen moves through ordinary PD move-peer operators within schedule
   limits.
5. **If the restricted ILP is infeasible or the budget expires without a feasible answer, re-run the global solve** on the
   planner VM (all Regions may move, `max_replica_moves` cap, current placement as warm start). This is the daily-plan path
   of `tidb-pd-daily-plan-and-reactive-mc.md` §1, triggered early.

**ILP change needed:** `solve_transition_gurobi` builds arcs from every shard to every candidate and can only cap moves
fleet-wide (`max_replica_moves`). Add an optional per-shard menu, e.g. `allowed: Mapping[shard_id, set[machine_ids]]`,
applied where arcs are built (as `composed.local_ok` already filters them). Pinning a shard is then a one-entry menu.

## 5a. Feasibility results (2026-12-02, work VM, scripts in `/tmp/mkbench`, not in the repo)

Candidates: every machine of the failed peer's region not already in the placement (~495 at RF=3; RF=5/7 take the 10
predicted best plus an even spread, 30-60). "Menu" = 2,000 random draws of 8 candidates, imitating PD's eligible list;
regret = exact unavailability of the gradient's pick over the exact best, minus 1. Placements are real ones from
`outputs/figs/deployments/rows/x1-rho1.json`.

| Test | Cases | Kendall tau | Menu: exact best picked | Worst menu regret |
|---|---|---|---|---|
| 5.1 adjoint vs finite differences, RF=3/5/7, all used levels | 4 placements, 45 gradients | rel. error ~1e-7 (worst 1.3e-5) | | |
| 5.2 RF=3 NO_ORPHANS, failed-machine reference | 24 | 0.912-0.999 | 86.7-100% | 6.2% |
| 5.2 RF=3 NO_ORPHANS, typical-machine reference | 24 | 0.998-0.999 | 99.8-100% | 0.11% |
| 5.2 RF=5 COLLAPSED_PIPELINE (both references) | 10 | 0.999-1.000 | 99.2-100% | 0.00% |
| 5.2 RF=5 NO_ORPHANS, failed-machine reference | 2 | 1.000 | 100% | 0.00% |
| 5.2 RF=7 SIMPLIFIED (both references) | 6 | 0.999-1.000 | 98.8-100% | 0.00% |
| 5.3 two down, RF=5 COLLAPSED, slot 2 = kept/median/best/worst | 20 | 0.999-1.000 | 98.8-100% | 0.00% |
| 5.3 two down, RF=7 SIMPLIFIED, same fillers | 12 | 0.999-1.000 | 98.7-100% | 0.00% |

Not yet done: 5.4 (table build time on a real TiDB deployment; estimate above), 5.5 (herding), 5.6 (TiUP/AWS).
Limits: one catalogue (`machines-od1000-spot1000-seed0-az`), one scenario, Markov chains without region/AZ outages, and
the failed peers in these placements were all spot machines.

## 5. Off-cloud validation before any implementation is trusted

1. **Adjoint correctness:** gradients match central finite differences to <= 1e-6 relative, at RF=3/5/7 and each level.
2. **Single-failure accuracy:** for real placements, compare gradient scores with exact solves across same-class and
   cross-class candidates. Report rank agreement, top-1 agreement outside ties, and the error distribution. Sets the tie
   threshold.
3. **Cross term (RF=5):** two peers removed. Rank slot-1 candidates with p2 kept vs p2 replaced by a median, good and bad
   machine. Report top-1 changes and errors relative to the tie threshold. Use COLLAPSED_PIPELINE first (~0.15 s per solve).
4. **Table build time** for a realistic deployment (count distinct placements, 2 solves each).
5. **Herding** in a simulated wave: Region repairs after one store loss, with and without the cap.
6. Local TiUP repair test per `docs/plans/tidb-pd-aws-repair-canary.md` §1, then the separately approved AWS canary.

## 6. Code changes (when approved)

- `powder/markov_solver.py`: `steady_state_gradient(model, params)` (adjoint); builders expose per-parameter Q parts.
- `powder/deploy/pd_oracle.py`: score table v2 (per-store rates, per-placement a0 and gradients), scorer, tie rule,
  herding cap, relaxed down-peer rule for RF >= 5. Keep v1 loadable.
- `scripts/export_pd_oracle_scores.py`: build v2 tables from a placement and the store-to-machine mapping.
- Background updater for new placements (§2) and the MC verify/local-search worker (§4), with
  `local_search_budget_s` configurable; it stores each Region's certified value (and, for composed targets, its
  per-interval outcomes on the stored fault trajectory).
- `powder/faults/gurobi_ilp.py`: optional per-shard menu in `solve_transition_gurobi` (§4 step 4), with tests that pinned
  shards never move and still count toward capacity, budget and availability targets.
- PD patch: no protocol change needed; the v1 request already carries peers, down flags and candidates. Add decision logging.

## 7. Open decisions

- Decided 2026-12-01: recompute affected Regions' availability, validate the fleet targets; local search has a
  configurable time budget; its results go into a restricted ILP that cannot move unaffected Regions; escalate to the
  global solve when that ILP is infeasible.
- Default value of `local_search_budget_s` and the maximum peer moves per alternative (one or two).
- Decided 2026-12-02 from §5.2: one typical-machine reference per (placement, peer); no extra cross-class points.

## 8. Progress checklist

- [x] Adjoint gradient + finite-difference test (§5.1), prototype (2026-12-02).
- [x] Ranking accuracy and cross-term studies (§5.2-5.3); typical-machine reference chosen.
- [x] Tie threshold set (1%); prototype checks ported (`tests/test_markov_sensitivity.py`).
- [x] `steady_state_sensitivity` + dual-number `build_raft_sensitivity_model` (one factorization, one build pass).
- [x] Score table v2, scorer, tie rule and herding cap in the oracle (`powder/deploy/pd_gradients.py`), exporter, tests.
- [x] Per-shard menus in `solve_transition_gurobi` (`local_repair_menus`), with pinning tests.
- [x] After-repair workers (`powder/deploy/repair_verify.py`): affected Regions, cached MC certification, fleet check
      (pinned ILP; summed-ppm and shared-trajectory forms), budgeted local search, restricted ILP, escalation hook,
      `pd-ctl` command generation; table updater and oracle hot reload (`update_gradient_table`, `--reload`).
- [ ] Wire the workers to a live PD (Region map in, operators out) and an executor for the generated commands.
- [ ] Local TiUP repair test; then seek approval for the AWS canary.

Implementation notes (2026-12-02):
- Alternatives of one Region are compared on common random numbers by certifying each with the same base seed; the
  ILP uses each alternative's lower confidence bound. `PairedRace` is not used yet.
- `eligible(machine, placement)` is supplied by the caller and approximates PD's filters (same failure domain, Up,
  capacity); PD still re-checks every generated operator.
- Shared-trajectory checks replay the stored joint job (`joint_timeline_provider`), which is the Rust no-repair pilot
  model.
- `pd_move_commands` only *generates* `pd-ctl operator add transfer-peer` commands; nothing executes them.
- Fresh worktrees lack `tests/fixtures/tidb/pd_log_samples.log` (ignored by `.gitignore`'s `*.log`), so
  `tests/test_deploy_fixtures_tidb.py` errors outside the main checkout; unrelated to this work.
