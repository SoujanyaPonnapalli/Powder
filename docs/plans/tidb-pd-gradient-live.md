# Plan: PD uses the gradient oracle to choose replacement replicas (live wiring)

Status: proposed 2026-12-02; **no PD rebuild on a cluster, deployment, fault injection or paid run is authorized by this
plan.** Builds on `docs/plans/tidb-pd-gradient-repair.md` (oracle v2, merged in `19254bd`) and replaces the
score-table assumptions of `docs/plans/tidb-pd-aws-repair-canary.md`. Scope: the **repair hook** (missing, down or
offline peer), plus an **executor** for the MC verification worker's moves that runs during tests (§5a).

## 0. What exists and what is missing

Exists: the PD patch (`infra/tidb/patches/pd-powder-repair.patch`) asks a loopback oracle to rank the stores PD already
filtered (200 ms deadline, native fallback, epoch re-check); the v2 gradient table, exporter, server (`--reload`,
`--decision-log`) and table updater; the deployment's PD config (`location-labels` region, zone, host, machine_class;
`isolation-level` region; `max-replicas` = RF), so a replacement for a peer stays in that peer's AWS region.

Missing, in the order they block a live test:

1. **Catalogue machines in the deployment spec.** The spec (written for exec #7, before the catalogue) names each TiKV
   slot by a fault-library *machine class* at a region (`machine/ford10-google-storage@us-east-1`). The fault model
   already supports catalogue machines: `powder.faults.catalogue.trace` emulates them with the same hazards the MC and
   ILP use, and the v2 exporter's `machine_rates` reads them. Only the spec, topology labels and the store-to-machine
   mapping need to accept them (§2).
2. **A table built from the live cluster**: PD store IDs and labels, the current user-Region placements, and each store's
   slot, all read after install.
3. **A patched PD binary** built reproducibly and installed on every PD member; the oracle URL and model ID in each PD
   process's environment.
4. **An oracle service on every PD host** (supervised, non-root, 127.0.0.1:8650) with the same table on all of them.
5. **Keeping the table current** as repairs create new placements.
6. **Evidence**: per-decision logs on the PD side, joinable with the oracle's log and PD's operator log.
7. **A local end-to-end test**, then a separately approved AWS canary.

## 1. Decisions (proposed; ⚑ = needs the user)

1. **Each TiKV slot is a catalogue machine (decided 2026-12-02); no frailty multipliers.** A store's rates are
   `catalogue.node_config(machine)` under the scenario's planned downtime (the exporter's `machine_rates`), the same
   model the ILP and MC use. Every catalogue machine has its own rates, so the gradient distinguishes individual
   stores, not just classes.
2. **Only user Regions are advised.** Placements on `systikv` stores get no table entries; their repairs defer to PD
   (`no_gradient_entry`). The validated system/user placement rules are unchanged.
3. **One table for all PD members.** The controller builds it and copies it to every PD host. Every PD member runs the
   patch and its own loopback oracle, so a PD leader change keeps the same policy.
4. **Same binary for both arms.** Compare *patched PD, oracle off* (environment unset: stock ranking) against *patched PD,
   oracle on*. Official stock PD is a third, sanity-check arm. The patched build is made `without_dashboard` unless the
   Dashboard assets build cleanly (§3); the Dashboard is not on the data path, but the build flags are recorded.
5. **Environment to PD through a systemd drop-in**, not by editing TiUP's generated `run_pd.sh` (which
   `tiup cluster reload` regenerates). To verify in the local test: TiUP's unit for v8.5.8 keeps drop-ins across
   `reload`/`restart`. Fallback if it does not: have the patch also read the two settings from a file next to the PD
   config.
6. **Discretionary schedulers stay on (decided 2026-12-02)** because the experiments run a workload with injected
   failures, and they become availability-first within PD's own acceptance tests (§5b).
7. **Location rules (decided 2026-12-02, §5c).** `fixBetterLocation` is turned off for Powder runs. One hard rule
   replaces PD's isolation tiers on every Powder-ranked choice: **no AWS region may hold a majority of a Region's
   replicas** (at most (RF-1)/2 per region, so one region outage cannot take quorum). The Markov gradient does not
   model region or AZ outages and is not adjusted for them; the rule covers them.

## 2. Catalogue machines in the spec, and the table from the live cluster

- Spec: a top-level `catalogue:` (path to a catalogue file, hash recorded) and slots `NAME: {machine: m00131}`.
  The slot's AWS region and AZ come from the catalogue machine and must be allowed by the spec's regions; library
  machine classes stay accepted for existing specs. `machine_class` label = the catalogue machine ID (labels allow
  it), so PD's request carries it and the table's label check binds each store to its machine.
- Fault injection (exec #8, `injector: trace:<file>`, not implemented yet) must generate its trace with
  `catalogue.trace` for these slots; the oracle's rates and the injected faults then come from the same machine.
- New `powder/deploy/oracle_table.py`:
  - `store_machines(stores_doc, spec)`: PD store ID -> catalogue machine, from the `host` label (the node name) and the
    spec. Fails if a store's labels disagree with the spec.
  - Rates and $/h via the exporter's `machine_rates` (decision 1).
  - `user_placements(regions_doc, system_store_ids)`: distinct voter store sets of user Regions (Region map from
    `regionmap.from_pd_json`).
  - `build_live_table(...)`: calls `build_gradient_table`; `model_id` = hash of spec, fault-library hashes, scenario,
    levels, election-law fingerprint, tie/cap parameters and the code commit.
- Exporter: `scripts/export_pd_oracle_scores.py --live <rundir>` reads `pd-stores.json`, `pd-regions.json` and the spec
  from a run directory (no machine map needed).
- Unit tests with the recorded PD fixtures in `tests/fixtures/tidb/` (stores, regions).
- Size check: the smoke-sized canary (≤ 12 distinct user placements) builds in well under a second at RF=3.

## 3. Patched PD binary

- `infra/tidb/build_pd_powder.sh`: from the pinned, clean `third_party/pd` (`apply_pd_oracle_patch.sh --check`),
  apply the patch in a temporary copy, `go build` the pinned Go version, write `pd-server` + SHA-256 + build flags +
  patch hash to `outputs/tidb/pd-builds/<stamp>/`. Try the Dashboard build first; fall back to `without_dashboard` and
  record it.
- Package for TiUP: `pd-powder-<sha>.tar.gz` containing `pd-server`, installed with
  `tiup cluster patch <cluster> <tarball> -R pd --overwrite` (rolling, one PD at a time).
- **Go-side changes to the patch** (with Go tests in `pkg/schedule/checker`):
  1. One structured log line per oracle call: `event, region, epoch, old store, candidate IDs, chosen store or
     fallback reason, latency`. Info level, no Prometheus labels per Region.
  2. A circuit breaker: after 5 consecutive failures (timeout, connection error, bad reply), skip the oracle for 30 s.
     A mass repair after a store loss would otherwise pay up to 200 ms per Region while the oracle is down.
  3. No protocol change; the v1 request already carries peers, down/pending flags and candidates.

## 4. Oracle service and PD environment (install path)

- `spec.oracle`: `enabled`, `scenario`, `tie_rel`, `cap` (fraction, min, window), `pd_binary` (path to the patched
  tarball), `verify` (§5a). Parsed today: `enabled` only.
- New install stage after the health gate (`powder/deploy/oracle_install.py`), only when enabled:
  1. Copy the repo's `powder/` package subset and `infra/tidb/oracle_server.py` to each PD host. The server needs only
     the standard library plus `powder.deploy.pd_gradients`/`pd_oracle`; trim their imports so serving needs no
     NumPy/SciPy (building the table stays on the controller).
  2. Build the table on the controller (§2) and copy it to each PD host with an atomic rename.
  3. Install `powder-oracle.service` (user `tidb`, `--reload --decision-log`, restart on failure, bound to 127.0.0.1)
     and wait until `/v1/recommend` answers a probe request.
  4. `tiup cluster patch` the PD binary, write the systemd drop-in with `POWDER_ORACLE_URL` and
     `POWDER_ORACLE_MODEL_ID`, `systemctl daemon-reload`, rolling-restart PD with `tiup cluster restart -R pd`.
  5. Verify: every PD member's process environment shows both variables (`/proc/<pid>/environ`), the PD leader answers,
     and a probe through each oracle returns the table's `model_id`.
  6. Record binary SHA, table hash, model ID and service unit in the run manifest.
- Rollback (`--oracle off`): remove the drop-in, restart PD (stock ranking, same binary); stop the service. Unit-tested
  with `LocalRunner` fakes like the existing install tests.

## 5. Keeping the table current

- Controller loop `powder-oracle-updater` (every 30 s): read `/pd/api/v1/regions` and `/stores`; for new user
  placements call `update_gradient_table`; if anything changed, copy the table to every PD host (atomic). The oracles
  reload on their next request.
- Fail-safe: if the loop stops, the oracles keep the last table; repairs of not-yet-covered placements defer to PD
  (logged as `no_gradient_entry`). The rate of such defers is a reported metric.
- Store label change or a new store: rebuild with a new `model_id` and push to all PD members, then update the drop-in
  model ID with a rolling PD restart. Rare; done by hand in experiments.

## 5a. Verification worker and executor (runs during tests)

- Controller process `powder-repair-verify`: when a repair wave ends (no pending repair operators for user Regions
  for 60 s after the last store-down event), build `FleetState` from the Region map and the spec's catalogue machines,
  run `repair_plan` (MC re-certification, fleet check, budgeted local search, restricted ILP), and log the decision.
- **Executor** (`spec.oracle.verify.execute: true`, off by default): submits each move as a PD operator,
  `POST /pd/api/v1/operators {"name": "transfer-peer", "region_id", "from_store_id", "to_store_id"}` (the API behind
  `pd-ctl operator add transfer-peer`), then waits for the operator to finish. Guards:
  - re-read the Region before each move; skip it if its epoch or peers changed since the plan;
  - at most `verify.max_moves_per_wave` (default 10) operators, one per Region at a time, and only for user Regions;
  - stop issuing on any failed operator or when a new store goes down (a new wave starts);
  - escalations to the global solve are logged, not executed, in this phase.
- Tests: fake PD API (as in the existing deploy tests) for the guards; the local TiUP cluster for real operators.

## 5b. Availability-first balance-region and hot-region, within PD's acceptance tests

What each scheduler is for, from the pinned source (`pkg/schedule/schedulers/`):

- **balance-region** equalizes each store's *region score*: roughly the total size of its Regions, rising steeply as
  free disk falls below `high-space-ratio`/`low-space-ratio` (`core.StoreInfo.RegionScore`). One move per tick: highest
  score source, a random non-hot healthy Region on it, targets passing the hard filters (`PlacementSafeguard`, store
  state, snapshot limits). PD's **acceptance test** is `shouldBalance`: after the move (with in-flight operators and
  the tolerance `max(1, 0.005 x max store Region count)` average Region sizes on each side) the source still scores
  higher than the target. Trying the lowest-score target first is only a convergence preference.
- **hot-region** spreads read/write load (bytes, keys, queries in a configured priority) with hot-peer statistics. It
  transfers leaders, moves peers (write bytes/keys, and non-leader reads), swaps with a "revert" Region, or splits a
  too-hot Region. Each (source, hot peer, destination) gets a progressive rank (4: both dimensions more balanced ...
  -1: unusable). PD's **acceptance test** is the best rank tier found (and the same revert status); the later
  comparisons (source/destination load, peer rates) only order solutions within a tier.

Change (in the patch, with Go tests; per-scheduler on/off flags):

1. balance-region: collect *every* target that passes the hard filters, `shouldBalance` and the majority rule
   (decision 7); pick the lowest predicted unavailability; within the 1% tie use PD's lowest-score order. It still makes
   a move whenever PD would.
2. hot-region (peer moves only): among solutions in PD's best rank tier with the same revert status, compare predicted
   unavailability before PD's load tie-breaks; candidates that break the majority rule are skipped. The tier is never
   lowered, so the hotspot is relieved as much as stock PD would relieve it. Leader transfers and splits do not change
   placement and are untouched.
3. If every acceptable move raises predicted unavailability, PD still makes the move, choosing the least bad one. The
   moved Region is then an affected Region for the verification worker (§5a), which re-certifies it and, if a fleet
   target is violated, plans a local fix.
4. Scores come from an in-PD Go scorer reading the same v2 table file (reload on change); a cross-language test checks
   that Go and Python give identical scores. A Region without an entry keeps stock behaviour.
5. No oscillation with the executor: its local search only proposes moves that pass the same tests (target region
   score below the source's, majority rule), and a Region it moved gets a balance cooldown. Churn is reported.

## 5c. Location rules

- **`fixBetterLocation` off.** The rule checker calls it unconditionally (`checker/rule_checker.go:194`);
  `enable-location-replacement` only gates the legacy replica checker. The patch makes the rule checker respect a
  Powder option (default: on, i.e. stock), set off in Powder runs.
- **Repair candidates when the oracle is on:** every store that passes PD's hard filters (excluded, storage threshold,
  special use, store state) and the majority rule, instead of only PD's top distinct-score tier
  (`KeepTheTopStores` in `SelectStoreToAdd`). The oracle ranks them by the gradient alone. When the oracle is off or
  defers, PD's native selection (including its tiers) is unchanged.
- **`isolation-level`:** with `region`, RF=5/7 across four US regions can dead-end: once the survivors cover all four
  regions, `NewIsolationFilter` rejects every store and PD cannot add the replacement (from
  `filter/filters.go:951`; to be confirmed by a Go test on stock PD). Powder runs leave `isolation-level` unset; the
  majority rule is the hard constraint. The stock arm keeps the current setting.
- Kept as is: repair actions, store-health filters, storage thresholds, `SelectStoreToRemove`'s preference, and the
  safeguards that stop balance/hot moves from lowering a Region's isolation score.

## 5d. ILP output versus PD's tests

Checked on the archived deployments (`outputs/figs/deployments/rows/{x1,x30}-rho1.json`, all budgets, 750 Regions):
per-machine Region counts within each AWS region differ by 0-1 (the ILP fills each active machine to capacity), so
balance-region would not act; 0 of 750 put a majority in one region. With `fixBetterLocation` off, 121 RF=5 placements
that use three regions where four are possible are no longer a conflict.

Remaining risk: the ILP counts replica slots, PD balances bytes, and Regions split under load. Prevention:
- `powder/deploy/pd_acceptance.py`: given placements, store labels, Region sizes and PD config, report the store pairs
  where `shouldBalance` would fire (PD's tolerance formula) and majority-rule violations. Used to gate ILP output before
  deployment, to filter local-search alternatives and executor moves, and in the global re-solve.
- ILP: a minimum-occupancy constraint (per active machine, in GB) so data per machine within an AWS region stays inside
  PD's band, and the majority rule as a candidate filter.
- Local no-failure soak: load an ILP placement, run an hour, expect no balance or location operators.
- Splits under a workload are still rebalanced by PD, now availability-first (§5b); the daily re-solve uses measured
  Region sizes.

## 6. Evidence and checks

Every decision is joined three ways: PD's oracle log line (§3.1), the oracle's decision log, and PD's operator log
(`powder/deploy/pdlog.py` already parses operator lifecycles, including store-down repairs; see
`tests/test_deploy_fixtures_tidb.py::test_store_down_repair_operators`). Per repair wave report:

- oracle hit rate, fallback reasons, defers by reason, latency p50/p99 (PD side, must stay well under 200 ms);
- fraction of repair operators whose target store equals the oracle's choice (expected 100% of hits);
- per-store pick counts (herding cap working);
- for each chosen store, the exact NO_ORPHANS/COLLAPSED/SIMPLIFIED unavailability of the new placement and of the best
  candidate (offline, from the logged candidate list), i.e. realized ranking regret;
- the verification worker's decision and, when the executor ran, each operator's outcome;
- balance/hot peer moves that touched oracle-placed replicas (§5b).

## 7. Tests, in order

1. **Unit/Go tests** for §2-§5 (no cluster).
2. **Local TiUP cluster on the work VM** (no AWS): `tiup cluster` against localhost, 3 PD (ports differ, one oracle each
   on 8650-8652), 7+ user TiKV with fake `region` labels (3+2+2 per "region", two machine classes so the gradient has
   signal) plus system stores, RF=3, short `max-store-down-time` and `max-peer-down-duration` (e.g. 60 s). Both gates
   matter: with only PD's set to one minute, replacement started ~9 minutes after a kill (`infra/tidb/README.md`).
   Scenarios:
   - parity: oracle off, kill a TiKV, record PD's choices;
   - oracle on: kill a TiKV; every repair operator targets the oracle's choice; cap spreads Regions;
   - oracle killed mid-wave: PD falls back (circuit breaker opens), repairs complete;
   - PD leader restart mid-wave: the new leader keeps using its own oracle;
   - second failure in an RF=5 variant: ranked, not deferred; RF=3 two-down: deferred;
   - table update: a repair creates a new placement, the updater adds it, a later failure in it is ranked;
   - executor: a fleet target set tight enough that the repair violates it; the worker's moves are submitted and finish;
     an epoch change between plan and execution skips the move;
   - with a light workload running, balance-region and hot-region on: every balance/hot peer move passes PD's acceptance
     test and the majority rule and is the most available acceptable target; operators attributed by kind;
   - no-failure soak with an ILP placement: no balance or location operators (§5d);
   - RF=5: a repair whose survivors cover four regions succeeds with `isolation-level` unset; stock PD's dead end with
     `isolation-level: region` is reproduced (Go test first).
   The Region count is small; this proves wiring and safety, not availability.
3. **AWS canary** (separate approval, `docs/plans/tidb-pd-aws-repair-canary.md` updated for v2): smallest spec with
   ≥ 2 user TiKV of different classes in every region, one injected TiKV stop past both repair gates, three arms
   (stock, patched-off, patched-on). Cost quote and teardown owner in the approval request.

## 8. Decisions taken 2026-12-02

- TiKV slots are catalogue machines; no frailty multipliers.
- The verification worker has an executor that runs during tests (guarded, off by default in the spec).
- balance-region and hot-region stay on and become availability-first within PD's acceptance tests (§5b).
- `fixBetterLocation` is off for Powder runs; the only location rule is no majority in one AWS region; the Markov
  gradient is not adjusted for correlated outages (§5c).

Open: the local cluster needs catalogue machines whose labels fake three regions; real AWS regions only in the canary.

## 9. Checklist

- [ ] Spec/topology accept catalogue machines; live table builder and `--live` exporter; tests.
- [ ] Slim serving imports; oracle service unit and probe.
- [ ] Patch: decision log line, circuit breaker, Go tests; reproducible PD build script.
- [ ] Install stage (patch binary, drop-in, rolling restart, verification, manifest), rollback; fake-runner tests.
- [ ] Table updater loop and push.
- [ ] Verification worker with the guarded operator executor (§5a); fake-PD tests.
- [ ] Patch: `fixBetterLocation` option; repair candidates beyond the top isolation tier with the majority rule;
      isolation dead-end Go test (§5c).
- [ ] Patch: availability-first balance-region and hot-region with the Go scorer and cross-language test (§5b).
- [ ] `pd_acceptance.py`; ILP minimum-occupancy constraint and majority filter; no-failure soak (§5d).
- [ ] Balance/hot-region attribution and churn in the report.
- [ ] Evidence join and per-wave report (incl. realized ranking regret).
- [ ] Local TiUP cluster tests (§7.2).
- [ ] Update the AWS canary plan; request approval with a cost quote.
