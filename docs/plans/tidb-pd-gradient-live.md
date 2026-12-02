# Plan: PD places replicas with Markov gradients (live wiring)

Status: proposed 2026-12-02, revised the same day after review; **no PD rebuild on a cluster, deployment, fault injection
or paid run is authorized by this plan.** Builds on `docs/plans/tidb-pd-gradient-repair.md` (gradient table, exporter,
verification worker; merged in `19254bd`). Supersedes the HTTP-oracle assumptions of
`docs/plans/tidb-pd-aws-repair-canary.md`.

## 0. Decisions (2026-12-02)

1. **Two modes.** *Stock*: the official, unmodified PD v8.5.8 binary. *Powder*: the patched PD reading a gradient file.
   That the patched binary behaves like stock when the file is absent is a one-time parity test, not an experiment arm.
2. **Every placement choice picks the best candidate for availability among those that meet PD's requirements**:
   repair (missing/down/offline peer), balance-region and hot-region peer moves. PD's own selection runs only as the
   fallback when the gradient file is missing, unreadable, from another model, or has no entry for the Region's placement.
3. **The gradients are a file, read inside PD.** Each PD machine holds the same gradient table; a Go scorer in the patched
   PD loads it and reloads it when it changes (microseconds per choice). No separate oracle process, no HTTP, no
   environment variables: PD's config names the file path (set through TiUP `server_configs`).
4. **All Regions, system Regions included.** `systikv` Regions get entries too; their placement rules still confine them
   to `systikv` stores. Faults are injected into `systikv` stores as for every other store.
5. **Each TiKV slot (user and system) is a catalogue machine.** Rates come from `catalogue.node_config` under the
   scenario's planned downtime, the model the ILP and MC use. No frailty multipliers.
6. **Location rules.** `fixBetterLocation` is off in Powder mode. The only location rule on Powder's choices is the
   **majority rule** (§1). `isolation-level` is left unset in Powder mode (see §3.3). The Markov gradient is not adjusted
   for region or AZ outages; the majority rule covers them.
7. **balance-region and hot-region stay on**, availability-first within PD's acceptance tests (§3.2).
8. **The verification worker has an executor** that runs during tests (§5).
9. **The table updater runs only on change** (§4).

## 1. The two rules every Powder placement satisfies

- **Majority rule.** For a Region with RF voters, no AWS region holds more than (RF-1)/2 of them (RF=3: 1, RF=5: 2,
  RF=7: 3), so losing one AWS region leaves a quorum. Applied to repair candidates, balance/hot targets, ILP candidates
  and executor moves.
- **PD's balance test (`shouldBalance`, score v2).** A store's region score is the total size of its Regions times a
  factor that grows slowly as free space shrinks while it exceeds F = max(50 GiB, 20% of capacity) (about 1.16 on a
  95%-free 1.8 TB disk; equal for stores with similar free space), and is dominated by free space below F (`core.StoreInfo.regionScoreV2`). PD moves Region R from S to T only if, after the move, S still scores higher
  than T with a tolerance tau = max(1, 0.005 x largest store Region count) x average Region size on each side
  (in-flight operators weighted 5x). Net: it acts when two stores that could exchange the peer differ by more than ~2 tau.

## 2. Catalogue machines in the spec

- Spec: a top-level `catalogue:` (path; hash recorded) and slots `NAME: {machine: m00131}` for user and system TiKV. The
  slot's AWS region and AZ come from the catalogue machine. Library machine classes stay accepted for old specs.
- Topology: `machine_class` label = the catalogue machine ID, `host` = the node name; store -> machine from labels.
- Fault injection (exec #8, `injector: trace:<file>`, not built yet) generates its trace with `catalogue.trace` for all
  TiKV slots, `systikv` included.

## 3. The patched PD

One patch (`infra/tidb/patches/`), Go tests in the touched packages, built reproducibly
(`infra/tidb/build_pd_powder.sh`: pinned source, pinned Go, SHA-256 and flags recorded) and installed with
`tiup cluster patch -R pd`.

### 3.1 Gradient scorer and repair

- `pkg/schedule/powder`: load the v2 table (stores, labels, rates, per-(placement, slot) entries), check the model ID
  against the stores' labels, score a candidate as `U_ref + g . (theta_c - theta_ref)`, 1% tie rule, per-store cap per
  repair wave (state in the scheduling PD leader). Reload on file change; keep the last good table on a bad file.
- Repair (`SelectStoreToAdd`/`SelectStoreToFix`): candidates = stores passing PD's hard filters (excluded, storage
  threshold, special use, store state, placement rules) and the majority rule, without PD's top-isolation-tier
  restriction; pick the best score. No entry or no table: PD's native selection.
- Config: `schedule.powder-gradient-table` (path; empty = stock behaviour), `schedule.powder-fix-better-location`
  (default true = stock; false in Powder mode).
- One log line per choice (event, Region, epoch, source, candidates, chosen, tie, fallback reason).
- Cross-language test: Go and Python scores identical on the same table fixture.

### 3.2 balance-region and hot-region

- What they are for: balance-region equalizes region score (§1); hot-region spreads read/write load by transferring
  leaders, moving peers, swapping with a revert Region or splitting a too-hot Region, ranking solutions by a
  progressive rank tier (4 best ... -1 unusable).
- balance-region: collect every target passing the hard filters, `shouldBalance` and the majority rule; choose the best
  score; within the 1% tie keep PD's lowest-score order. Moves whenever PD would.
- hot-region (peer moves): among solutions in PD's best rank tier with the same revert status, compare scores before
  PD's load tie-breaks; skip majority-rule violations. The hotspot is relieved as much as stock PD relieves it. Leader
  transfers and splits do not change placement.
- If every acceptable move raises predicted unavailability, the least bad one is made; the verification worker then
  treats the Region as affected (§5).
- A Region moved by the executor gets a balance cooldown (no oscillation).

### 3.3 Location

- `fixBetterLocation` gated by `schedule.powder-fix-better-location` (the rule checker calls it unconditionally today;
  `enable-location-replacement` only gates the legacy replica checker).
- `isolation-level: region` with RF=5/7 over four US regions appears to dead-end: once survivors cover all four regions,
  `NewIsolationFilter` rejects every store. Confirm with a Go test on stock PD; Powder mode leaves it unset. The stock
  mode keeps the current deployment setting.
- Unchanged: repair actions, store-health filters, storage thresholds, `SelectStoreToRemove`, and the safeguards that
  stop moves from lowering a Region's isolation score.

### 3.4 Placement-change feed (for the updater)

- PD records placements it looked up without an entry and the placement each finished move operator produced, and
  serves them at `GET /pd/api/v1/powder/pending-placements` (bounded, cleared once the file covers them).

## 4. Table builder and updater (controller)

- Initial build after install: stores from `/pd/api/v1/stores`, store -> catalogue machine from labels and the spec,
  rates via `machine_rates`, distinct placements of all Regions from `/pd/api/v1/regions`; `build_gradient_table`.
  Model ID = hash of spec, catalogue, fault-library hashes, scenario, levels, election-law fingerprint, tie/cap settings
  and code commit. Copy the file to every PD machine with an atomic rename.
- **Updater, on change only:** long-poll the placement-change feed; compute entries only for the reported placements
  (`update_gradient_table`: ~0.1 s at RF=3, ~1 s at RF=5/7 per placement); copy the file to every PD machine. A full
  rebuild only when stores are added or removed or labels change.
- Until an entry arrives, that Region's next choice is PD's native one (logged).

## 5. Verification worker and executor (controller)

- After a change wave settles (no pending repair or Powder-chosen move operators for 60 s), build `FleetState`, run
  `repair_plan` (MC re-certification of affected Regions, fleet check, budgeted local search, restricted ILP) and log the
  decision. Alternatives satisfy the majority rule and PD's balance test (`pd_acceptance.py`, §6).
- Executor (`spec.powder.verify.execute`, off by default): `POST /pd/api/v1/operators` `transfer-peer` per move; re-read
  the Region first (skip on epoch/peer change), at most 10 moves per wave, one per Region at a time; stop on a failed
  operator or a new store failure; escalations to the global solve are logged, not executed.

## 6. ILP and PD agreement

- Today the ILP enforces neither rule; the archived outputs pass by circumstance (0/750 majority violations; per-machine
  counts equal because each active machine is filled to capacity). It counts replica slots, PD balances bytes, and
  Regions split under load.
- Add to the ILP: the majority rule as a candidate filter; a band on data per store (GB from shard sizes) within 2 tau
  across stores that can exchange peers, system stores as their own group. Needs a stated mapping from ILP shards to TiKV
  Region counts and sizes. The band may raise cost or make tight budgets infeasible.
- `powder/deploy/pd_acceptance.py` reports majority violations and store pairs where `shouldBalance` would fire; it
  gates ILP output before deployment and filters local-search moves.
- No-failure soak on the local cluster: an ILP placement produces no balance or location operators.

## 7. Evidence

Join PD's choice log with PD's operator log (`pdlog.py`). Per run: scored vs fallback choices by reason; operators that
went to the chosen store; per-store picks; realized ranking regret (exact solve of the chosen and best candidates);
balance/hot moves and their predicted-unavailability change; updater lag (placement change to entry available);
executor outcomes.

## 8. Tests, in order

1. Unit, Go and cross-language tests (no cluster).
2. **Local TiUP cluster on the work VM** (no AWS): 3 PD, user and system TiKV on catalogue machines with fake region
   labels, short repair timers (`max-store-down-time` and `max-peer-down-duration`, both matter). Scenarios: parity
   (file absent = stock); repair choices follow the scores; missing/corrupt file -> native choices; PD leader restart;
   RF=5 second failure; updater fills a new placement after a repair; executor moves; light workload with
   balance/hot-region on; no-failure soak; the RF=5 isolation dead end on stock PD.
3. **AWS canary** (separate approval, cost quote, teardown owner): stock vs Powder mode, one injected TiKV stop.

## 9. Checklist

- [ ] Spec/topology accept catalogue machines (user and system TiKV); store -> machine mapping; tests.
- [ ] Live table builder; initial file distribution.
- [ ] Patch 3.1: Go scorer, file loader/reload, repair candidates + majority rule, config keys, choice log; Go tests;
      cross-language test.
- [ ] Patch 3.2: availability-first balance-region and hot-region; Go tests.
- [ ] Patch 3.3: `fixBetterLocation` option; isolation dead-end Go test.
- [ ] Patch 3.4: placement-change feed; updater on the controller.
- [ ] Reproducible PD build; install stage (patch binary, config, file); rollback; fake-runner tests.
- [ ] `pd_acceptance.py`; ILP majority filter and data band.
- [ ] Verification worker + executor wiring.
- [ ] Evidence join and report.
- [ ] Local TiUP tests; then the canary approval request.
- [ ] Fault injection into `systikv` stores in the exec #8 injector.
