# Plan: PD uses the gradient oracle to choose replacement replicas (live wiring)

Status: proposed 2026-12-02; **no PD rebuild on a cluster, deployment, fault injection or paid run is authorized by this
plan.** Builds on `docs/plans/tidb-pd-gradient-repair.md` (oracle v2, merged in `19254bd`) and replaces the
score-table assumptions of `docs/plans/tidb-pd-aws-repair-canary.md`. Scope: the **repair hook** (missing, down or
offline peer). The MC re-certification / local-search worker runs in **advise-only** mode here; executing its moves is a
separate decision (§7).

## 0. What exists and what is missing

Exists: the PD patch (`infra/tidb/patches/pd-powder-repair.patch`) asks a loopback oracle to rank the stores PD already
filtered (200 ms deadline, native fallback, epoch re-check); the v2 gradient table, exporter, server (`--reload`,
`--decision-log`) and table updater; the deployment's PD config (`location-labels` region, zone, host, machine_class;
`isolation-level` region; `max-replicas` = RF), so a replacement for a peer stays in that peer's AWS region.

Missing, in the order they block a live test:

1. **Rates that match the injected faults.** Deployed TiKV slots are *library machine classes* at a region
   (`machine/ford10-google-storage@us-east-1`), not catalogue machines; the v2 exporter only reads catalogue machines.
2. **A table built from the live cluster**: PD store IDs and labels, the current user-Region placements, and each store's
   slot, all read after install.
3. **A patched PD binary** built reproducibly and installed on every PD member; the oracle URL and model ID in each PD
   process's environment.
4. **An oracle service on every PD host** (supervised, non-root, 127.0.0.1:8650) with the same table on all of them.
5. **Keeping the table current** as repairs create new placements.
6. **Evidence**: per-decision logs on the PD side, joinable with the oracle's log and PD's operator log.
7. **A local end-to-end test**, then a separately approved AWS canary.

## 1. Decisions (proposed; ⚑ = needs the user)

1. ⚑ **Rate model per store: machine-class rates, no frailty.** A store's rates are
   `convert.machine_node_config(lib, machine_class, region, level=scenario level)`. The fault injector also draws a
   per-slot frailty multiplier (`trace.frailty_draws`), and a fresh one after every permanent failure. Using it would give
   the oracle knowledge an operator does not have. Alternative: include first-incarnation frailty as an "oracle knows the
   machine" upper bound arm. Consequence of the default: stores of the same class in the same region tie, so the
   gradient decides *between classes* and the 1% tie rule then picks the cheaper store, then PD's region score.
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
6. **Discretionary schedulers.** During repair experiments, keep PD's safety repair on and pause `balance-region` and
   `hot-region` for user Regions (or record their operators separately), so a later balance move is not misattributed
   to the oracle's choice.

## 2. Rates and the table from the live cluster

- New `powder/deploy/oracle_table.py`:
  - `store_slots(stores_doc, spec)`: PD store ID -> slot, from the `host` label (`topology.store_labels` sets it to the
    node name) and the spec's slot list. Fails if a store's labels disagree with the spec.
  - `slot_rates(lib, spec, scenario)`: slot -> `ExtractedRates` via `machine_node_config` (decision 1), plus $/h.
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

- `spec.oracle`: `enabled`, `scenario`, `tie_rel`, `cap` (fraction, min, window), `include_frailty` (decision 1),
  `pd_binary` (path to the patched tarball). Parsed today: `enabled` only.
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

## 6. Evidence and checks

Every decision is joined three ways: PD's oracle log line (§3.1), the oracle's decision log, and PD's operator log
(`powder/deploy/pdlog.py` already parses operator lifecycles, including store-down repairs; see
`tests/test_deploy_fixtures_tidb.py::test_store_down_repair_operators`). Per repair wave report:

- oracle hit rate, fallback reasons, defers by reason, latency p50/p99 (PD side, must stay well under 200 ms);
- fraction of repair operators whose target store equals the oracle's choice (expected 100% of hits);
- per-store pick counts (herding cap working);
- for each chosen store, the exact NO_ORPHANS/COLLAPSED/SIMPLIFIED unavailability of the new placement and of the best
  candidate (offline, from the logged candidate list), i.e. realized ranking regret;
- the advise-only verification worker's result (`repair_plan` status and the `pd-ctl` commands it would issue).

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
   - table update: a repair creates a new placement, the updater adds it, a later failure in it is ranked.
   The Region count is small; this proves wiring and safety, not availability.
3. **AWS canary** (separate approval, `docs/plans/tidb-pd-aws-repair-canary.md` updated for v2): smallest spec with
   ≥ 2 user TiKV of different classes in every region, one injected TiKV stop past both repair gates, three arms
   (stock, patched-off, patched-on). Cost quote and teardown owner in the approval request.

## 8. Open questions for the user

- ⚑ Decision 1: class rates only, or also an "oracle knows frailty" arm?
- ⚑ Advise-only for the MC verification worker in this phase, or also an executor for its `pd-ctl` commands?
- ⚑ Is pausing `balance-region`/`hot-region` during repair experiments acceptable (decision 6)?

## 9. Checklist

- [ ] Rates from machine classes; live table builder and `--live` exporter; tests.
- [ ] Slim serving imports; oracle service unit and probe.
- [ ] Patch: decision log line, circuit breaker, Go tests; reproducible PD build script.
- [ ] Install stage (patch binary, drop-in, rolling restart, verification, manifest), rollback; fake-runner tests.
- [ ] Table updater loop and push.
- [ ] Evidence join and per-wave report (incl. realized ranking regret).
- [ ] Local TiUP cluster tests (§7.2).
- [ ] Update the AWS canary plan; request approval with a cost quote.
