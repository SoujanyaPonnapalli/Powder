# Exec #8: failure emulator

Status: in progress 2026-12-04. October Goals item 8: kill and restart TiKV in accordance with each machine's transient
failure process, and kill it without restart in accordance with its permanent failure process. Builds on the trace
generator of exec #1 (`powder.faults.trace`, `catalogue.trace`) and the experiment runner's `ScheduledAction` hook
(exec #7). **No AWS run is authorized by this plan.**

## 0. Decisions

1. **Reproducible per machine.** Each fault-targeted machine has its own **node seed**. Its host-level events (transient
   failures, permanent failures, planned downtime) are a pure function of `(catalogue fault profile, node seed, scenario,
   horizon)`: the same inputs always give the same schedule, and adding or removing other machines never changes it.
   The node seed defaults to a hash of the run seed (`spec.seed`) and the slot name; a slot may set `seed:` explicitly.
2. **Correlated outages come from the fleet seed.** Region, AZ and global outages are shared by every machine in the
   region/AZ, so they are drawn from the run seed and the region/AZ name exactly as the joint MC replay draws them
   (`stream(seed, "region"|"az"|"global", name)`, the scenario's `RegionOutageModel`). Every machine computes the same
   outages for its region/AZ.
3. **Targets:** every TiKV store, user and system (`systikv`), each a catalogue machine (catalogue-mode specs only).
   PD, TiDB, load generators and the controller get no host faults.
4. **Actions** (TiUP deployment):
   - transient / planned: crash (`systemctl kill -s KILL` then `stop`, as the self-test does) for the event's duration,
     then `systemctl start`; overlapping down intervals are merged.
   - permanent: crash, wipe the TiKV data directory, **no restart** for the rest of the run (October Goals 8); the
     machine's later events are dropped. (The simulator instead respawns a replacement; a respawn mode needs PD store
     deletion/tombstone handling and is a follow-up.)
   - region / global outage: network-isolate every PD, TiKV and TiDB node of the region (all regions for global) with
     iptables, keeping loopback and the controller's management access; AZ outage: the TiKV nodes whose catalogue AZ
     matches. Load generators and the controller are never isolated.
5. **Execution** through the existing `ScheduledAction` hook: the controller runs due actions in parallel and records
   planned vs applied times (`faults/applied.jsonl`). On any exit the runner restores every node (start stopped TiKV that
   were not permanently failed, remove isolation).
6. **Records:** each machine's schedule (header: slot, machine, region, AZ, node seed, run seed, scenario, horizon,
   library and catalogue hashes, rate scale) goes to `faults/schedules/<slot>.json`; regenerating from the header must
   reproduce it byte for byte.
7. **Rate scale:** `fault_rate_scale` multiplies every hazard (and divides the planned-downtime period); durations are
   unchanged. It is recorded in every schedule header. See §3 before using it for results.

## 1. Code

- `powder/faults/emulation.py`: node seeds, per-machine events, shared outages, schedule (actions) and verification.
- `powder/deploy/fault_injection.py`: schedules for a spec, commands per backend (`tiup` on AWS, `local` for tests),
  `ScheduledAction`s, restore commands.
- `powder/deploy/experiment.py`: `injector: emulator` builds the schedules, runs them through the hook, restores on exit.
- `infra/tidb/local_fault_check.py`: local cluster check of the actions, recovery and reproducibility.

## 2. Checklist

- [x] Emulation schedules + tests (determinism, per-machine independence, shared outages, merging, permanent stop):
  `tests/test_fault_emulation.py`; region/global outages equal `trace.scenario_events`' draws.
- [x] Commands, restore and experiment integration + fake-runner tests: `tests/test_deploy_fault_injection.py`,
  `tests/test_deploy_experiment.py::test_failure_emulator_runs_each_store_schedule_and_restores_on_exit`.
- [x] Local end-to-end check, 2026-12-04, 7/7 (`outputs/tidb/local-faults-20261204T042136Z/`, local only): x500 rates,
  45 min, run seed 209 (first acceptable seed). tikv-6 down 62-1157 s, systikv-3 down 467-892 s, tikv-3 (spot)
  permanently failed at 1505 s: every action on time, PD saw each stop and restart, tikv-3 stayed down with its data
  deleted and PD moved all its Regions away, restore brought the rest Up, isolation (SIGSTOP locally) lost the store
  after 15 s and unisolate returned it. SQL probe: 2685/2685 writes succeeded.
- [ ] AWS canary of the TiUP commands (iptables isolation, systemd stop/start, wipe of /data/tikv): needs an approved
  plan and cost quote.

## 3. Fault rates on a few-hour run

At the catalogue's own rates a machine has about 0.002 host events a day (the worst about 0.13), and region and AZ
outages are about 0.1 a year per region/AZ. A 3-hour run with 10 stores therefore sees nothing in almost every seed.
`fault_rate_scale` compresses the arrival rates but **not** the durations (transients last a median 20-30 min, `sw` a
mean of 2.4 h; planned downtime 2-3 min), so compression changes the regime: at x2000 five or more of the local
check's 10 stores are down at once in most draws, at x500 over 45 min usually two or three. Results at a rate scale
other than 1 are therefore not the machines' availability; how to run experiments with realistic fault exposure
(longer runs, conditioning on chosen events, or scaling durations as well) is an open decision for the experiment
plan.
