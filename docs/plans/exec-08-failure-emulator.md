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
7. **Testing knob:** `rate_scale` multiplies every hazard (for compressed local tests only; experiments require 1).

## 1. Code

- `powder/faults/emulation.py`: node seeds, per-machine events, shared outages, schedule (actions) and verification.
- `powder/deploy/fault_injection.py`: schedules for a spec, commands per backend (`tiup` on AWS, `local` for tests),
  `ScheduledAction`s, restore commands.
- `powder/deploy/experiment.py`: `injector: emulator` builds the schedules, runs them through the hook, restores on exit.
- `infra/tidb/local_fault_check.py`: local cluster check of the actions, recovery and reproducibility.

## 2. Checklist

- [ ] Emulation schedules + tests (determinism, per-machine independence, shared outages, merging, permanent stop).
- [ ] Commands, restore and experiment integration + fake-runner tests.
- [ ] Local end-to-end check.
