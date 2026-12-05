# Exec #9 follow-up: a Monte Carlo configured like the deployment

Status: plan 2026-12-05. Goal: score the two exec #9 deployments (GoldenFalcon: ILP fleet; QuietOtter: rf5-blind)
with the joint estimator (`powder/faults/joint_mc.py`) configured like the live runs, and compare three averages:
log-derived availability, measured availability (client requests, prober), and the MC's.

## 0. Decisions (user, 2026-12-05)

1. **Elections:** `measured_raft_protocol()`, switched to TiKV's 10 s election timeout. No 10 s measurement exists,
   so the law is derived from the measured 1 s profiles: every sample is stretched 10x except its network part,
   `t10 = 10 * t1 - 9 * r`, with `r` = two vote rounds (pre-vote + vote) at the Virginia-Ohio RTT p50 11.42 ms
   (`docs/plans/pingpair-va-oh-24h.md`), `r = 22.8 ms`. RF5 result: mean 11.68 s (exec #9's 32 live RF5 crash
   elections: mean 13.06 s, 5.8-17.4 s; reported next to the results). Pre-vote is ignored.
2. **Fault rates exactly as injected:** each catalogue machine's hazard curves x 60 on the real time axis (the
   emulator's `scaled_machine`), planned-downtime period / 60, region/AZ/global outages unscaled, horizon = the
   run's 12 h load window.
3. **Planned downtime as in the emulator:** a periodic process per machine (normal period, mean 6,190,870 s / 60,
   std 43,200 s / 60, min 86,400 s / 60; equilibrium phase = length-biased first gap; durations from the scenario's
   empirical law, mean 1,238 s; next start = max(t + period, t + duration)), instead of the exponential cause.
   New in the engine; on the machine's shared stream in joint mode, so every RSM on a machine sees the same windows.
4. **Placement exactly as deployed:** each partition's voters at load start (PD snapshots), 20 RF5 RSMs per run.
5. **Seed differs from the run's:** base seed 1009 (the runs used 9).
6. **Catch-up:** a constant 2.67 s (median TiKV restart-to-serving over 74 restarts in the exec #9 logs) replaces the
   lag-dependent log replay after a restart. Replacement (spawn after the 600 s timeout) stays the simulator's own
   (point 3 ignored: PD swapped ~50 of 100 replicas live; the MC does not model where repairs land).
7. **Runs:** 500k joint runs per deployment, user RSMs only (as the log measure).

## 1. Engine changes (`rust/powder-mc`)

- `NodeConfig.planned`: optional `{period, duration, first_gap_max}`; per node a planned clock seeded on the
  machine stream; planned start takes the node down until `start + duration` (union with any failure outage);
  recovery runs the node's usual catch-up.
- `NodeConfig.catch_up_time`: optional distribution; when set, a sync after a restart takes exactly that long
  (no lag arithmetic). Snapshot after a replacement unchanged.
- Python: `catalogue.node_config(..., planned_process=...)`, `election_profiles.timeout_scaled_raft_protocol()`,
  a driver `scripts/exec09_mc_match.py`.

## 2. Validation before the 500k runs

- Engine unit tests: planned windows (count and mean down fraction vs the emulator's `planned_schedule` over many
  seeds), constant catch-up, shared machine stream.
- Python: one node with only planned downtime: MC down fraction vs the emulator's schedules (z < 3).

## 3. Output

`outputs/exec09-mc-match/<handle>.json` and a table per deployment: log mean, client mean, prober mean, MC mean
(+- s.e.); and the MC with outages under 5 s ignored (client-comparable), if the engine's episode threshold applies
to user RSMs.

## 4. Compute

Local only. ~20 us per RSM-run: 500k x 20 RSMs ~ 3-4 min per deployment on 8 cores. No AWS.
