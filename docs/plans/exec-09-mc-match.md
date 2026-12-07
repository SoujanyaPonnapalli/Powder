# Exec #9 follow-up: a Monte Carlo configured like the deployment

Status: done 2026-12-05 (results §5). Goal: score the two exec #9 deployments (GoldenFalcon: ILP fleet; QuietOtter: rf5-blind)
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

## 5. Results (2026-12-05; `outputs/exec09-mc-match/<handle>.json`, 500k joint runs each, seed 1009, ~5 min each)

| unavailability | ILP fleet, Powder (GoldenFalcon) | rf5-blind, stock (QuietOtter) |
|---|---|---|
| MC mean | 1.804e-4 +- 4.9e-7 | 1.572e-4 +- 2.4e-7 |
| MC, sd of one 12 h run (se x sqrt(runs)) | ~3.5e-4 | ~1.7e-4 |
| MC per partition, min-max | 1.64e-4 - 2.08e-4 | 1.47e-4 - 1.89e-4 |
| live, logs (leader + quorum; the MC's quantity) | 2.22e-4 | 2.33e-4 |
| live, client requests (5 s timeout) | 1.17e-4 | 1.15e-4 |
| live, prober (all regions) | 1.20e-4 | 1.12e-4 |

The live log values lie 0.1 sd (ILP) and 0.4 sd (rf5-blind) above the MC means: consistent, one 12 h draw each. The
MC sits low mostly through the derived 10 s election law (RF5 mean 11.68 s vs 13.06 s over the 32 live crash
elections, 12%): elections are ~all of the downtime, and scaling by 13.06/11.68 gives ~2.0e-4 and ~1.76e-4. The MC
ranks rf5-blind ahead, as the ILP and the placement verification did; the two live runs came out the other way,
within single-run noise. Client/prober measures sit below both: they miss up to the 5 s timeout of each outage.
Engine checks: tests/test_planned_engine.py (planned windows vs the emulator, restart delay, shared windows).

### 5.1 How surprising are the runs under the model (`scripts/exec09_mc_surprise.py`, `outputs/exec09-mc-match/surprise.json`)

The model's distribution of one 12 h run (500k runs, per-run output, `record_runs` in deployment jobs):

| | ILP fleet | rf5-blind |
|---|---|---|
| model mean / median / 95th pct | 1.80e-4 / 1.43e-4 / 3.49e-4 | 1.57e-4 / 1.42e-4 / 3.12e-4 |
| runs with no downtime | 7.3% | 1.7% |
| observed (logs) = model quantile | 2.22e-4 = 75th pct (P(X >= obs) = 0.25) | 2.33e-4 = 83rd pct (P = 0.17) |

Each run alone is unsurprising. Both landing above the median is about 0.04 if the runs were independent; they are
not (same run seed: identical planned windows and outages), so the joint figure is larger. The election law is the
part the data do reject: the 32 live RF5 crash elections average 13.06 s (sd 2.55) against the law's 11.68 s (sd
2.19), z = 3.6 if independent; elections after one kill are correlated, so the effective n is smaller (z ~ 2 at
n_eff = 10), but the derived law is fast either way.
