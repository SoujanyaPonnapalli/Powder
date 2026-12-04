# Exec #9: live ILP fleet vs rf5-blind on AWS (12 h, 60x faults)

Status: prepared 2026-12-04; launch authorized by the user (§4) subject to the local checks passing.

## 0. Decisions (user, 2026-12-04)

1. **Fleet:** the fleet ILP (`scripts/pilot_fleet_frontier.py`, simplified 500k pipeline, Gurobi) at fault scale 60x,
   on-demand machines only, 20 RSMs, capacity 5, price `rho1`, budget **$7.5/h modeled** (the user's $15/h at 50
   RSMs, scaled to 20), maximizing mean availability. Baseline: the pipeline's **rf5-blind** (RF 5, price-blind,
   one replica per region plus one) for the same 20 RSMs.
2. **Two runs in parallel, same run seed:** ILP fleet in **Powder mode** (patched PD with the gradient table, the
   Powder agent's verification worker with its executor) and rf5-blind on **stock PD**. Same run seed = identical
   region/AZ/global outages; each machine's own faults come from its node seed.
3. **Run:** 12 h uniform workload, 500 req/s per client region, 50% reads, 1 M keys in 20 partitions (one Region
   each), 5 s request timeout, 1 s prober; failure emulator at `fault_rate_scale: 60` (machine hazards and planned
   downtime; outages unscaled, as in the ILP); **balance-region scheduler removed** in both runs; PD
   `max-store-down-time` 10 m (the simulator's 600 s replacement timeout).
4. **Measurement:** the three availability measures in `summary.json` (client requests, prober, log-derived RSM
   availability); afterwards Monte Carlo verification of the start and end placements
   (`scripts/verify_live_placement.py`).
5. **Money:** AWS budget $500, up to 40% over my estimate pre-approved; hard cap for both runs together **$630**.

## 1. Deploying a planned placement

`powder/deploy/ilp_placement.py`: after the table is pre-split, one placement rule per partition (group
`powder-partitions`, overriding the install's rules on its key range). Phase 1 pins each partition's `rf` voters to its
planned slots (`host in [...]`) so PD's rule checker moves the replicas; once every Region matches, phase 2 drops the
pins and keeps `count = rf` with `location_labels: [region]` (with region/zone/host labels stock PD's better-location
check moved planned replicas between zones within 3 minutes -- local check P1). Repairs then go to any experiment
store (stock scores or Powder gradients).

## 2. Code (on main)

- spec: `fault_rate_scale`, `fault_scale_outages`; `oracle.targets` (fleet targets -> run_all runs the Powder agent);
  experiment: `placement`, `disable_schedulers`.
- `run_all`: installs Powder mode after TiUP (`install_powder`) and runs the Powder agent next to each experiment.
- gradient table and verification MC at the spec's fault scale.
- `scripts/live_fleet_specs.py` (specs, plans, experiments from the fleet row), `scripts/verify_live_placement.py`.
- local check `infra/tidb/local_placement_check.py` (mixed RF plan, stock + Powder repairs).

## 3. Commands

```
python3 scripts/pilot_fleet_frontier.py --scales 60 --prices rho1 --tier ondemand --num-rsms 20 --capacity 5 \
    --budgets-usd 7.5 --workers 1 --gurobi-threads 8 --mc-threads 8 --output outputs/exec09-live-fleet
python3 scripts/live_fleet_specs.py outputs/exec09-live-fleet/rows/x60-rho1.json --budget 7.5 --out infra/tidb/specs/exec09
python3 infra/tidb/run_all.py --spec infra/tidb/specs/exec09/<name>.spec.yaml \
    --experiment infra/tidb/specs/exec09/<name>.experiment.yaml --dry-run        # then the same with --yes
python3 scripts/verify_live_placement.py ~/powder-runs/tidb/<HANDLE> <experiment id>
```

## 4. Authorization and supervision (user, 2026-12-04)

Launch both runs unattended only if the fleet solve finishes and every local placement check passes; otherwise do not
launch and report. Supervise with a ~30 min self-paced loop: tear down early if a run is broken or spend would pass the
cap, verify teardown (`teardown_infra.py --verify`), then run the MC verification. On an early failure (install,
placement) fix and retry that run once within the cap.

## 5. Checklist

- [x] fleet solve: ILP $7.43/h modeled, 4.103 nines predicted, 20 x RF 5 on 20 machines (3 regions); rf5-blind $13.23/h, 4.196 nines (20 machines, 4 regions)
- [x] local placement check: 8/8 on 2026-12-04 (outputs/tidb/local-placement-20261204T085745Z), after two fixes it found: region-only partition location labels (stock zone drift) and the majority rule against the rule count (Powder stalled growing RF 3 to 5)
- [x] specs + dry-run cost: $17.70/h and $18.53/h AWS
- [x] launch both runs 2026-12-04 09:47 UTC: GoldenFalcon (ILP, Powder) and QuietOtter (rf5-blind, stock)
- [x] runs finished, torn down (12.98 h / 13.21 h), teardown --verify clean; spend ~$475 + transfer
- [x] MC verification + results (§6)

## 6. Results (2026-12-04)

| | ILP fleet, Powder (GoldenFalcon) | rf5-blind, stock (QuietOtter) |
|---|---|---|
| modeled cost | $7.43/h | $13.23/h |
| client unavailability (5 s SLO) | 1.17e-4 (7,560 / 64.8 M) | 1.15e-4 (9,924 / 86.4 M) |
| prober (all regions) mean / worst partition | 1.20e-4 / 4.86e-4 | 1.12e-4 / 3.24e-4 |
| logs (leader + quorum) mean / worst partition | 2.22e-4 / 7.77e-4 | 2.33e-4 / 6.71e-4 |
| cause (logs) | elections only, 222 s; 56 elections | elections only, 202 s; 63 elections |
| emulator actions (stop / start), permanent | 14 / 12, none | 14 / 13, none |

Both runs share the run seed and slot names, so their planned-downtime schedules are identical (paired). No quorum was
lost in either run; all unavailability is leader-loss detection plus election after a kill: 11-17 s per outage
(TiKV's ~10 s election timeout), plus sub-second leader hand-offs. The client and prober measures miss up to the 5 s
request timeout of each outage (a probe sent in an outage's last ~5 s succeeds just inside it; GoldenFalcon: 190 s
of long outages, 104 s of failed probes), so the log measure is about twice the client one. The simulator's election
model (Exponential(0.2) in the fleet pipeline) should be checked against the measured 11-17 s.

Notes: the ILP fleet sits in 3 regions (3 load generators), rf5-blind in 4 (4). TiDB logs were 5-17 GB per node and
made collection take ~40 min: cap TiDB's log size for future runs.

MC verification (scripts/verify_live_placement.py, 65k runs per placement at 60x, catalogue hazard curves and the
measured Raft protocol -- the verification worker's sampler, not the fleet pipeline's exponential approximation, so
absolute nines differ from the ILP's prediction):

| | ILP fleet | rf5-blind |
|---|---|---|
| start placement (distinct 5-machine sets) | 4.460 nines (4 sets x 5 partitions) | 4.636 nines (19 sets) |
| end placement | 4.430 nines (20 sets) | 4.631 nines (20 sets) |
| replicas moved by repairs over the run | 50 of 100 | 51 of 100 |

The order matches the ILP's prediction (rf5-blind ahead by ~0.1-0.2 nines). Stops longer than max-store-down-time
(10 m) were repaired and repaired replicas stay where PD put them, so half the replicas moved in 12 h: Powder's
repairs cost the ILP fleet 0.03 nines of modeled availability, stock's cost rf5-blind 0.005.
