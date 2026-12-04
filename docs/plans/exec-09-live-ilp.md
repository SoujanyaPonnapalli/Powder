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

- [ ] fleet solve
- [x] local placement check: 8/8 on 2026-12-04 (outputs/tidb/local-placement-20261204T085745Z), after two fixes it found: region-only partition location labels (stock zone drift) and the majority rule against the rule count (Powder stalled growing RF 3 to 5)
- [ ] specs + dry-run cost
- [ ] launch both runs
- [ ] runs finished, torn down, verified
- [ ] MC verification + results
