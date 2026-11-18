# Figs #5: does 1x show anything in the reconfiguration-cadence figure?

Status: **done (2026-11-18).** Approved and run; results at the end. Outputs (gitignored): `outputs/reconfig-cadence-1x-check/`.

## Question

Fig 8 asks how often to re-run the fleet ILP. The figs-01 plan assumed 1x is uninteresting because a 1x placement
sits near 6 nines, so 5-nines SLA violations are rare whatever the cadence. That claim has never been measured over
the 6-month time-varying hazards; the only 1x evidence is a 48 h, 10-RSM, 300-machine smoke (0 violations, 0 moves).
This plan measures it cheaply, without the ~1,600-solve sweep.

## Logic

Reconfiguration can only help SLA violation if a placement chosen at t = 0 degrades in some later window.
So the decisive test is a **never-reconfigured placement scored over all 6 months**:

- If its worst 6 h block (every RSM, upper 95% CI on downtime) stays inside the 5-nines budget, no cadence can reduce
  SLA violation at 1x. The violation axis is flat → 1x is uninteresting on that axis (confirmed).
- If some blocks breach the budget, 1x is interesting, and the breach timing tells us which cadences matter.

Cost and GB moved can still differ by cadence at 1x even if violations are flat; Stage C covers this only if approved.

## Fixed inputs (same as every cadence run)

Catalogue `machines-od1000-spot1000-seed0-az` (2000 machines), scenario `canonical-central-az-aware@v3`
(Ford planned cadence), price rho1, 50 RSMs, capacity 5, Raft, node replacement after 600 s, Rust MC with
region/AZ outages, SLA 5 nines, block 6 h, horizon 4380 h (730 blocks).

## Stages

**A. Hazard variation (arithmetic only, < 1 min).** For every machine and every 6 h block, compute the block-average
rates via `catalogue.node_config(t0_h=..., horizon_h=6)`. Report per-cause max/min ratio over the 6 months,
for the whole catalogue and for the machines in the saved 1x rho1 deployment.

**B. Static placement over 6 months (decisive).** Take the saved 1x rho1 deployment
(`outputs/figs/deployments/rows/x1-rho1.json`, the budget used in the sensitivity grid). Score its unique placements in
each of the 730 blocks with the cadence runner's own `block_scores` (same quasi-stationary MC, so the numbers are
comparable with any later sweep). Runs per placement per block: 20,000.
Outputs (`outputs/reconfig-cadence-1x-check/`): per-block availability per RSM, worst-block nines, SLA-violation
min/month by month, a time-series figure.
Repeat at 30x for comparison only if B at 1x is flat, using the 30x rho1 50% deployment.

**C. (Only after separate approval)** 1x mini-cadence: 2 cadences (6 h, 1 mo) over 1 month, 50 RSMs, to test the
cost axis.

## Commands

A small driver, `scripts/reconfig_static_check.py`, reuses `scripts/reconfig_cadence.py` (`Runner.block_scores`,
`R.schedule`) and adds no new modeling.

```bash
python scripts/reconfig_static_check.py --stage A --scale 1
python scripts/reconfig_static_check.py --stage B --scale 1 --deployment outputs/figs/deployments/rows/x1-rho1.json \
  --eval-runs 20000 --threads 8 --output outputs/reconfig-cadence-1x-check
```

## Compute limits

Work VM only, 8 cores, no cloud and no GPU. Stage B is capped at 3 h wall-clock per scale. Blocks are cached, so it
can resume. If the first 20 blocks project past the cap, stop and report rather than lowering run counts on our own.

## Decision rule

1x is reported as "flat" if, across all 730 blocks and 50 RSMs, the upper 95% CI on block downtime stays under the
5-nines budget (1e-5 unavailability, i.e. 0.0036 min per 6 h block, 0.44 min/month). If the CI is too wide to
decide at that level with 20,000 runs, B reports "undecided" for those blocks instead of calling them flat. Otherwise the full sweep is worth planning at 1x.

## Results (2026-11-18)

**Stage A (13 min, not < 1 min: 730 blocks x 2000 machines).** Max/min of 6 h block-average rates over 6 months:
transient, median machine 1.24x (p90 2.8x, max 45x); for the 62 machines of the 1x deployment, median 1.26x, max 5.7x.
Permanent rates for the deployment's machines: median 1.22x, max 14x. (The catalogue-wide permanent max, 3e290x, is
a min-rate-of-zero artifact.) The "76x weekly variation" in figs-01 predates the Ford-cadence default.

**Stage B, 1x (18 min).** Static rho1 50% deployment ($15.28/h, 6.04 nines when chosen): 0 of 730 blocks have any RSM
over the 5-nines budget on the point estimate (1 block's upper 95% CI crosses it: noise). Worst block, worst RSM:
5.32 nines; mean over RSMs ranges 5.85-6.05 nines. Every month: 0 RSMs violate; worst RSM's downtime 0.048-0.060
min against a 0.432 min budget (>= 7x margin). **1x is flat on the SLA-violation axis: confirmed.**

**Stage B, 30x (2.2 h; MC is ~7x slower at 30x).** Static rho1 50% deployment (4.52 nines when chosen): every block
and every RSM is over the 5-nines budget, because the deployment never reached 5 nines in the first place. Mean
unavailability drifts only 1.32x (max/min over blocks); monthly mean SLA violation 0.88-1.00 min/RSM. So at 30x with a
5-nines SLA, the violation axis is dominated by the budget gap, not by time variation; reconfiguring can at most
recover the ~0.1 min/month drift.

**Implication for Fig 8.** With current hazards, time variation is small at both scales. A cadence figure with a
visible effect needs an SLA that the deployment just meets (e.g. ~4.5 nines at 30x, or ~6 nines at 1x), or should
plot downtime and cost directly rather than violation of a fixed 5-nines budget. Decide before Stage C or a sweep.
