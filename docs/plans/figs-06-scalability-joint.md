# Fig (scalability): optimizer cost vs savings at matched joint availability, 1 to 100k RSMs

Status: DONE for N = 1 to 1000 (2026-12-06). N = 3000 was not completed (see Results). Supersedes the untracked draft `figs-05-ilp-scalability-matched-rf5.md` (5 slots per
machine, N <= 1000, budget-grid matching on exact MC).

## User decisions (2026-12-04)
- Sweep the number of RSMs N from 1 to 10,000, and up to 100,000 if runtime permits.
- Capacity 500: a machine can hold replicas of up to 500 RSMs.
- No budget cap. The ILP finds the minimum-price deployment that is at least as available as `rf5-blind`. The
  earlier $15/h per 50 RSMs ratio no longer applies.
- The availability match uses the **joint** simulator (`powder/faults/joint_mc.py`).
  - If the ILP deployment's joint availability is below `rf5-blind`'s, tighten the product (per-RSM) bound and
    re-solve the ILP.
- Record the runtime of every component:
  - ILP solve
  - MC candidate generation
  - joint simulation
  - each re-ILP
- Both pricings: `rho0` (independent) and `rho1` (reliability-correlated).
- Monthly reconfiguration: compare one solve's VM cost with the savings per month.
- Run on a VM. The user waived pre-launch approval for this study.

## Pipeline (logic on main `aea1cd5`; driver `scripts/figs/scalability_joint.py`)
Settings, per (N, price), each run sequential:
- 1x fault rates.
- Catalogue tier `all`.
- Raft with Exp(0.2/s) elections.
- Node replacement after 600 s.
- Exactly as `scripts/pilot_fleet_frontier.py`.

1. **baseline**:
   - `rf5-blind` = `experiment_sizing.baseline(rf=5, cheap=False, seed=0)`.
   - Its product availability is the 500k-run exact MC per distinct placement.
   - Its joint availability is the **target**.
2. **candidates** (MC candidate generation), the default simplified pipeline:
   - 16 k-means clusters with a centroid-table machine score.
   - Gurobi knapsack fleets at {0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0} x `rf5-blind`'s $/h.
   - A covering plus 4 randomized packing passes per fleet.
   - `rf5-blind`'s placements are added as columns.
   - Exact MC (500k runs) on every candidate.
3. **ilp**:
   - `pilot_fleet_frontier.cost_tiebreak` with `cap_ppm = N (1 - target) 1e6`. This minimizes $/h subject to
     summed per-RSM unavailability <= N (1 - target), which is the product bound at the target.
   - Budget = `rf5-blind`'s $/h, so never costlier than the baseline.
   - Warm start from `rf5-blind`.
   - Guard against the winner's curse (`--min-batches 10`): every pick is re-scored in the round it is picked
     to 10 fresh-seed 500k-run batches (5M runs). The ILP re-solves on the updated means until all picks are fully
     re-scored (at most 200 rounds).
4. **joint**: the chosen deployment's joint availability.
5. **reilp**: if joint < target:
   - Set the cap to `N (1 - target) x (product unavail / joint unavail) x 0.95`. This assumes the deployment's
     joint/product ratio carries over to the next deployment.
   - Re-solve and re-score jointly.
   - If a re-solve is infeasible, back off geometrically halfway to the last feasible cap.
   - At most 3 re-ILPs.
   - If none matches, the point is drawn hollow (unmatched).

No caching: each configuration uses a fresh temp cache directory, deleted afterwards.

## Joint MC
- Each run is 30 days (the catalogue horizon, 720 h) on shared fault timelines. The exact (per-placement) MC uses the same 30-day horizon; the Markov screen is a steady-state solve.
- 5M runs per deployment (raised from 500k: rare long outages dominate, so a cheap RF3 placement had about
  50% s.e. at 400k runs), fixed seed (common random numbers between `rf5-blind` and the ILP deployments).
- Only distinct placements are simulated, with the user-RSM mean weighted by multiplicity. With no gate RSMs:
  - The mean over users is linear in per-user availability.
  - RSMs on the same machines have the same law.
  - So this is the same estimand, and the cost does not grow with N for repeated placements.
- No gate RSMs (main's default). Consequence: the joint mean has the same expectation as the product mean, so the
  gaps found are MC noise (different seeds, 500k runs each), not correlation.
- s.e. = spread of per-chunk (2,000-run) weighted means.

## Figure (`scripts/figs/render_scalability_joint.py`)
- One panel per pricing; log-log; x = RSMs.
- Blue: optimizer VM cost per solve, in $/month at monthly reconfiguration. Computed as optimizer wall seconds
  (candidates + exact MC + ILP + joint + re-ILPs) x VM $/h. The rf5-blind baseline scoring is not counted: it is
  the reference, not the optimizer.
- Orange: savings per month = (`rf5-blind` $/h - matched ILP $/h) x 730.
- A CSV with every component's wall seconds is written next to the figure.

## Outputs
- `outputs/figs/scalability/joint-matched/rows/<price>-n<N>.json`
- `scalability.{png,pdf,csv}`

## Results (VM c7i.48xlarge, 184 threads, $8.568/h; rows in `outputs/figs/scalability/joint-matched/rows/`)
Figure: `outputs/figs/scalability/joint-matched/scalability.{png,pdf,csv}`, rendered with `--vm-usd-per-h 8.568`.

| pricing | N | candidates | rf5-blind $/h | ILP $/h | ILP / rf5 | target nines (joint) | ILP joint | re-ILPs | screening s | ILP s | joint s | re-ILP + rejoint s | optimizer s | $/solve | savings $/month |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rho0 | 1 | 93 | 1.64 | 0.77 | 47% | 5.969 | 5.979 | 0 | 7 | 5 | 19 | 0 | 31 | 0.07 | 631 |
| rho0 | 3 | 199 | 2.10 | 0.64 | 30% | 5.952 | 5.997 | 0 | 11 | 10 | 19 | 0 | 41 | 0.10 | 1067 |
| rho0 | 10 | 536 | 2.44 | 0.60 | 25% | 5.951 | 6.025 | 1 | 22 | 7 | 15 | 26 | 70 | 0.17 | 1338 |
| rho0 | 30 | 760 | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 28 | 12 | 15 | 28 | 83 | 0.20 | 1357 |
| rho0 | 100 | 1265 | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 45 | 18 | 14 | 32 | 108 | 0.26 | 1357 |
| rho0 | 300 | 2262 | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 78 | 31 | 14 | 54 | 177 | 0.42 | 1357 |
| rho0 | 1000 | 17881 | 4.15 | 1.08 | 26% | 5.933 | 5.962 | 1 | 605 | 1133 | 28 | 294 | 2060 | 4.90 | 2245 |
| rho1 | 1 | 91 | 1.94 | 1.47 | 76% | 5.969 | 6.020 | 0 | 7 | 3 | 19 | 0 | 30 | 0.07 | 342 |
| rho1 | 3 | 197 | 2.35 | 1.43 | 61% | 5.952 | 5.962 | 0 | 12 | 4 | 14 | 0 | 31 | 0.07 | 669 |
| rho1 | 10 | 425 | 2.59 | 0.73 | 28% | 5.951 | 5.958 | 0 | 22 | 5 | 20 | 0 | 47 | 0.11 | 1357 |
| rho1 | 30 | 602 | 2.59 | 0.70 | 27% | 5.950 | 5.964 | 0 | 27 | 6 | 19 | 0 | 53 | 0.13 | 1375 |
| rho1 | 100 | 1042 | 2.59 | 0.70 | 27% | 5.950 | 5.964 | 0 | 47 | 11 | 20 | 0 | 78 | 0.19 | 1375 |
| rho1 | 300 | 1671 | 2.59 | 0.70 | 27% | 5.950 | 5.964 | 0 | 74 | 21 | 20 | 0 | 116 | 0.28 | 1376 |
| rho1 | 1000 | 15895 | 4.40 | 1.27 | 29% | 5.933 | 5.965 | 1 | 641 | 203 | 28 | 161 | 1033 | 2.46 | 2284 |

- Every point matched rf5-blind's joint availability at 24-76% of its cost (24-29% for N >= 10).
  - One solve costs at most $4.90 of VM time, against $600-2,300/month of savings.
- With the guard, picks' fresh-seed unavailability is within 1-6% of their screening batch. Before the guard
  (`outputs/figs/scalability/sweep1-screening-only/`, 1 batch, 500k joint runs) it was 74% at N=1000.
- ILP "ILP s" includes the guard's re-scoring; at N=1000 rho0 that is 97 Gurobi rounds (754 s Gurobi + 366 s MC).
- Scaling: candidates grow faster than N, at about 18 per RSM at N=1000 and 77 per RSM at N=3000 (231,847).
  - N=3000 rho0 took 3.0 h to screen and was still in the guarded ILP loop (231k columns) after 2.6 h, when the VM
    backstop terminated it. No row.
  - 10k and 100k are out of reach while every candidate gets exact MC. The lever is capping or subsampling
    candidates before screening, not compute.

## Run notes
- Speedups to main's code, bit-identical (tests/test_fleets_fast_paths.py):
  - `fleets.balanced_mix` is now O(N), was an O(N^2) brute force.
  - `fleets.pack_pass` bookkeeping is now incremental.
- Joint job serialized once per deployment: rebuilding it per chunk starved the engines at N=3000.
- The first rerun was lost: a saturated VM starved sshd and the backstop fired with the rows still on the box.
  Runs now leave 8 vCPUs free and fetch rows every 5 min.
- VM spend: about $94 (lost rerun, Dec 5) + $76 (Dec 6) + about $10 (first sweep).

## Capped Markov screening, rho0 to N=3000 (2026-12-06/07)
Figure: `outputs/figs/scalability/rho0-to-3000.{png,pdf,csv}`. It shows the full-screening rows (solid) and the
capped Markov rows (dashed, hollow markers).

Command:

```
render_scalability_joint.py --prices rho0 --rows2 outputs/figs/scalability/capped-markov/rows \
  --vm-usd-per-h 8.568
```

Settings for the capped run:
- `--candidate-cap 5000 --screen markov`: NO_ORPHANS for RF3/RF5, 500k MC for RF7.
- `--initial-bound product`.
- Picks re-scored to 5M MC runs; 5M joint runs.

| N | raw -> capped | Markov / MC screened | ILP $/h (vs rf5) | joint vs target | rounds / re-scored | screening s | ILP s | optimizer s | $/solve | savings $/month |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | 17,861 -> 5,019 | 2,766 / 2,253 | 1.24 (30%) | 5.979 vs 5.933 | 3 / 6 | 1,138 | 31 | 1,172 | 2.79 | 2,124 |
| 3000 | 231,330 -> 5,517 | 2,810 / 2,707 | 5.46 (44%) | 5.915 vs 5.911 | 81 / - | ~1,170 | ~775 | 1,960 | 4.66 | 5,081 |

- At N=1000 the capped run matches on the first ILP: 3 rounds, and 31 s of ILP instead of 1,133 s. It is 4 points
  dearer than full screening (30% vs 26%).
- Markov RF5 solves dominate the screening, at about 67 core-s each on the VM (18 core-s locally, single thread).
- rho1 at N=3000 and N=10k were stopped by user request; VM torn down and verified.

## Single-method rho0 run, N = 1 to 10^4 (2026-12-07): the paper figure
Rows: `outputs/figs/scalability/rho0-capped-es/rows/`.
Figure: `paper/figs/scalability/` (LazyLog style; `scripts/figs/export_scalability_gnuplot.py`, then
`gnuplot scalability.gp`).

Settings:
- `--candidate-cap 5000 --screen markov`: NO_ORPHANS for RF3/RF5, 500k MC for RF7.
- `--initial-bound product`.
- Picks re-scored to 5M MC runs.
- 5M-run joint MC, sharded at 250 placements per job.
- Matched within 0.05 joint nines, with early stop of the re-scoring rounds.

VM c7i.48xlarge, 184 threads, $8.568/h.

| N | raw cand. | screened (Markov) | rf5 $/h | ILP $/h | ILP/rf5 | target | joint | rounds | re-scored | screening s | ILP s | optimizer s | $/solve | savings $/mo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 92 | 93 (63) | 1.64 | 0.77 | 47% | 5.969 | 5.979 | 1 | 1 | 23 | 6 | 29 | 0.07 | 631 |
| 3 | 196 | 199 (148) | 2.10 | 0.64 | 30% | 5.952 | 5.997 | 1 | 1 | 37 | 5 | 43 | 0.10 | 1067 |
| 10 | 532 | 536 (339) | 2.44 | 0.60 | 25% | 5.951 | 6.025 | 1 | 1 | 107 | 5 | 113 | 0.27 | 1338 |
| 30 | 756 | 760 (503) | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 1 | 153 | 6 | 159 | 0.38 | 1357 |
| 100 | 1,261 | 1,265 (743) | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 1 | 262 | 5 | 267 | 0.64 | 1357 |
| 300 | 2,258 | 2,262 (1,230) | 2.44 | 0.58 | 24% | 5.950 | 6.025 | 1 | 1 | 461 | 6 | 468 | 1.11 | 1357 |
| 1000 | 17,861 | 5,019 (2,766) | 4.15 | 1.24 | 30% | 5.933 | 5.883 | 1 | 5 | 1134 | 23 | 1157 | 2.75 | 2127 |
| 3000 | 231,330 | 5,517 (2,810) | 12.42 | 5.34 | 43% | 5.911 | 5.899 | 5 | 47 | 1167 | 165 | 1331 | 3.17 | 5166 |
| 10000 | 1,130,652 | 12,216 (3,257) | 38.94 | 24.10 | 62% | 5.928 | 5.911 | 9 | 146 | 1145 | 574 | 1718 | 4.09 | 10834 |

- Every point is within 0.05 joint nines of rf5-blind, with no re-ILPs. At N=1000 it is exactly at the edge (-0.050).
- The cap's screened set includes rf5-blind's placements: 7,216 of the 12,216 at 10k.
- The optimizer cost grows from $0.07 to $4.09 per solve, while savings grow from $631 to $10,834 per month.
  - ILP/rf5 rises from 24% (N <= 300) to 62% at 10k: the 5k cap keeps 0.4% of the 1.13M raw candidates.
- Not counted as optimizer time: rf5-blind's joint reference at 10k took about 1.8 h (7,216 placements x 5M runs).
- An OOM at 10k (1.08 GB joint job JSON per run block) was fixed by sharding (commit 44d349c).
- VM spend for this run: about $40, including the lost first 10k attempt.

## On-demand only, rho0, N = 1 to 10^4 (2026-12-07)
User request: rerun the whole sweep without spot VMs. Both `rf5-blind` and the ILP draw from the on-demand catalogue
(`--tier ondemand`). The optimizer VM was on-demand in both runs. All other settings match the spot-allowed run above.

Command:

```
scalability_joint.py --num-rsms 1 3 10 30 100 300 1000 3000 10000 --prices rho0 --tier ondemand \
  --candidate-cap 5000 --screen markov --mc-threads 184 --gurobi-threads 184 \
  --output outputs/figs/scalability/rho0-ondemand
```

Rows: `outputs/figs/scalability/rho0-ondemand/rows/`. Data: `paper/figs/scalability/data/rho0-ondemand.dat`
(export with `--name rho0-ondemand`).

Figures, both from `scalability.gp`:
- `paper/figs/scalability/scalability-rho0-ondemand.eps`, with the same key as the main figure.
- `scalability-compare.eps`, with key `scalability-compare-key.eps` and caption `scalability-compare-figure.tex`.
  The spot-allowed run is solid with filled markers; on-demand only is dashed with hollow markers.

| N | raw cand. | Markov-scored | rf5 $/h | ILP $/h | ILP/rf5 | target | joint | rounds | re-scored | Markov s | ILP s | optimizer s | $/solve | savings $/mo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 31 | 26 | 2.91 | 2.28 | 78% | 6.024 | 6.030 | 1 | 1 | 14 | 5 | 22 | 0.05 | 460 |
| 3 | 96 | 81 | 3.94 | 2.25 | 57% | 6.024 | 6.026 | 1 | 1 | 17 | 4 | 25 | 0.06 | 1237 |
| 10 | 179 | 141 | 4.43 | 2.21 | 50% | 6.022 | 6.028 | 1 | 1 | 24 | 5 | 34 | 0.08 | 1621 |
| 30 | 252 | 205 | 4.43 | 2.18 | 49% | 6.022 | 5.999 | 1 | 2 | 42 | 7 | 53 | 0.13 | 1644 |
| 100 | 309 | 253 | 4.43 | 2.18 | 49% | 6.021 | 5.999 | 1 | 2 | 66 | 7 | 78 | 0.19 | 1644 |
| 300 | 350 | 292 | 4.43 | 2.18 | 49% | 6.021 | 6.001 | 1 | 1 | 82 | 5 | 93 | 0.22 | 1644 |
| 1000 | 6,332 | 3,290 | 6.69 | 3.98 | 60% | 5.999 | 6.013 | 1 | 5 | 1097 | 20 | 1186 | 2.82 | 1977 |
| 3000 | 124,032 | 3,022 | 17.40 | 11.05 | 64% | 5.991 | 6.003 | 1 | 8 | 1033 | 20 | 1137 | 2.71 | 4637 |
| 10000 | 710,154 | 3,583 | 59.73 | 35.96 | 60% | 5.971 | 5.990 | 1 | 29 | 905 | 41 | 1033 | 2.46 | 17351 |

At N=10k the cap kept 7,197 candidates: 3,583 Markov-scored and 3,614 scored by exact MC.

- Every point matched within 0.05 joint nines on the first ILP round, with no re-ILPs. Five of the nine are at or
  above the target.
- For N >= 10, the ILP costs 49-64% of rf5-blind's cost with on-demand only, against 24-62% with spot allowed. Spot
  gives the ILP more cheap, unreliable machines to mix.
  - In absolute terms, on-demand saves more at N >= 10. At 10k it saves $17.4k/month against $10.8k, because the
    on-demand baseline itself costs more ($59.73/h against $38.94/h).
- The on-demand catalogue has fewer machine types, so it produces fewer raw candidates (710k against 1.13M at 10k).
  - The optimizer is cheaper at every N: $0.05-2.82 per solve, against $0.07-4.09.
  - Markov RF5 screening is still about 90% of the optimizer time for N >= 1000.
- Not counted as optimizer time: rf5-blind's joint reference took 1,765 s at 10k (2,197 placements x 5M runs).
- VM spend: about $16 of compute (1.84 h at $8.568/h), plus setup and idle time. The VM is torn down and verified
  terminated.
