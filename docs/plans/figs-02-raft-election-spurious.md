# Proposed experiment: Raft election timeout with spurious stalls

**Status: COMPLETE — sweep, figure and cleanup verified (2026-11-18).** The user accepted Pareto durations
for now and said to proceed, after authorizing a 32-core compute VM. Implementation: `0df7486`.
No live TiDB deployment or stall-injection calibration was performed. Results remain conditional on the
explicitly assumed stall process; they are not production-calibrated measurements.

Date: 2026-11-17. Topic branch: `raft-election-spurious-1x`, created from local `main` at `40b86b0`.
The implementation removes the unjustified 10 s default truncation. Approved assumptions are unbounded
Pareto(50 ms, alpha=1.5), extra stall rates 1/leader-day and 1/leader-hour, and the grid/metric below.
Tests and bounded smoke validation precede the final sweep; no sweep estimates are results until validated.

## 1. Question and scope

At **1x canonical fault rates**, how does changing the Raft election timeout from **5 ms to 60 s** affect:

1. Mean RSM **protocol time availability**, including residual stalls and the spurious elections they cause?
2. Failure-driven and spurious leader-election rates per RSM-day?

Use two additional stall-arrival rates, holding the duration distribution fixed. The study is a controlled
what-if, **not** a claim that these two rates describe production, or that the shortest timeout is deployable.
No 30x sweep, fleet re-optimization, or new TiDB deployment is included. Subsequent user feedback authorizes
a **32-core compute VM** for the study; see Section 9. Pareto and execution were subsequently approved.

## 2. Exact proposed inputs

| Input | Proposed value |
|---|---|
| Fault-rate multiplier | **1x only** |
| Saved placement snapshot | `outputs/figs/deployments/rows/x1-rho1.json`, `new_ilp["0.5"]` |
| Deployment | 50 RSMs, 10 unique placements, 62 distinct machines; RF 5 x 20 and RF 7 x 30 |
| Prices | rho1; prices and placements do not change across timeouts |
| Fault scenario | `scenario/canonical-central-az-aware@v3`, with the current Ford planned-downtime cadence |
| Catalogue | `data/fault_library/catalogue/machines-od1000-spot1000-seed0-az.json.gz` |
| Node replacement timeout | 600 s, unchanged |
| Initial condition / MC horizon | Healthy start / 24 h |
| Final MC sample count | 500,000 runs per unique placement and timeout |
| Vote-round duration | **100 ms**, an assumption retained from the existing study |
| Timeout grid, seconds | **0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60** |
| Additional residual-stall rates | **Low: 1 per leader-day. High: 1 per leader-hour** |
| Residual-stall duration shape | Pareto minimum 50 ms, shape alpha = 1.5; no artificial upper cutoff; assumed, not fitted |
| Independent packet-loss diagnostic | Per-heartbeat loss p = 0.001; heartbeat interval h = T/5; fixed assumptions |

The two arrival rates differ by **24x**, not by duration severity. They refer to stalls experienced by the
current leader, **not** all replicas' stall counts summed together, and **not** a fixed election rate.
The resulting spurious-election rate depends on T.

Record the placement file's SHA-256, the actual placements and multiplicities, scenario ID, seeds, and model
parameters in the output. Reuse the stable per-placement seeds across T, but do not assume event trajectories
remain perfectly paired when event ordering changes.

The saved placements predate the current cadence update. Re-score these fixed placements under the current
canonical scenario; do not describe them as newly optimized for it. Existing election JSON points to a mutable
sensitivity-row path, so do not reuse its MC values as if their provenance were sufficient for this rerun.

## 3. Availability: proposed definition and equations

### 3.1 Count downtime consistently

Use **protocol time availability**: every second without service counts, whatever caused it.
The old calculation counts MC failure downtime in full but subtracts a 5 s client SLO from analytic stalls.
That suppresses stall effects for short T and mixes two different availability definitions.

For this figure, remove that asymmetric grace period. A request-success metric with a 5 s deadline and retries
would require applying the same request-start/deadline accounting to **both** failure and stall timelines;
that is not part of this run.

The deployment statistic remains the **mean of the 50 RSM availabilities**, not the probability that all RSMs
are simultaneously available, and not end-to-end multi-shard transaction availability.

### 3.2 Failure-only baseline

For each unique placement p and each timeout T, run the current Rust MC with election duration
`Uniform(T, 2T) + 0.1 s`. It supplies failure-only availability A_MC,p(T), its sampling SE, and failure-driven
election count. Keep node replacement, region/AZ outages, placements and fault multiplier fixed.

### 3.3 Extra stalls and spurious elections

Let lambda be one of the two assumed extra stall rates, D ~ Pareto(0.05 s, 1.5), and
U ~ Uniform(T, 2T) an **effective** follower timeout. The event class is a residual, non-crash, non-reboot
leader-processing/transport interruption while the base process is otherwise up; exclude outages already
represented by the baseline, planned maintenance and regional incidents.

Proposed blocked-time rule:

- If D <= U: no election; the stall blocks service for D.
- If D > U: an election starts; service returns after U + V, where V = 0.1 s.
- Once a campaign starts, do not assume it disappears for free just because the old leader resumes.

Consequently:

```
p_timeout(T) = E_U[P(D > U)]
spurious_elections_per_second(T) = lambda * p_timeout(T)
b(T) = E_U[E[min(D, U)] + V * P(D > U)]
A_extra_stalls(T) = exp(-lambda * b(T))
```

The last expression is the coverage probability for independent stationary Poisson interruption intervals.
This is an explicit approximation to a live Raft process, not a joint simulation of campaigns and faults.
It counts **the original stall plus any campaign interruption**, not merely the election counter.

**No canonical 10 s pause cutoff is assumed.** The source review found that the cloud profile carrying the
Azure pause contribution was removed on 2026-10-27; current canonical scenarios can include both full-Ford
and >=15-minute Ford variants. Duration alone therefore does not prove disjointness. This proposal adds a
counterfactual residual event class, rather than counting baseline restart/reboot gaps again. An unbounded
Pareto is not itself evidence that real-world events are disjoint: calibration must classify and exclude
baseline incidents. If that cannot be done, report overlap bounds instead of claiming calibrated additive
availability. Any later duration truncation must be justified, fixed across T, and separately approved.

### 3.4 Independent heartbeat loss

Retain the existing independent-packet-loss idea as a clearly labeled, uncalibrated approximation. With
pre-vote/check-quorum, one isolated follower must not automatically evict a healthy leader. Use a majority
of **all voters** missing the heartbeat window, rather than only the number of followers needed to help a
healthy leader commit. Average over the randomized timeout, not just its lower bound. Specifically, for
n replicas, m = n - 1 follower links, q = floor(n/2) + 1, h = T/5 and packet-loss probability p_loss:

```
r_loss(T, n) = (1/h) * mean over k in {6,7,8,9,10} of
              sum over j=q..m [C(m,j) * (p_loss^k)^j * (1 - p_loss^k)^(m-j)]
```

Here k = ceil(U/h); exact grid endpoints have zero probability under continuous U.
If r_loss(T, n) is that approximate spurious-election rate, include a vote-round interruption
per event in each placement's uptime factor:

```
A_p,scenario(T) = A_MC,p(T) * exp(-lambda * b(T) - r_loss(T, p) * V)
```

The loss-window calculation is a rare-event / overlapping-window approximation, not a model of TCP,
correlated network loss, or real WAN jitter. Keep it separately identifiable in JSON/CSV rather than hiding it
inside the two stall-rate assumptions. Its magnitude will be reported, not assumed from the outset.

**Important timing qualification:** h = T/5 co-varies heartbeat cadence with T. This is an idealized Raft-timing
sweep, not a claim that changing only TiKV's election-timeout ticks yields all these configurations.

### 3.5 Aggregation and uncertainty

Apply the overlay to **each placement before averaging**, because heartbeat-loss susceptibility depends on RF.
Repeated placements share one MC estimate: use their full multiplicity when propagating its SE.

Report both failure-only and combined availability, nines, downtime seconds/day, election counts, and 95% MC
intervals. These intervals are **conditional on fixed model parameters**; they do not include uncertainty in
stall rates, duration tails, correlation, vote RTT or model structure. Do not present them as empirical accuracy
bounds, or a zero-event sample as proof of perfect availability.

## 4. What this model cannot establish

- **5–100 ms is an idealized region with the assumed 100 ms vote round.** Split votes, election retries and
  ordinary heartbeat transport delay are not modeled. Shade/label it, and do not recommend a timeout there
  based on this curve alone. Realistic behavior there needs measured broadcast times and protocol replay.
- One effective U does not model all follower timers, their order statistics, pre-vote messages, or campaign
  cancellation in detail. The blocked-time rule is a declared modeling choice, not a Raft implementation theorem.
- Independent residual stalls omit shared-host pauses, correlated network bursts and load/election feedback.
- A default minimum 50 ms omits shorter scheduler/network jitter. This matters particularly for millisecond T.
- Extra residual stalls are assumed additional to the existing library model. Merely fitting a second tail over
  all observed outages would double-count some faults.
- The mean-RSM metric is not whole-fleet or transaction availability, even where RSMs share physical machines.

## 5. How to learn realistic stall behavior

This is a **separately approved calibration study**, not an implicit addition to the MC run.

1. **Inspect existing traces first.** Look for high-resolution heartbeat/commit gaps, Raftstore scheduling,
   RocksDB WAL/fsync tails, CPU scheduling pauses, and inter-region RTT/loss during representative workload.
   TiKV is Rust: do not assume JVM-style GC is its main pause mechanism. WAL latency can stop commits while
   heartbeats continue; do not equate every slow fsync with a missed heartbeat.
2. **Measure actual timer-resetting gaps, not every slow RPC.** Record follower **processing** of heartbeat or
   AppendEntries messages that reset its election timer, plus leader scheduled/enqueued/sent work, Region/term,
   actual randomized deadlines, campaigns, successful leader changes, commit gaps and client outcomes. Use
   local monotonic durations and account for cross-host clock offsets. A single delayed follower, leader send
   timestamp, or PD/store heartbeat is insufficient. Continue observing a host after leadership loss so long
   stalls do not disappear from the duration tail.
3. **Keep event durations and exposure.** For each host/load cohort, retain stall start/end, censoring, leader
   exposure hours, placement/region, contemporaneous load, and whether a real failure was already accounted for
   by the canonical model. Count shared-host incidents once for arrival-rate uncertainty, not once per shard.
4. **Replace the assumed tail with an empirical exceedance curve.** Estimate lambda as incident count divided by
   leader exposure; estimate P(D > u) from durations, then integrate over U for each T. Preserve two low-/high-stall
   cohorts so the two rates have an operational interpretation. Include host/day-clustered uncertainty.
5. **Collect enough events, not merely 24 h.** About 100 independent Poisson events give a roughly +/-20% 95%
   rate interval. At one event per leader-day that needs about 100 leader-days of exposure; many Regions on the
   same host do not supply independent observations. Tail probabilities need substantially more observations.
   If no events exceed a threshold, report an exposure-based upper bound, not a measured rate of zero.
6. **Validate using trace replay / controlled injection later.** Replay measured residual stalls under low and
   high representative load; compare actual spurious elections, commit-unavailable time and request failures.
   Get separate authorization before starting or extending AWS resources or injecting pauses into a live system.

Ordinary scrape snapshots or leader-change counters alone cannot reconstruct a 5 ms duration tail. We need
per-event timestamps or suitably fine-grained histograms, and healthy-period data as well as incident logs.
The present 1/day and 1/hour choices are **sensitivity endpoints until this calibration exists**.

## 6. Approved execution stages

### A. Finish implementation and validate correctness

After this plan is approved:

- Reconcile the implementation sketches with the approved model and source/overlap findings.
- Add `tests/test_figs_election_timeout.py` covering:
  - Pareto survival and integrated blocked duration, including a zero-event baseline;
  - alpha = 1 and ordinary alpha > 1 cases;
  - vote-round cost when a stall outlasts U, even if it ends during the campaign;
  - zero stalls/loss restoring the MC baseline, bounded composition, transformed confidence intervals;
  - RF-dependent heartbeat-loss majority logic;
  - repeated-placement weighting and pre-aggregation overlay application;
  - exactly two scenarios with identical duration shape; 1x-only input validation;
  - 5 ms/60 s endpoints, valid finite CLI parameters, and JSON/CSV/renderer round-trip.
- Run the focused tests, then build the Rust release engine from the checked-out source.
- No optimizer run is needed.

The implementation now uses the approved unbounded Pareto default. Focused and neighboring regressions,
release build, bounded local smoke run, and PNG/SVG rendering passed before cloud launch. Representative
validation commands (see Section 10 for outcomes):

```bash
PY=/home/ubuntu/.cache/powder/venv/bin/python
"$PY" -m pytest -q tests/test_figs_election_timeout.py
cargo build --release --manifest-path rust/Cargo.toml
```

### B. Small smoke/timing run, not publishable results

Use the same 1x deployment and both analytic scenarios, but only 3 timeouts and 2,000 MC runs:
**3 x 10 x 2,000 = 60,000 simulated RSM-days**. Use at most 4 single-threaded placement workers, with a
2-minute wall-clock cap. Check JSON/CSV structure, nonzero stall contribution below 5 s, valid confidence
bounds, progress/timing and rendering. Treat every smoke estimate as unpublishable.

```bash
timeout --signal=TERM --kill-after=10s 2m \
  /home/ubuntu/.cache/powder/venv/bin/python scripts/figs/election_timeout.py \
  --row outputs/figs/deployments/rows/x1-rho1.json --budget 0.5 \
  --timeouts-s 0.005 0.1 60 --runs 2000 --horizon-h 24 --threads 4 \
  --stall-rates-per-h 0.041666666666666664 1 \
  --stall-min-s 0.05 --stall-alpha 1.5 \
  --vote-round-s 0.1 --packet-loss 0.001 \
  --output outputs/figs/whatif/election_timeout-1x-spurious-smoke.json
```

**Gate:** if correctness checks fail or timing projects beyond the final budget, stop and report. Do not
silently scale up runs, rent a VM, or change the model. A tiny smoke run is not a useful bound on rare-event
statistical error; it is only a correctness/performance gate.

### C. Final sweep

Only after stage A/B succeeds, run **14 timeouts x 10 unique placements x 500,000 = 70,000,000 MC runs**,
each with a 24 h horizon. The two stall scenarios are analytic overlays on the same 140 MC estimates,
**not two additional MC sweeps**.

Updated compute authorization: use a **32-core compute VM**, with up to **32 single-threaded placement workers**
and a proposed **30-minute sweep wall-time cap** (up to about 16 simulation CPU-hours, plus coordination overhead).
Selected instance: **c7i.8xlarge, 32 vCPUs / 64 GiB, us-west-2**. AWS Pricing GetProducts on 2026-11-17
quotes **$1.428/hour** for shared Linux on-demand (SKU `6GE2K4P5PWR4KD7J`); 40 GB gp3 and public IPv4 cost
extra. Use a **60-minute instance self-termination backstop**, a 12-minute setup cap, and the 30-minute
sweep cap. Normal cleanup fetches outputs and terminates/deletes this run's resources immediately; the full
backstop is at most $1.428 of compute, excluding small storage/network/address charges. Upload only the
committed study snapshot; no Gurobi license is required or copied. The user has approved Pareto and proceeding.
No TiDB deployment is included. The old JSON records 416 s for its own 140 placement/timeout jobs on the prior
setup; that is historical context, not a runtime promise. If the agreed cap is insufficient, return to the user.

Reproducible lifecycle command: `bash infra/cpu/election_timeout.sh`. This reuses `cpu_vm.sh`, creates a unique
Handle, refuses pre-existing VM state, uploads a `git archive` snapshot, builds Rust with `--locked`, runs focused
remote tests, pins NumPy/SciPy/PyYAML/pytest, records command/checksums/runtime provenance, runs the exact sweep
below with 32 workers, fetches outputs, and tears down under an EXIT trap. It does not touch other handles.
Rendering is local with Matplotlib 3.10.8. The direct Python command below is equivalent; on the compute VM
its interpreter is `powder-repo/.venv/bin/python`.

```bash
timeout --signal=TERM --kill-after=10s 30m \
  /home/ubuntu/.cache/powder/venv/bin/python scripts/figs/election_timeout.py \
  --row outputs/figs/deployments/rows/x1-rho1.json --budget 0.5 \
  --timeouts-s 0.005 0.01 0.02 0.05 0.1 0.2 0.5 1 2 5 10 20 30 60 \
  --runs 500000 --horizon-h 24 --threads 32 \
  --stall-rates-per-h 0.041666666666666664 1 \
  --stall-min-s 0.05 --stall-alpha 1.5 \
  --vote-round-s 0.1 --packet-loss 0.001 \
  --output outputs/figs/whatif/election_timeout-1x-spurious-v2.json

/home/ubuntu/.cache/powder/venv/bin/python scripts/figs/render.py election \
  outputs/figs/whatif/election_timeout-1x-spurious-v2.json
```

### D. Inspect and report before treating results as final

- Separate panels: combined availability for the two stall rates (failure-only baseline in gray), and
  failure/spurious elections per RSM-day. Use a log x-axis labeled in ms/s.
- Export JSON, CSV, PNG and SVG under the new `election_timeout-1x-spurious-v2` stem. Preserve existing
  `election_timeout.*` until the revised results have been inspected.
- Show conditional MC uncertainty, distinguish the assumed rates, and mark the sub-vote-RTT region.
- Do not draw a fabricated positive floor for zero spurious events on a log scale.
- Inspect the rendered figure for overlap/labels and compare the table against the equations.
- Report any apparent optimum as **model-conditional**, especially near the shortest plausible election time.
- Update this plan with the observed runtime, exact command/provenance, tests and limitations. Commit only the
  study's code/tests/plan/results after validation, using the repository's required author. Do not push.

## 7. Read-only evidence review: findings and limits

**No inspected source measures an AWS/TiKV residual-stall rate of 1/day or 1/hour, a 50 ms lower bound,
or a Pareto shape of 1.5.** Those remain explicit sensitivity assumptions, not empirically narrowed rates.
The following sources motivate the mechanisms and measurement plan, not the numerical parameters.

| Evidence | What it supports | What it does not establish |
|---|---|---|
| [etcd operational FAQ](https://etcd.io/docs/v3.6/faq/#what-does-the-etcd-warning-failed-to-send-out-heartbeat-on-time-mean) | Delayed heartbeats / spurious elections from CPU, disk or network problems | Stall-arrival rate per leader-hour or a duration law |
| [TiKV alert rules](https://docs.pingcap.com/tidb/stable/alert-rules/) | Blocked Raftstore ready/tick processing and Raft I/O can accompany leader drops | That every WAL/fsync stall suppresses heartbeat processing, or a production frequency |
| [TiKV v8.5 configuration](https://docs.pingcap.com/tidb/v8.5/tikv-configuration-file/) | Default heartbeat cadence is 2 s; actual timing configuration matters | Observability of a 50 ms component pause from normal heartbeat spacing alone |
| [Azure maintenance documentation](https://learn.microsoft.com/en-us/azure/virtual-machines/maintenance-and-updates#maintenance-that-doesnt-require-a-reboot), existing `azure-vm-docs#pause-18mo` source, V | Qualified provider descriptions of maintenance/live-migration pauses | AWS rates, all-cause scheduler/network tails, or an event-count/exposure dataset |
| [Ford OSDI'10](https://www.usenix.org/legacy/event/osdi10/tech/full_papers/Ford.pdf), existing `ford10` source records, V | Node restart/reboot duration and rate heterogeneity; some events are short | Live-leader scheduling/WAL/transport pause frequencies or the proposed Pareto shape |
| [Huang et al., Gray Failure, HotOS'17](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/06/paper-1.pdf), external primary case study | Partial/path-specific failures can evade generic health signals | A transferable per-leader stall-arrival rate |

### Canonical overlap correction

The old design at `docs/plans/exec-01-canonical-failure-data.md:459,537` described folding long pauses into
transients. Its later progress note at **line 895** says the cloud-specific profile, including the Azure pause
bound, was removed on 2026-10-27. `docs/plans/exec-01b-machine-catalogue.md:58` confirms the pause source is
not used. `data/fault_library/scenarios/az-aware@v3.json` lists both full-Ford and ge15min variants.
Thus a blanket "all pauses above 10 s are already in MC" claim would be wrong.

The proposed correction is the fixed **cause-based residual event class** in Section 3, not a timeout-dependent
cutoff or a claim that all short transients are absent. Separate natural-arrival calibration from controlled
injection: injection can test the response to a known stall, but cannot estimate how often nature produces it.

For one successful change at most per episode, the measured rate is approximately
`24 * lambda_per_h * P(actual leader change | episode, T)` per leader-day. If one episode causes repeated
campaigns, use its expected campaign count instead. Timer phase, continued AppendEntries resets, pre-vote and
quorum reachability all matter: actual leader-change probability is not automatically `P(D > T)`.
Keep term increments, campaigns, successful leader changes and client-visible unavailable time separate.

## 8. Approval checklist

- [x] Inspect existing code, result provenance and fixed placement snapshot.
- [x] Write the exact proposed model, grid, commands, stages and compute limits.
- [x] Finish read-only source/pause-overlap notes; correct the unjustified 10 s-cutoff premise in this plan.
- [x] **User approves the model/metric, the two rate assumptions and execution scope** (2026-11-17: Pareto is fine for now; proceed).
- [x] Finalize code and add/run tests; build release binary.
- [x] Run and inspect the bounded smoke/timing check.
- [x] Run the bounded 500k-run sweep.
- [x] Inspect figure/table and document findings; results committed with this record; no push.

## 9. Subsequent discussion: duration law and compute authorization (2026-11-17)

### Duration-law discussion, followed by approval

The user questioned the Pareto choice and noted lognormal network latency. Clarification:

- The original proposal uses a Poisson **arrival** process, hence exponential time between stall onsets.
- Pareto describes **stall duration**, not time between stalls. It was an inherited sensitivity assumption,
  not an evidence-based fit. Its power-law tail can materially shape the availability curve.
- Raw network/RPC latency and gaps between **follower-processed timer-resetting messages** are different
  observations. The latter combine scheduling, network and receiver-processing delays and their correlations.
- Prefer an empirical duration/gap distribution. If data are insufficient, the current recommendation is an
  explicitly assumed **lognormal** duration law, with its median and a tail percentile (e.g. p99) specified
  for review and held fixed across the two stall-arrival rates. Neither that law nor numerical parameters
  have been approved or calibrated. Poisson arrivals also remain an assumption, not evidence of no burstiness.

The user subsequently accepted **Pareto for the time being and authorized proceeding**. Thus the approved
baseline remains Pareto(50 ms, 1.5), unbounded, with both rates sharing that duration law. Lognormal/empirical
calibration is future work, not an additional sweep. The caveats about the unsupported tail remain.

### Larger compute VM authorized, not launched

The user explicitly authorized a **32-core VM** to accelerate the eventual sweep. Record that authorization;
there is no need to ask again whether a larger compute VM is permissible. Select and document the exact
instance/price and cleanup bounds as part of the final execution details. This changes the earlier local-only
compute restriction; it does not authorize additional experiment dimensions or a TiDB deployment. The later
acceptance of Pareto resolves the duration-law gate for this what-if, but does not make it empirically calibrated.

## 10. Execution record

### Preflight (2026-11-17)

- `cargo build --release --manifest-path rust/Cargo.toml`: passed.
- Local tests: **63 passed**, including 44 focused cases (42 analytic/CLI/data tests and 2 renderer round trips)
  plus 19 neighboring MC/election regressions. Command:
  `python -m pytest -q tests/test_figs_election_timeout.py tests/test_raft_markov_election_rate.py tests/test_mc_episodes.py tests/test_mc_joint.py tests/test_mc_candidate_scoring.py`.
- `bash -n infra/cpu/election_timeout.sh` and `git diff --check`: passed.
- Bounded smoke: 60,000 MC runs completed in about **3 s**; JSON/CSV and PNG/SVG generated and inspected.
  Smoke files use the `election_timeout-1x-spurious-smoke` stem and are not publishable estimates.
- Initial rendering failed because Matplotlib 3.9.4's path copying recurses under Python 3.14. Upgrading the local
  plotting environment to **Matplotlib 3.10.8** resolved it. No model changes were made for this environment fix.
- Blue/orange palette validated against the white paper-figure surface; separate markers/line styles and CSV
  provide non-color identity/value channels.
- At the preflight checkpoint, the cloud sweep had not launched. Source commit, exact command, binary/input
  checksums and environment are retained under `outputs/figs/whatif/election-timeout-v2-logs/`.

### Full sweep and cleanup (completed 2026-11-18 UTC)

- Runner: `bash infra/cpu/election_timeout.sh`; committed source snapshot **`0df7486937f0906b2581625de6843915737ece06`**.
- VM: c7i.8xlarge, **32 vCPUs**, 64 GiB, us-west-2d. Sweep started 2026-11-17 23:55:43 UTC.
- **140 placement/timeout estimates x 500,000 = 70,000,000 runs**, each with a 24 h horizon.
  Both rate scenarios reuse these estimates. Sweep elapsed time: **303.796 s** (about 5.1 minutes).
- Remote focused tests: **42 passed, 2 skipped**. Only the two renderer cases skipped because Matplotlib was
  intentionally not installed on the compute VM; both renderer cases passed locally within the 63-test suite.
- Runtime: Python 3.12.3, NumPy 2.3.5, SciPy 1.16.3, PyYAML 6.0.3; Rust 1.100.0, locked Cargo dependencies.
- Output assertions passed; local post-fetch script/catalogue/placement SHA-256 checks matched the recorded inputs.
  PNG/SVG rendered locally with Matplotlib 3.10.8 and visually inspected.
- VM launched 23:53:59 UTC; termination requested 00:00:50 UTC (about 6 min 51 s after launch).
  At the quoted $1.428/hour, that interval is **about $0.16 of compute**, not a billing receipt; storage,
  public IPv4 and any transfer are additional. No running resources were left while awaiting user review.
- Independent verification at **2026-11-18 00:02:37 UTC** confirmed the instance **terminated**, and **zero**
  live instances, VPCs, subnets, route tables, internet gateways, security groups, key pairs, ENIs or volumes
  with this run's Handle. Other handles were not touched. Evidence: `election-timeout-v2-logs/cleanup-verification.json`.

### Results: protocol time availability

All nines below are **mean-RSM protocol time availability**, not 5-second request-deadline success.
Stalls count even when they end before triggering an election. The same assumed, unbounded Pareto duration
law (minimum 50 ms, alpha 1.5) is used at both arrival rates.

| Timeout | Failure-only nines | Low: 1 stall/leader-day | High: 1 stall/leader-hour | Low downtime s/day | High downtime s/day |
|---|---:|---:|---:|---:|---:|
| 5 ms (idealized) | 7.284 | 5.887 | 4.524 | 0.1120 | 2.5845 |
| 10 ms (idealized) | 7.273 | 5.859 | 4.495 | 0.1196 | 2.7646 |
| 20 ms (idealized) | 7.252 | 5.807 | 4.442 | 0.1348 | 3.1248 |
| 50 ms (idealized) | 7.193 | 5.818 | 4.456 | 0.1313 | 3.0231 |
| 100 ms (vote-RTT boundary) | 7.111 | 5.862 | 4.506 | 0.1188 | 2.6978 |
| 200 ms | 6.982 | 5.840 | 4.491 | 0.1249 | 2.7906 |
| 500 ms | 6.734 | 5.785 | 4.455 | 0.1416 | 3.0316 |
| 1 s | 6.497 | 5.733 | 4.432 | 0.1597 | 3.1986 |
| 2 s | 6.232 | 5.663 | 4.413 | 0.1878 | 3.3418 |
| 5 s | 5.857 | 5.518 | 4.390 | 0.2619 | 3.5226 |
| 10 s | 5.564 | 5.357 | 4.369 | 0.3800 | 3.6956 |
| 20 s | 5.267 | 5.149 | 4.338 | 0.6130 | 3.9678 |
| 30 s | 5.092 | 5.010 | 4.311 | 0.8451 | 4.2173 |
| 60 s | 4.793 | 4.749 | 4.243 | 1.5398 | 4.9347 |

At 10 s the conditional 95% MC intervals are **[5.3527, 5.3609]** nines (low) and **[4.3684, 4.3692]**
(high). They do not include uncertainty in the stall law/rate, vote RTT, or approximation. The JSON/CSV retains
all unrounded estimates, intervals, component contributions and per-placement values.

Interpretation:

- Adding the stall process materially lowers availability relative to failure-only MC. At 10 s, low/high
  stalls give approximately **0.38 / 3.70 seconds of downtime per RSM-day**.
- Failure-driven elections stay near **0.01544/RSM-day** across the grid. At 5 ms every modeled stall triggers
  an election (1/day or 24/day); at 10 s the modeled stall-driven rates fall to **0.000207 / 0.004971 per day**.
  Fewer elections do not remove the downtime from the original stalls themselves.
- The independent-heartbeat-loss approximation contributes at most **2.765e-47 elections/RSM-day** under
  these assumptions. That says nothing about correlated loss, retransmission bursts or ordinary WAN jitter.
- The sampled maximum is at 5 ms, **inside the explicitly idealized sub-vote-RTT region**. The small short-T
  non-monotonicity depends on the assumed 50 ms duration floor and fixed vote penalty. This is **not evidence
  for deploying a 5 ms timeout**, or a validated production optimum. The one-round model cannot establish that.
- No empirical calibration or extra lognormal sweep was performed. The numerical separation is a sensitivity
  result under the user's temporarily accepted Pareto model, not a measurement of typical/noisy AWS behavior.

### Result files

- `outputs/figs/whatif/election_timeout-1x-spurious-v2.{json,csv,png,svg}` — full revised study.
- `outputs/figs/whatif/election_timeout-1x-spurious-v2-run.json` — source commit, runtime and exact command.
- `outputs/figs/whatif/election-timeout-v2-logs/` — command, binary/input checksums, pinned environment, sweep
  log, VM identity and independent cleanup verification. Setup/provisioning logs remain local; no license was copied.
- Original `outputs/figs/whatif/election_timeout.*` preserved as the legacy result. The script and renderer's
  default now select the explicit `election_timeout-1x-spurious-v2` stem, so new results are not confused with it.
- Final local verification after fetching: **63 tests passed again**; all **28 CSV rows** matched the JSON's
  numeric values and the availability-to-downtime conversion. No additional MC experiments were needed.

## 11. Follow-up: explicit pre-vote round missing from recovery timing (2026-11-18)

The user correctly flagged that normal TiKV failure elections pre-vote before real voting. Verified against the
pinned TiKV v8.5.8 configuration and raft-rs revision `ad13f3d90780f53aea2488c6a4b76c0d334bf136`: a successful
pre-vote quorum immediately starts the real-vote phase, without a second full randomized timeout. The phases
are sequential quorum response rounds. A first successful commit additionally involves replication/persistence.

The completed v2 figure uses **one fixed 100 ms vote-round term**, not a measured pre-vote-plus-vote distribution.
Its analytic loss filter assumes pre-vote, but the recovery clock does not separately account for the pre-vote
round. Treat this as a known timing-model limitation; do not describe v2 as calibrated, pre-vote-aware election
recovery. No values have been silently replaced or rerun. The user authorized VMs for actual latency testing;
the proposed bounded private-path measurement and its limits are in
`docs/plans/figs-03-aws-raft-latency-calibration.md`. Network RTT alone will not measure vote persistence,
quorum-specific delays, split votes or the time to first successful commit. The user subsequently replaced
the RTT-only proposal with actual TiKV leader-isolation trials: 1 s timeout, 3,000 samples each for RF3/RF5/RF7,
in parallel across three Regions. The current experiment proposal is
`docs/plans/figs-04-tikv-election-calibration.md`; no calibration VMs have launched.

## v3 (2026-11-27): measured TiKV elections scaled to the timeout

User request: rerun the what-if with the measured election laws, extrapolating each to timeout T as
**x_T = (x − 2RTT)·T + 2RTT** for every measured T = 1 s duration x, with the same X axis. Run on a 32-vCPU VM.

- **Election law per RSM:** the audited RF3/RF5/RF7 profile for that RSM's size (`data/election_profiles/`, 3,000
  trials each; this deployment is RF5×20 and RF7×30), scaled as above, weights kept. At T = 1 s it is exactly the
  measurement. **2RTT** (pre-vote + real-vote round) is the median winner pre-candidate → Leader interval over every
  single-term election in attempt `electcal-rf357-batch-h0-t1-20261126b`'s TiKV logs: **RF3 95 ms, RF5 27 ms, RF7
  28 ms** (n ≈ 2,600–2,850 each; asynchronous log times). RF5/RF7 quorums can stay in Virginia+Ohio; RF3's often need
  Oregon.
- **Stall/loss overlay:** detection U = T·(x − 2RTT) (empirical) replaces Uniform(T, 2T); the vote term is 2RTT
  instead of a fixed 100 ms. The heartbeat-loss term uses the same empirical U with heartbeats every T/5.
- **Unchanged from v2:** 14 timeouts 5 ms–60 s, saved 1x rho1 50%-budget deployment (50 RSMs, 10 placements),
  500,000 runs per placement and timeout, 24 h horizon, 600 s replacement timeout, placement seeds, Pareto stalls
  (50 ms, alpha 1.5, unbounded) at 1/day and 1/hour per leader, 0.1% independent heartbeat loss.
- **Idealized region** is now T ≤ 2RTT = 28 ms (was T ≤ 100 ms).

Run: `infra/cpu/election_timeout.sh` (source `c2cb87f`), c7i.8xlarge us-west-2, handle
`raft-election-1x-v3-20261127-035541`; sweep 371 s; launched 03:55:59 UTC, terminated 04:03:56 UTC; all owned
resources verified removed; about **$0.19** compute. Outputs: `outputs/figs/whatif/election_timeout-1x-measured-v3.{json,csv,png,svg}`.

| T | Failure-only v2 → v3 | Low stalls v2 → v3 | High stalls v2 → v3 |
|---:|---:|---:|---:|
| 5 ms | 7.284 → 7.412 | 5.887 → 6.373 | 4.524 → 5.033 |
| 100 ms | 7.111 → 7.237 | 5.862 → 5.953 | 4.506 → 4.595 |
| 1 s | 6.497 → 6.621 | 5.733 → 5.761 | 4.432 → 4.443 |
| 10 s | 5.564 → 5.688 | 5.357 → 5.430 | 4.369 → 4.378 |
| 60 s | 4.793 → 4.916 | 4.749 → 4.859 | 4.243 → 4.275 |

(nines; conditional MC intervals and every timeout in the JSON/CSV.)

Reading: the measured elections are faster than Uniform(T, 2T) + 100 ms (RF5 mean 1.16·T + 0.027 s, RF7 1.11·T + 0.028 s,
versus 1.5·T + 0.1 s), so failure-only availability rises by a nearly constant ~0.12 nines at every T. With stalls, the
largest gain is at short timeouts, where nearly every stall triggers an election and its cost is now dominated by a 28 ms
vote instead of 100 ms; v3 availability therefore keeps improving as T shrinks rather than flattening below ~200 ms as in
v2. Spurious-election counts are essentially unchanged, because they depend on the detection time, not the vote.

Limits: only T = 1 s is measured. The scaling assumes split-vote odds, heartbeat phase and tick granularity scale with T;
at short T a real system's fixed 100 ms tick and RTT jitter would not shrink, so the T ≤ 2RTT region and the neighbouring
points are an extrapolation, not a prediction. Stall rates and shape remain assumptions.

## v4 (2026-12-01): lognormal heartbeat jitter

User request: model heartbeat-delivery jitter as a lognormal with a standard deviation taken from prior work. User
decisions: **both σ fits as scenarios**, and jitter **independent per link** (leader-side host pauses stay in the
stall scenarios, so nothing is double counted).

**Source.** Pingmesh (Guo et al., SIGCOMM 2015), DC1 inter-pod TCP RTT on a normal working day: P50 268 µs, P99 1.34 ms,
P99.9 23.35 ms, P99.99 1,397.63 ms. A lognormal through P50–P99 gives **σ = 0.692**; through P50–P99.9, **σ = 1.446**.
The measured tail is heavier than lognormal (the σ = 0.692 fit predicts P99.9 = 2.27 ms, not 23 ms), so the two fits
bracket it. No AWS-specific published jitter distribution was found (see the stall-literature note in this plan's
discussion). Our own inter-Region vote round trips (13 / 51 / 56 ms medians; p10–p90 within ±2–6 ms) cannot resolve a
sub-millisecond-scale jitter tail.

**Model** (`scripts/figs/heartbeat_jitter.py`). Heartbeats every h = T/5; each message's delay = fixed propagation +
J ~ lognormal(median 268 µs, σ), independent per message and per link; in-order (TCP) delivery,
A_k = max(A_{k−1}, k·h + J_k). Propagation shifts all arrivals equally and cancels from gaps. Exact stationary results:
lateness W_k = max(W_{k−1} − h, J_k), F_W(w) = ∏ F_J(w + i·h); P(gap > u) = E_W[P(J > W + u − h)];
fraction silent ≥ T: S(T) = (1/h)∫_T^∞ P(gap > x) dx. Candidate threshold U ~ Uniform(T, 2T). With pre-vote and
leases, an election needs at least q − 1 of the other m − 1 followers silent ≥ T at the candidate's crossing:
rate = m · E_U[P(gap > U)]/h · P(Binomial(m−1, S(T)) ≥ q−1). Each jitter election costs 2RTT of downtime.
Validated against direct simulation: single-link gap tail and S(T) within sampling error (e.g. 3.003e-5 vs
2.965e-5 ± 0.054e-5); RF5 joint election rate 1.226/s analytic vs 1.216/s simulated (24,323 elections).

**Run.** Overlay-only, local, 48 s, no VM: the failure-only Monte Carlo is unaffected by jitter, so v3's 70 M runs are
reused via `--reuse-mc` after checks of runs, horizon, timeouts, deployment row, budget, catalogue, scenario,
election model, profile fingerprints, 2RTT, placements and seeds. Outputs:
`outputs/figs/whatif/election_timeout-1x-measured-jitter-v4.{json,csv,png,svg}` and `-run.json`.

| T | Jitter elections/RSM-day, σ 0.69 | σ 1.45 | Low stalls: none / σ 0.69 / σ 1.45 (nines) | High stalls: none / σ 0.69 / σ 1.45 |
|---:|---:|---:|---:|---:|
| 5 ms | 1.1e-6 | 79,940 | 6.373 / 6.373 / 1.602 | 5.033 / 5.033 / 1.602 |
| 10 ms | 4e-13 | 710 | 6.310 / 6.310 / 3.650 | 4.965 / 4.965 / 3.631 |
| 20 ms | 8e-21 | 3.49 | 6.206 / 6.206 / 5.766 | 4.855 / 4.855 / 4.822 |
| 50 ms | ~0 | 0.0013 | 6.019 / 6.019 / 6.018 | 4.660 / 4.660 / 4.660 |
| ≥ 100 ms | ~0 | ≤ 1.5e-6 | unchanged from v3 | unchanged from v3 |

**Reading.** With the body fit (σ = 0.69), independent per-link jitter essentially never silences a quorum: no visible
effect at any timeout. With the tail fit (σ = 1.45), timeouts of 20 ms or less collapse, because individual heartbeats
are often delayed beyond T and in-order delivery holds back the ones behind them. With high stalls, availability then
peaks near T ≈ 20 ms (4.86 nines) instead of improving all the way down to 5 ms; with low stalls, near T ≈ 50 ms
(6.02 nines). From 50 ms upward both fits agree with v3. The real answer for short timeouts therefore hinges on the
heartbeat-delay tail between 1 and 25 ms, which neither the literature nor our data pins down for AWS.

**Limits.** Jitter independent across links and messages (no correlated bursts beyond the stall model);
datacenter jitter applied to inter-Region links with no added WAN-backbone jitter; Pingmesh RTT used as one
message's jitter (conservative); TiKV's 100 ms tick ignored; at thousands of elections per day the
one-election-at-a-time cost model is outside its range, so the 5–10 ms σ = 1.45 points mean only "unusable".

## v5 (2026-12-02): measured heartbeat silences replace the lognormal

User request: measure the delay between machines (24 h Virginia ↔ Ohio ping-pair run,
`docs/plans/pingpair-va-oh-24h.md`) and re-run the what-if with it. The assumed Pingmesh lognormal of v4 does not
match the measurement (its body fit has too thin a tail, its tail fit far too heavy), so v5 drops it and overlays
three measured event types (`scripts/figs/measured_gaps.py`, module docstring has the exact rules):

1. **Leader-host stalls** — both 1 kHz senders on a host ≥ 2 ms late together: 88 incidents (84 on `pp-b`, from
   hypervisor steal on one physical core), 43.9 per host-day (95% CI 35–54). Correlated across every follower of a
   leader on that host; enter like the stall scenarios (blocked = D if D ≤ U, else U + 2RTT).
2. **Independent per-link silences** — TCP heartbeat gaps ≥ 5 ms not explained by a sender stall: 112 outages,
   55.9 per directed link-day (46 more excluded as sender stalls). Binomial quorum rule as in v4.
3. **Directional Region-pair disruptions** — one (Va → Oh, 16:40 UTC; TCP gaps up to 1.57 s), 0.50 per Region-pair-day
   (CI 0.013–2.8). Only matters when ≥ q followers sit in one other Region than the leader; no RSM in this
   deployment row has that, so it contributes nothing here.

**Run.** Overlay-only, local, 25 s, reusing v3's Monte Carlo (`--reuse-mc`, same checks as v4). Outputs:
`outputs/figs/whatif/election_timeout-1x-measured-gaps-v5.{json,csv,png,svg}`.

| T | Low stalls: v3 → v5 (nines) | High stalls: v3 → v5 | Measured elections / RSM-day | v5 low downtime (s/day) |
|---:|---:|---:|---:|---:|
| 5 ms | 6.373 → 5.074 | 5.033 → 4.762 | 18.4 | 0.729 |
| 10 ms | 6.310 → 5.225 | 4.965 → 4.788 | 7.9 | 0.515 |
| 20 ms | 6.206 → 5.316 | 4.855 → 4.740 | 2.3 | 0.418 |
| 50 ms | 6.019 → 5.337 | 4.660 → 4.593 | 0 | 0.397 |
| 100 ms | 5.953 → 5.323 | 4.595 → 4.537 | 0 | 0.411 |
| 1 s | 5.761 → 5.270 | 4.443 → 4.401 | 0 | 0.464 |
| 10 s | 5.430 → 5.134 | 4.378 → 4.342 | 0 | 0.635 |
| 60 s | 4.859 → 4.758 | 4.275 → 4.247 | 0 | 1.510 |

**Reading.** Measured silences cost elections only below 50 ms (all from leader-host stalls; independent link
silences essentially never reach a quorum). Every timeout also gains a floor of ≈ 0.31 s/day: leader-host stalls
freeze commits for their duration whether or not an election follows. That floor caps the low-stall curve near
5.3 nines and moves its optimum from 5 ms (v3) to ≈ 50 ms (5.34 nines); with high stalls the optimum stays at the
shortest timeouts but the curve is flat (4.74–4.79 nines for 5–20 ms).

**Limits.** One 24 h run on two idle hosts and one Region pair; 84 of 88 stalls come from one host, so the pooled
stall rate is uncertain to well beyond its Poisson CI; intra-Region links assumed silent-free; 1 kHz TCP
recovers lost segments faster than sparse Raft traffic. A 1 h run under full CPU/memory/disk load (same doc,
follow-up section) checks whether loaded hosts stay under 50 ms.

## v6 plan (revised 2026-12-04, awaiting approval): no pre-vote, loaded-host silences, one 1.5 s interruption per day

User requests: (2026-12-02) take typical stalls from the 1 h loaded run
(`outputs/pingpair/pingpair-va-oh-stress-20261202-041658`) and add one 1.5 s network interruption per day;
(2026-12-04) **assume pre-vote is off**, so any member whose election timeout expires eventually forces a new
election, and extend the Monte Carlo to match. Done so far: the Monte Carlo change and its tests (below). Not yet
done: the overlay changes, the run, the figure.

### Raft without pre-vote: what changes

TiKV uses raft-rs with check-quorum. With pre-vote off, a member that times out campaigns at term + 1 even though it
cannot win. Followers that still hear the leader ignore its vote requests (leader lease), but when its link comes
back the leader sees the higher term in its replies and steps down. Then a full election follows. So **every
silence that outlasts some member's randomized timeout costs one election**, whether or not that member's
silence threatened the quorum. The quorum rule of v4/v5 (q − 1 followers silent at once) no longer applies.

**Monte Carlo (implemented).** `RaftLikeProtocol(..., pre_vote=False, election_timeout_s=T)` → Rust job fields
`"pre_vote": false, "election_timeout_s": T` (omitted when pre-vote is on, so existing jobs and caches are
unchanged). In the engine, a network outage (AZ, Region, global) that cuts off a live member is remembered. At its
end the leader is deposed and an election starts (one draw of the RSM's election law) if the outage lasted at
least the earliest campaign time: T·(1 + min of k U(0,1)) for k cut-off followers, or T·(2 + U(0,1)) for a cut-off
leader (check-quorum step-down, then its own timeout). No extra election if one is already running. Node
failures (crashes, reboots, preemptions, planned restarts) do not count: a stopped process does not raise its
term. Tests: 5 Rust (no disruption with pre-vote; follower and leader cases; outage shorter than the timeout;
config validation) and 8 Python (job format, validation, cache tag, Python simulator refuses, end-to-end Rust
run: a minority-Region outage costs exactly one 2 s election per outage, none with pre-vote). Rust 391/391 and
Python 1,302 pass.

**Overlay (to implement).** Detection U and election cost come from the measured-scaled law as before;
"election" below costs one draw of that law, x_T = U + 2RTT.

| Event (source) | With pre-vote (v5) | Without pre-vote (v6) |
|---|---|---|
| Leader-host stall D (loaded run) | if D > U: blocked U + 2RTT | same: all followers go silent together |
| Per-link silence (loaded run) | election only if q − 1 others silent too | **any WAN follower silent ≥ U → one election** |
| Independent heartbeat loss (p = 1e-3) | a majority must miss k heartbeats | **any one follower misses k → one election** |
| 1.5 s interruption, 1 per RSM-day | leader cut: U + 2RTT if U < 1.5 s, else 1.5 s frozen | same, **plus** one more election at reconnect when the cut-off old leader campaigned (1.5 s ≥ T·(2 + V)) |

Short stalls under load (2–20 ms, about 70 a minute) count only through the elections they cause, not as frozen
time (recommended in the earlier draft; the v5 rule, every stalled second, would add 325 s/day at every timeout
and is reported as a sensitivity line). The assumed Pareto low/high stall scenarios become a sensitivity row;
the headline is failures + loaded measured events + interruption.

### Run (after approval)

1. Implement the overlay rows above behind `--no-pre-vote` (with unit tests: hand-computed rates for each row;
   with pre-vote the v5 numbers are reproduced exactly).
2. Monte Carlo: the v3 results cannot be reused (the protocol changed). Same inputs as v3: deployment row
   `x1-rho1`, 500,000 runs × 24 h per placement and timeout, 10 placements, the same 14 timeouts and seeds.
   **Locally on this 8-core host: about 25–30 min, $0.** (v3 took 6 min on a 32-core c7i.8xlarge; a VM is not
   needed.)
3. `python scripts/figs/election_timeout.py --no-pre-vote --measured-gaps
   outputs/pingpair/pingpair-va-oh-stress-20261202-041658 --interruption-s 1.5 --interruptions-per-day 1
   --stall-accounting elections-only --output outputs/figs/whatif/election_timeout-1x-noprevote-v6.json`
   (flags finalized with the code), then render. Same X axis. v3–v5 files untouched.

### Expected effect (to be confirmed by the run)

- Monte Carlo: each AZ/Region outage that cuts off a live member adds one election at its end. Small next to the
  outages themselves except at long timeouts (one more x_T, e.g. ≈ 90 s at T = 60 s).
- Link silences: under load they last at most ≈ 12 ms (+ up to h = T/5 of heartbeat phase), so they add
  elections only at T ≤ 10 ms. There they become per-link events (thousands per day at 5 ms) instead of
  quorum events (≈ 0). T ≤ 10 ms gets worse; the earlier estimate already put it below 4.3 nines.
- Interruption: unchanged from the earlier estimate (≈ U + 2RTT per day below 1.5 s, 1.5 s/day above), plus a
  second election for T ≤ 0.75 s. Optimum still expected near T ≈ 50 ms, about 6 nines; long timeouts capped
  near 4.75 nines.

**Limits.** As before (one loaded hour, two hosts, stress-ng is not TiKV, user-chosen interruption), plus: the
election law was measured with pre-vote on. Without pre-vote, an election skips the pre-vote round (about one RTT
shorter) but split votes may change; we keep the measured law unchanged (conservative by ≈ 1 RTT per election).

### v6 results (2026-12-04)

User decisions: pre-vote off; network stalls cost availability only through the elections they cause, never by
themselves (2026-12-04). Run locally (8 cores, 1,282 s of MC, $0) at commit a796f99 plus the v6 renderer:
`python scripts/figs/election_timeout.py --no-pre-vote` (500,000 × 24 h runs per placement and timeout; loaded
run `pingpair-va-oh-stress-20261202-041658`; leader cut off 1.5 s once per RSM-day). Outputs:
`outputs/figs/whatif/election_timeout-1x-noprevote-v6.{json,csv,png,svg}`, log in `election-timeout-v6-logs/`.

| T | Failures only (MC, no pre-vote) | + loaded stalls & link silences | **+ interruption (headline)** | Every-second sensitivity | Elections/RSM-day: stalls / links / interruption |
|---:|---:|---:|---:|---:|---:|
| 5 ms | 7.406 | 2.151 | **2.151** | 1.986 | 6,210 / 12,300 / 2 |
| 10 ms | 7.395 | 3.782 | **3.780** | 2.408 | 118 / 252 / 2 |
| 20 ms | 7.372 | 5.756 | **5.535** | 2.425 | 3.2 / 0 / 2 |
| 50 ms | 7.310 | 7.310 | **5.700** | 2.425 | 0 / 0 / 2 |
| 100 ms | 7.223 | 7.223 | **5.480** | 2.425 | 0 / 0 / 2 |
| 500 ms | 6.833 | 6.833 | **4.859** | 2.423 | 0 / 0 / 2 |
| 1 s | 6.592 | 6.592 | **4.888** | 2.424 | 0 / 0 / 0.97 |
| 2 s | 6.325 | 6.325 | **6.325** | 2.423 | 0 / 0 / 0 |
| 10 s | 5.655 | 5.655 | **5.655** | 2.423 | 0 / 0 / 0 |
| 60 s | 4.883 | 4.883 | **4.883** | 2.422 | 0 / 0 / 0 |

**Reading.**
- *Monte Carlo without pre-vote:* disruptive rejoins after AZ/Region outages raise failure-driven elections from
  0.0154 to 0.0167 per RSM-day and cost 0.006–0.033 nines against v3. Small.
- *Loaded-host events* (elections only) matter only for T ≤ 20 ms. At 5 ms, about 18,500 elections a day (two
  thirds from single-link silences, which now count without a quorum) leave 2.15 nines; at 20 ms, 3 a day.
- *The interruption* costs two elections a day for T ≤ 0.75 s (the leader's loss, then the old leader's
  higher-term rejoin) and one at 1 s. From T ≥ 1.5 s (U ≥ T exceeds 1.5 s) no member times out, so under the
  elections-only rule it costs nothing. Hence the jump from 4.89 nines at 1 s to 6.33 at 2 s: **with this rule
  the best timeout is T ≈ 2 s (6.33 nines)**, just above the interruption length. Below that, the local optimum
  is 50 ms (5.70 nines).
- *Every-second sensitivity:* counting the loaded stalls' frozen time adds ≈ 325 s/day and flattens everything to
  ≈ 2.42 nines.

**Caveat on the rule.** Elections-only treats the 1.5 s leader cut-off as free when no election follows, although
commits wait for those 1.5 s. Counting just the interruption's frozen time (not the ms-scale stalls) would cost
1.5 s/day at T ≥ 2 s (≈ 4.76 nines) and remove the jump; the result then depends on the choice of interruption
duration, which is user-chosen rather than measured.

### v6 with the joint estimator (2026-12-06)

User request: regenerate the v6 figure with joint availability (`powder.faults.joint_mc`, merged to main 199cc0d).
`python scripts/figs/election_timeout.py --no-pre-vote --reuse-mc outputs/figs/whatif/election_timeout-1x-noprevote-v6.json
--joint-runs 200000` (local, 8 threads, 14 × ≈ 310 s, $0). Each joint run simulates all 50 RSMs of the `x1-rho1`
deployment for 24 h on shared machine, Region and AZ fault timelines (no gate RSMs in this row). Per-RSM joint
failure availability × that placement's overlay uptime factor, averaged over RSMs; s.e. from the joint per-run
spread; election counts from the v6 per-placement MC (the joint engine mode does not count elections; same model).
Outputs: `outputs/figs/whatif/election_timeout-1x-noprevote-joint-v6.{json,csv,png,svg}`, log in
`election-timeout-v6-joint-logs/`.

| T | Failures only: per-placement → joint | Headline: per-placement → joint [joint 95% CI] | All 50 RSMs up (joint) |
|---:|---:|---:|---:|
| 5 ms | 7.406 → 7.574 | 2.151 → 2.151 | 0.9999997 |
| 50 ms | 7.310 → 7.438 | 5.700 → 5.703 [5.697, 5.709] | 0.9999996 |
| 500 ms | 6.833 → 6.870 | 4.859 → 4.859 [4.858, 4.860] | 0.9999985 |
| 1 s | 6.592 → 6.612 | 4.888 → 4.888 [4.887, 4.889] | 0.9999973 |
| 2 s | 6.325 → 6.334 | 6.325 → 6.334 [6.307, 6.362] | 0.9999949 |
| 10 s | 5.655 → 5.655 | 5.655 → 5.655 [5.646, 5.663] | 0.9999755 |
| 60 s | 4.883 → 4.881 | 4.883 → 4.881 [4.874, 4.887] | 0.9998546 |

**Reading.** Without gates, sharing faults changes no RSM's marginal law, so the joint mean estimates the same
quantity; the curves agree within Monte Carlo error. The failures-only differences at short T (≤ 0.17 nines) are
rare-event noise: unavailability ≈ 3–4e-8 with a joint s.e. of 1.4e-8 (the 95% interval reaches 100%). The joint
interval is wider at long T (±0.007 vs ±0.004 nines at 60 s) because the 50 RSMs share Region outages. The best
timeout is unchanged: 2 s (6.33 nines), 50 ms below the interruption (5.70).
