# TiKV election calibration: 1 s, RF 3/5/7, three Regions

Date: 2026-11-18. Branch: `raft-election-spurious-1x`.

**Status: COMPLETE (2026-11-26) — 3,000 audited physical trials per RF; see Section 13.** Earlier status, retained:
2026-11-18 pilot: full phase stopped by runtime gate; all 18 VMs deleted. No 3,000-sample
profile or new simulator default has been promoted from the small pilot. The user requested a 1 s timeout, 3k samples and parallel 3-, 5- and 7-node configurations
across three Regions, and selected **Pilot + full, $60**. This means **3,000 measured elections per RF, 9,000 total**,
conditional on the pilot validity gates. The approved budget does not waive timestamp correctness, safety or
censoring gates. This supersedes the standalone four-Region RTT proposal in
`figs-03-aws-raft-latency-calibration.md`; do not launch that older probe separately.

## 0. Goal and fixed choices

Measure actual **timeout-driven leader replacement** in pinned TiKV v8.5.8, with pre-vote enabled, and replace
assumed election clocks with versioned empirical distributions for the matching measured deployment profiles.
Do not infer a universal election distribution from one topology, timeout, load or failure type.

| Setting | Proposed value |
|---|---|
| Regions | **us-east-1 (Virginia), us-east-2 (Ohio), us-west-2 (Oregon)** |
| Data plane | Three independent clusters with **3, 5 and 7 TiKV voters**, distinct physical VMs |
| Trial count | **3,000 per cluster**, 9,000 total; one targeted Raft Region election per physical isolation trial |
| Concurrency | RF3/RF5/RF7 clusters run in parallel; trials within each cluster are sequential |
| Software | Stock, SHA-verified pinned **TiKV/PD v8.5.8**; no PD oracle patch |
| Data-host type | **i4i.2xlarge**, x86, 8 vCPU, local NVMe, on demand; no spot or heterogeneous fallback |
| Nominal election timeout | **1 s**: base tick 100 ms, election ticks 10, explicit min/max 10/20 ticks |
| Heartbeat | 2 ticks = **200 ms**; verify effective configuration after startup |
| Maximum leader lease | **900 ms** (`raft-store-max-leader-lease`); preserve the default 9:10 lease/timeout ratio |
| Pre-vote / quorum | Enabled; retain normal vote persistence and real network/OS/disk work |
| Workload | One active target Region per cluster, small fixed-value raw KV writes at low rate |
| Failure | Bidirectional peer-network isolation of the **current leader only**, keeping the surviving quorum connected |
| Recovery | Reconnect only after replacement/commit is confirmed, or the safety deadline expires |

At this setting the randomized election deadline is approximately **1–2 s after the last timer reset**,
not an exactly 1 s outage. The earliest eligible follower, heartbeat phase, tick quantization, two voting phases,
retries and persistence determine the observed recovery distribution.

Use active low-load Regions so hibernation is not confused with ordinary active-Raft failover. Preserve the
configured hibernation setting and record workload; do not describe this as an idle-Region or saturated-load
profile. The timing includes real pre-vote and real voting, not two synthetic echo requests.

### Topologies

Voters are distributed as follows, fixed before collecting data:

| Cluster | Virginia | Ohio | Oregon | Total voters |
|---|---:|---:|---:|---:|
| RF3 | 1 | 1 | 1 | 3 |
| RF5 | 2 | 2 | 1 | 5 |
| RF7 | 3 | 2 | 2 | 7 |

Record exact AZ names/IDs and the old/new leader's store and Region. Use distinct AZs within a Region where
available; record the actual mapping rather than treating the Region counts as a complete topology description.
The profile fingerprint includes the concrete placement. These observations do not cover every possible
RF5/RF7 placement. No faults to PD or controller VMs are included.

Each data-plane cluster has its own **one controller VM also hosting one healthy PD process**, separate from
all voters. This is sufficient for a static, raw-TiKV measurement and avoids a full SQL/HA-control-plane fleet.
PD is not part of the measured Region's voter group; any PD/controller instability aborts the trial batch.
No TiDB SQL servers, system-TiKV fleet or separate load-generator VMs are required. Keep the three control
planes independent and explicitly record this non-HA management configuration.

Resource counts: RF3 = 4 VMs, RF5 = 6 VMs, RF7 = 8 VMs, **18 VMs total**, all i4i.2xlarge for simplicity.
Reuse existing scoped network/state/teardown components, but add an opt-in KV-only calibration launcher rather
than silently weakening the normal TiDB deployment spec's validation or starting unnecessary SQL services.

## 1. Define and separately retain the endpoints

Per trial record:

- **t0:** actual installation of the leader's data-plane isolation, bracketed by fault-agent timestamps.
  An SSH send timestamp alone is not t0.
- **t_campaign:** first observed pre-election start on surviving voters.
- **t_vote:** real-vote phase start for the winning candidate, where instrumentation permits.
- **t_leader:** winning candidate becomes leader in a higher term, cross-checked against peer/commit evidence.
  An isolated old leader still calling itself leader does not count as recovery.
- **t_commit:** first acknowledged, identified raw-KV write through the replacement leader.

Produce at least these separate distributions:

```
D_election = t_leader - t0                 # simulator's leader-election recovery clock
D_write_recovery = t_commit - t0          # diagnostic: includes commit/probe/client observation work
D_campaign = t_leader - t_campaign        # diagnostic/component profile, when timestamp quality permits
```

Do not substitute PD's delayed Region heartbeat/leader map, a one-second prober, a graceful leader transfer,
or SQL first-success timing for precise Raft leadership timestamps. Existing scheduled actions and PD log
parsing are useful infrastructure, but are not already a sufficiently precise election benchmark.

### Timestamp validity gate

- Record local monotonic and wall-clock timestamps, clock-source information and measured synchronization/error
  bounds. Prefer Nitro/AWS time synchronization where supported; do not merely assume hosts' clocks agree.
- Verify the Raft event timestamp is captured at the state transition, not at asynchronous log flush/collection.
- Target **<=5 ms total timing uncertainty**, preferably <=1 ms. Preserve uncertainty intervals in raw records.
- Validate stock logs/diagnostics in a local prototype and then the live pilot. If they cannot meet the timing
  definition, stop and propose a minimal source-level timing hook or an interval-censored measurement method;
  do not spend hours collecting coarse PD-poll timings and call them exact elections. Any instrumented binary
  must retain its source revision, patch and SHA, and its overhead must be checked against stock behavior.
- First-write observations use bounded, explicit direct-to-peer raw KV requests with no hidden retry/backoff,
  plus request send/ack timestamps. Their transport and probe-cadence uncertainty is reported separately.

## 2. One isolation trial

1. Require exactly the target RF, healthy peers, caught-up logs, no learners/pending membership change or PD
   operators, and a stable target Region. Freeze unrelated balancing/moves/splits for this benchmark.
2. Keep the target Region active with a declared low write rate (proposed 10 writes/s). Use a warm client/Region
   context; do not put PD cache refresh or generic client retry backoff on the critical measurement path.
3. Balance the **pre-fault leader** across voter stores in a seeded schedule. Administrative transfers are allowed
   only between trials, followed by a healthy quiescence gate; never count them as measured failure elections.
   Proposed counts: RF3 = 1,000/store; RF5 = 600/store; RF7 = 428 or 429/store. Retain per-store/Region strata.
4. Wait for healthy operation, then introduce seeded jitter relative to heartbeat/tick phase. Do not always cut
   the network at the same timer phase after a transfer or successful write.
5. On the leader, atomically apply a trial-specific packet filter dropping its communication with **that cluster's
   TiKV peers in both directions**, including established connections. Preserve controller/SSH, PD and collection
   paths. This is a peer-network partition, not a crash, SIGSTOP, reboot, or disk fault.
6. Observe pre-vote, real voting, new term/leader and the first committed write. The remaining voters must stay
   mutually connected. Do not restore early and accidentally measure the old leader simply resuming.
7. Proposed per-trial isolation deadline: **15 s** at the 1 s nominal setting. On expiration restore connectivity
   regardless, record the observation as censored/unrecovered, and stop the batch for investigation. Never record
   it as a successful 15 s election or silently discard it.
8. Reconnect, verify the former leader catches up and all peers are healthy, then require a quiet interval before
   the next trial. Record the reset duration separately. Never count reconnect/catch-up/leader-transfer time as
   the next election delay.

Use a local fault lease/watchdog to remove rules if the controller disappears. Each trial owns a uniquely named
filter chain; cleanup removes only its rules, never flushes arbitrary host networking. No off-run targets.

One host partition may also cause other Raft Regions to elect; those are diagnostics, **not extra independent
samples toward the 3,000 target**. The unit is one physical leader-isolation trial for the designated Region.

## 3. Staged execution and spend limits

### A. Local implementation/prototype first

No cloud resources required. Add tests for trial state transitions, safe scoped isolation/restore, interrupted
runs, exact observation endpoints, timestamp uncertainty, duplicate leadership logs, term validation, censoring,
profile metadata and Python/Rust sampling agreement. Check the low-level observation path on the pinned software.

The existing `powder.simulation.Empirical` interpolates digitized quantiles; it is **not** exact resampling of
raw observations. For an exact empirical law, a weighted mixture of existing `Constant` distributions (one per
unique observed duration, with occurrence counts as weights) is already serializable by both Python and Rust.
Prefer that or a tested native sample-resampling distribution over mislabeling a smoothed CDF as the raw ECDF.

### B. Pilot: 30 trials per RF, all three clusters in parallel

- Warm up first, then collect **30 fully audited isolation trials per RF** (90 total), with all raw attempts retained.
- Verify event/clock precision, real pre-vote flow, stable membership, restored connectivity, actual trial/reset
  durations, low observer load, and absence of unintended cross-cluster effects.
- Pilot does not estimate a production tail. Qualifying pilot samples may count toward the 3,000 **only if** the
  protocol/configuration is unchanged and that inclusion rule is fixed before collection. Instrumentation or
  configuration changes require a new profile/version, not silently merging incompatible observations.
- If only the pilot budget is approved, fetch everything and tear down before waiting for feedback.

### C. Full run: 3,000 per RF

- Proceed only after pilot validity gates and the full-run budget are approved. Continue valid profiles to
  exactly 3,000 audited observations each; retain unsuccessful/censored attempts and all exclusion reasons.
- Run independent clusters in parallel, not concurrent interfering partitions within one cluster.
- Use checkpointed, monitored batches (e.g. 100 trials per RF), with health/clock/remaining-time/spend checks
  after every batch. No unattended deployment left billing while waiting for the user.
- Nominal waiting time at an illustrative 1.5 s/election is **75 min per cluster**, parallel across RFs;
  real follower racing, tick phase, retries and reset time change this. Target roughly **2–3 h total**, not a promise.
  Pilot timings determine whether that is feasible. Never lower the timeout, skip settle gates, pool correlated
  elections, or add clusters just to hit the requested count before a cap.

### Approved budget: pilot + full study, $60

All three selected Regions were quoted at **$0.686/hour per i4i.2xlarge** on 2026-11-18. Thus:

| Cluster | VMs including controller/PD | Compute $/hour |
|---|---:|---:|
| RF3 | 4 | 2.744 |
| RF5 | 6 | 4.116 |
| RF7 | 8 | 5.488 |
| **Total** | **18** | **12.348** |

These are compute price estimates, not billing receipts. Root EBS, public IPv4 and transfer are additional.

- **Pilot-only option:** 60-minute VM lifetime/backstop, compute <=about **$12.35**, proposed **$15 pilot budget**
  including ancillary allowance; stop and tear down after the pilot.
- **Pilot + full-study option:** target <=3 h total (about **$37.05 compute**), absolute **4 h VM self-termination
  backstop** (about **$49.40 compute**), proposed **$60 total budget** including ancillary allowance. Bounded
  controller and per-trial timeouts as well. If validity/time/cost limits prevent 3,000/RF, stop with an explicitly
  partial dataset; no silent extension. Do not launch a separate four-Region latency experiment.
- Tag all resources with a unique run handle. Always fetch data, terminate, delete peers/networks/keys in
  dependency order, and independently verify no live resources for **these handles only**, in all three Regions.
  Preserve the owned IDs if cleanup is incomplete. Never touch other runs or untagged-by-run resources.

The user selected **Pilot + full, $60** in the budget dialog. The pilot-only option above is retained for
comparison, not the selected scope. No instance has been created: the local stock-log timing gate failed first,
as documented in Section 6. Do not spend the full budget on observations that cannot meet the endpoint definition.

## 4. Empirical profiles and simulator integration

### Profiles, not a forced parametric family

- Preserve raw per-trial records. Start with **three empirical profiles**, one per actual deployment; no need to
  assume lognormal, Pareto or an exponential fit. Publish median/mean/p90/p95/p99, empirical CDFs, uncertainty and
  censoring/invalid-trial counts. Keep old-leader and winner Region/store strata for later reweighting.
- Use trial/time-block-aware uncertainty and held-out batches, not a claim that 3,000 sequential observations
  are automatically IID. About 30 observations lie beyond p99 and only about three beyond p99.9 per profile;
  this does **not** calibrate one-in-a-million election tails or establish five-/six-nine availability accuracy.
- Do not truncate censored failures, add an unsupported fitted tail, or promote a successful-only conditional
  sample as an unconditional recovery distribution. Resolve censoring explicitly before changing defaults.
- Version the measurements as primary source data with exact binaries/config, placement, network route, workload,
  failure type, endpoint, clock uncertainty and hashes. Used profiles are immutable; changes require a new version.

### Use in the simulator

- Store/load the appropriate measured profile per matching RF/deployment, with dataset hash in result provenance
  and **all score/cache keys**. Never mix cached scores from the old Exponential/Uniform models with the new law.
- The primary full-election profile includes **detection + pre-vote + real voting**. Sample it **directly** as the
  recovery delay for matching leader-isolation/healthy-surviving-quorum events; do not add another Uniform(1,2)
  detection delay or fixed 100 ms on top. First-write recovery remains a separately named endpoint.
- Audit figure/scorer/optimizer protocol factories before switching their defaults. Allow explicit old-model
  selection for reproducing legacy results, but label it as legacy rather than silently using it on cache misses.
- The initial calibration is **T=1 s, these three Regions/topologies, active low load, leader partition with a
  surviving quorum**. It is not evidence for every RF placement, 5 ms--60 s timeout, idle/load regime or quorum-loss
  recovery. Reject/warn on unsupported-profile use and make any approximation explicit. Campaign-only samples may
  support a later validated detector+campaign model; do not assume subtracting 1.5 s or scaling samples with T works.
- Markov calculations can use the profile mean for their documented exponential approximation; Rust MC should
  use the measured shape. Do not claim a CTMC exactly represents the empirical distribution.
- Re-test distribution moments/quantiles, sample frequencies/ties, deterministic seeds, metadata compatibility,
  conditional profile selection and cache invalidation. Validate predicted versus held-out recovery distributions
  before making the new profiles the default for supported configurations.

## 5. Planned artifacts and non-goals

- Plan/specs + bounded runner/probe/analyzer under `infra/tidb/` and/or `scripts/` with shared code in `powder/deploy/`.
- Raw trial data and manifests under `outputs/tidb/<calibration-handle>/`; compact immutable distribution/source
  artifacts in the fault library only after measurement validation. Never commit SSH keys or wholesale raw logs.
- Per-RF plots/tables, clock/error audit, exclusions/censoring, source/binary hashes, cost estimate and cleanup proof.
- No extra four-Region RTT fleet, fault-rate multiplier sweep, spurious-rate experiment or 70M-run what-if sweep
  is implicitly included. Existing Pareto stall-duration assumptions are not replaced by an election-duration dataset.
- No result yet and no fabricated measurement entry. The earlier 100 ms one-round figure remains an explicitly
  limited exploratory result until a measured profile is validated and the affected results are rerun.

## 6. Local validation record and measurement blocker (2026-11-18)

### Implemented and tested, not a completed calibration

- `infra/tidb/election_agent.py`: authenticated private fault/log/clock agent, owned atomic packet-filter chain,
  monotonic 15 s maximum lease, heal/watchdog, auditable t0 brackets and chrony uncertainty. The lease is armed
  **before** applying rules, including when a syscall times out after a possible kernel commit. Unit tests never
  alter host networking; a rootless `iptables-restore-translate` check accepted the intended chain syntax.
- `infra/tidb/electionprobe/`: portable Go direct RawPut gateway, loopback-only HTTP and exact upstream allowlist,
  explicit Region/epoch/peer context, no PD lookup/leader following/application backoff or gRPC wire retries.
  Distinguishes not-leader, transport, deadline, Region and KV errors. It supplies a first-write diagnostic,
  **not an internal leader-election timestamp**.
- `powder/faults/election_profiles.py`: immutable-by-version, hashed measured-profile contract and exact empirical
  resampling using weighted `Mixture(Constant)` distributions. Validates compatibility, provenance hashes,
  clock metadata, censoring and explicit measurement validation. **No measured profiles/defaults were fabricated.**
- Tests: **172 Python cases passed** across the new profile/agent tests and existing figure/MC regressions.
  Go unit, race and vet checks passed; gateway tests include transparent-retry refusal, not just one application call.
- Local real-system prototype verified the pinned PD/TiKV archive hashes, started 3 TiKV processes, waited until
  all five initial Regions had three actual voters (not learners) and no pending/down peers, and successfully
  committed a direct RawPut through the new gateway. All local processes were stopped afterwards. These startup
  and loopback observations are **not AWS calibration samples and do not count toward 3,000/RF**.
- TiKV rejects a 1 s election timeout with its default 9 s leader lease. Setting the lease to **900 ms** was
  accepted by the pinned binary. This is a necessary configuration consistency change, now explicit in Section 0.

### Why stock log timestamps cannot be the election clock

Pinned-source findings:

1. TiKV v8.5.8 `components/server/src/setup.rs:155–163` enables async logging with a literal true argument.
2. `components/tikv_util/src/logger/mod.rs:98–106` puts the formatter behind `slog_async::Async`.
3. The text formatter samples `chrono::Local::now()` in `write_log_header` at `:598–608`, **after dequeue**.
   JSON's formatter has the same timing problem at `:247–250`; switching formats does not solve it.
4. The async queue has **10,240 records**, overflow strategy **Drop**. Neither scheduling/backlog delay nor dropped
   events have a sufficiently bounded relationship to the transition. Millisecond display precision is not
   millisecond event accuracy.
5. raft-rs `ad13f3d90780f53aea2488c6a4b76c0d334bf136` records pre-candidate and candidate INFO messages after their
   assignments, and its leader INFO message occurs after role assignment plus bookkeeping/empty-entry append.
   Even making formatting synchronous would not define the exact assignment timestamp and could perturb timing.
6. No stock runtime configuration or precise status endpoint fixing this was verified. The stock executable exposes
   static log metadata for these transitions, but no directly named executable transition symbols were found in a
   bounded `nm -C` check; do not assume an off-the-shelf function uprobe will supply peer/term transitions.

**Gate result: FAILED for precise stock-log election measurement.** No cloud/pilot/full experiment has started,
no 9,000-sample dataset exists, and simulator defaults remain unchanged. It would be misleading to collect or
promote stock log-flush times as the requested leader-election distribution.

### Earlier proposal (replaced by the smaller file-only hook in Section 7)

Before any rebuild or paid measurement, review a narrowly instrumented build:

- Keep consensus logic, membership, timeouts, persistence and transport unchanged.
- At each PreCandidate/Candidate/Leader role assignment, capture immutable wall-clock and local-monotonic
  timestamps/brackets plus an event sequence number, peer ID, role and term. Join Region/store identity with
  the fixed logger/process manifest. Capture the leader endpoint at the assignment, not its later INFO print.
- Send those **already captured numeric values** through the normal async logger. Queue delays then affect
  collection time, not event time; sequence/drop checks and cross-checks must reject incomplete trial evidence.
- Retain exact source/patch/compiler/binary SHA and configuration; do not overwrite the official binary pins.
- Validate capture overhead versus stock behavior and clock/fault-application uncertainty before the live pilot.
- Any build VM must fit within the existing **$60 combined budget**, with its own short backstop and cleanup,
  and be torn down before the measurement fleet launches. Do not add unbounded build cost or change the endpoint
  to first-write latency without explicitly discussing that choice.

Alternatively, an unmodified stock build can measure **disconnect-to-first-acknowledged-write** with a stated
observer/probe error, but that is a different endpoint—not a precise internal election-duration distribution.

## 7. User refinement: minimal file capture, not a logging-framework change

The user proposed an out-of-band failure broadcast with local receipt timestamps, or synchronized-clock analysis
using separate small timestamp files. Adopt the **synchronized-clock, file-based** variant:

- Keep the existing fault agent's before/after disconnect wall/monotonic timestamps as the t0 interval.
- Add **one call site immediately after the actual `Leader` role assignment** in pinned raft-rs. No global logger
  changes, no synchronous TiKV logging, and no pre-candidate/candidate hooks required for the primary endpoint.
- Capture wall time and a local monotonic bracket **before any file lock or I/O**, then append a small record with
  peer ID and term to a pre-opened/per-process file under an explicitly RAM-backed directory (`/run/powder-election`,
  on tmpfs, outside logind IPC cleanup). A path
  merely named `/tmp` is not necessarily memory-backed. No fsync; collection happens after/between batches.
- Ordinary async log timestamps are not used for duration. A delayed file write cannot change the captured event
  time; failed/truncated/missing event records invalidate the affected observation rather than being ignored.
- Verify clock-error bounds, detect clock steps and audit capture/write overhead in the pilot. Compute
  `t_new_leader - t_disconnect`, with clock and fault-application uncertainty retained. Same-host monotonic values
  are diagnostic; cross-host subtraction uses synchronized wall time plus its measured error bound.
- Broadcast arrival timestamps alone would shift the start by an unknown region-dependent delivery delay.
  A marker can identify trials, but does not eliminate failure-time uncertainty without additional calibration.
- Keep the 1 s / 900 ms lease, 3,000 per RF, three Regions and **$60 combined cap** unchanged.

A separate bounded build VM may be used **before** the fleet: m7i.8xlarge (32 vCPU, 128 GiB), us-west-2,
quoted $1.6128/hour on 2026-11-18, with a 120-minute build limit and a 135-minute termination backstop.
Reserve **$4.50** of the existing $60 for build compute/storage/IPv4; do not copy Gurobi credentials. Fetch the
binary/patch/provenance and tear the builder down before launching measurement VMs. If the build or subsequent
validity gates cannot finish within the remaining budget, stop rather than add spend or promote approximations.

### Build attempt 1 and bounded compatibility retry

- Attempt `election-build-20261118-175846` prepared the exact source/lock override successfully, then failed in
  bundled `grpcio-sys`/Abseil C++ compilation: legacy headers reference `uint8_t`/`uint64_t` without `<cstdint>`
  on modern libstdc++. No instrumented server or calibration dataset was produced.
- Instance launched 17:59:03 UTC and termination was requested 18:03:16 UTC on 2026-11-18: about **$0.1133 compute**
  at the quoted rate, plus small ancillary charges. Independent scoped checks confirmed termination and no VPC,
  subnet, route table, gateway, security group, key pair, ENI or volume remaining for that build handle.
- Downloaded the exact gRPC crate locally, checked its Cargo.lock checksum, and reproduced the header compile
  failure with a syntax-only test. `-include cstdint` made the same test pass. Apply that **standard-header-only
  CXXFLAGS workaround**, recording compiler/flags, without modifying dependency caches or protocol code.
- One retry retains the 120-minute build / 135-minute lifetime limits. Its maximum compute plus attempt 1 and
  small ancillary charges still fit the reserved $4.50. Do not silently exceed that cumulative build reservation.

### Build success and final local preflight

- Retry `election-build-20261118-181136` succeeded with official distribution features/profile and pinned
  nightly-2026-01-30. Binary SHA-256: `76c7ac4516bc4e2d66c7ed490895bed2251259f41d8a606066761e97487a61b9`.
  Raft timing patch SHA-256: `80cdf9d0c51773411894fc2f97657fd21a230567cbc1d890bf04e9b8e727162c`.
- Retry launched 18:11:55 UTC; termination requested 18:46:48 UTC on 2026-11-18. Compute estimate **$0.9377**.
  Independent scoped checks confirmed instance termination and zero remaining network/ENI/volume/key resources.
  Cumulative build compute estimate: **$1.0510**, plus small storage/IPv4/transfer charges; no measurement VMs yet.
- New binary was tested with a local, fully replicated 3-TiKV/PD cluster, a real successful direct RawPut and
  read-only per-voter `RegionInfo` inspection. The new RAM-backed source files recorded the five bootstrap
  leaders. Largest local clock-read bracket was **1,044 ns**. This is not an AWS election sample or a bound on
  all scheduler/measurement errors; local processes were stopped after the check.
- A separate **synthetic local hook microbenchmark**, not elections, measured enabled tmpfs capture p99 **4,516 ns**
  over 10,000 calls. It is a local overhead sanity check, not a production tail claim or part of 3,000/RF.
- Final offline suite: **221 Python tests passed**, Go race/vet passed, and two standalone Rust hook tests passed.
  Controller RPC collection supports parallel per-voter reads; this avoids adding seven sequential WAN waits
  to each trial. Invalid clock metadata remains JSON-auditable and cannot start isolation.
- Cohorts now use read-only per-voter apply-index inspection around a committed fence to verify catch-up, rather
  than assuming a restored socket or a PD map proves readiness. Balanced pre-fault leader rotations are seeded;
  transfers remain outside measured trials. Reset time is recorded separately for the pilot runtime projection.
- The bounded KV-only launcher is `infra/tidb/run_election_calibration.py --yes --build-dir <verified-build-dir>
  --probe <portable-probe>`. It refuses dirty/untracked measurement sources or a build without verified teardown,
  runs 30 trials/RF first, checks the projected remaining runtime, and only then continues to 3,000/RF.
  It collects available records and independently checks scoped cleanup, including volumes and ENIs.

### First cloud startup attempt: stopped before any isolation

- Workflow `electcal-rf357-t1-20261118a` allocated the 18-VM fleet, but every cohort failed its bootstrap-membership
  gate before any isolation. **Zero calibration trials/samples** were collected; the full run did not start.
- All 18 instances were independently confirmed terminated. Scoped cleanup verified deletion of the three VPCs,
  peerings, route tables/gateways/groups/keys, nine subnets, and all tagged ENIs/volumes. No billable resources
  were retained for debugging. Compute estimate **$2.2177**; cumulative build + startup compute **$3.2687**, plus
  small ancillary charges. Evidence lives under `outputs/tidb/electcal-rf357-t1-20261118a/`.
- Existing diagnostics retained bootstrap controller errors and fault-agent initialization, but not enough
  startup server logs to conclusively identify the cause on the terminated instances. No leader capture directory
  was collectable on any voter. Reproducing the exact cloud PD/TiKV settings locally succeeded, ruling out a
  simple TOML/timer/labels or baseline RPC incompatibility.
- Offline source audit found a concrete lifecycle hazard: systemd's `RemoveIPC` path can recursively remove
  ordinary-user-owned `/dev/shm` files/directories when login sessions end, even if a system service uses that UID.
  This is a **candidate cause, not a claim proved from the lost server logs**. The implementation now uses the
  ordinary `/run` tmpfs outside POSIX IPC cleanup, with a directory-existence health gate. No binary rebuild is
  necessary; the hook already takes its directory from the environment.
- Before another full allocation, validate one RF3 startup using **only four VMs**, without faults or counted
  trials. Only then allocate RF5/RF7 and run all three measured cohorts in parallel. On every startup failure,
  retain agent/PID/directory state, PD stores/Regions/operators, systemd status and bounded server startup logs
  **before** teardown. Do not repeat the blind 18-VM bootstrap attempt.
- The next invocation declares prior spend conservatively as **$4.00**, and the launcher rejects any lifetime
  envelope whose prior spend + worst-case four-hour compute + $4 ancillary reserve exceeds the original $60.
  Full proposed ceiling at that declaration is **$57.392**, not a new budget authorization.
- This retry is still gated on local tests and successful four-VM startup; no invalid/partial data is promoted.

Relevant lifecycle source: https://github.com/systemd/systemd/blob/v255/src/shared/clean-ipc.c and
https://github.com/systemd/systemd/blob/v255/src/login/logind-user.c .

## 8. Successful pilot, runtime gate and scope decision

Run `electcal-rf357-t1-20261118b` passed no-fault RF3 startup validation, then ran **30 physical leader-isolation
trials per RF concurrently**. All **90 source-timed trials** passed the clock, identity, higher-term replacement,
write-confirmation, heal and catch-up gates. The /run-based source files were retained successfully. Raw source
captures and fault timestamp arithmetic were rechecked locally. This is a pilot, **not a 3,000-sample profile**.

| RF | N | Mean election s | Median s | Min s | Max s | Max audited timing uncertainty | Mean full cycle s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 30 | 4.722706 | 4.724009 | 3.918813 | 6.521641 | 2.0511 ms | 9.198381 |
| 5 | 30 | 4.265319 | 4.053357 | 3.811150 | 8.846405 | 1.9662 ms | 9.138253 |
| 7 | 30 | 4.106125 | 4.035730 | 3.860146 | 5.023633 | 2.0941 ms | 9.607142 |

Effective startup configuration was checked: 100 ms base tick, election/min/max ticks 10/10/20, heartbeat ticks 2,
lease 900 ms, hibernate-regions=true. The low-load pilot's measured total is not simply Uniform(1,2)+one RTT.
In the first RF3 example, diagnostic log prints place the surviving candidate's campaign about 4.43 s after
isolation, real voting around 4.49 s, and Leader around 4.55 s; the precise file capture gave 4.552602 s. These
**ordinary log phase times are qualitative only**, not the primary measurement clock. Much of the observed delay
preceded campaigning. Hibernation/wake-up behavior is a possible factor; no unverified causal claim or configuration
change is used to erase the measured delay.

At the slowest measured cycle mean, 3,000 separate physical trials/RF need **about 8.01 h in parallel**, before
one-time setup/cleanup; roughly **$99 compute** for that interval alone. Thus the original four-hour/$60 scope was
not feasible. The runtime gate stopped **before the full phase**, rather than weakening reset gates or collecting
incomplete data and promoting it. Cleanup verified deletion of 18 instances, all tagged network resources/keys,
ENIs and volumes in the three Regions. There are no study VMs left running while awaiting user feedback.

Pilot compute estimate: **$2.8267**. Cumulative build + failed startup + pilot compute estimate: **$6.0954**,
plus storage/IPv4/transfer. These are launch-to-termination-request price estimates, not a bill. Before any new
allocation round cumulative prior spend up conservatively and include it in the financial envelope.

Evidence: `outputs/tidb/electcal-rf357-t1-20261118b/{pilot-summary.json,cleanup.json,cost-estimate.json}` and retained
cohort trial/cycle/fault/source-capture files. No default profile changed.

### Choices requiring review before another paid run

1. **Batch five real Raft groups per host fault (recommended within the original $60).** Use the five initial
   TiKV Regions, with all five leaders placed on the selected store before isolation. Hold the same physical
   leader partition once, measure all five actual elections from their source captures, confirm all groups,
   then reconnect/catch up. **600 physical faults/RF x 5 elections = 3,000 election observations/RF**. Run the
   RF3/RF5/RF7 clusters in parallel across the same three AWS Regions. This is a **new five-active-group workload
   profile**, not silently pooled with the one-target-Region pilot. Retain fault-group IDs and whole five-election
   vectors; uncertainty is clustered by physical fault/time block, not falsely IID across 3,000 observations.
   Keep clock/health/censoring gates and the $60 cumulative budget; use a shorter affordable lifetime and a new
   pilot to verify runtime. No extra measurement VMs or binary rebuild needed.
2. **Retain one measured Region per physical fault and 3,000 physical trials/RF.** At observed cycle time, plan
   about 8 h plus setup. A proposed **$140 total cap** accommodates the already spent amount, the unchanged 18-VM
   fleet, a maximum ten-hour VM backstop (~$123.48 compute), and ancillary reserve. This is **not authorized** by
   the earlier $60 selection; require explicit approval before changing caps/timeouts.
3. **Collect 1,000 physical trials/RF (3,000 total)** within the original $60. Expected about 2.7 h of cycles plus
   setup; reduce lifetime to an affordable ceiling after accounting for prior spend. Less tail precision and
   explicitly fewer than the requested 3,000 per deployment. Requires approval of the count change.
4. Stop after the pilot; preserve the validated tooling and descriptive pilot only.

Do not start another fleet or reinterpret correlated elections as independent physical trials without that
choice. Clock/file instrumentation remains the user's small direct-capture method in every option.

## 9. Discrepancy traced before choosing another large run

Follow-up diagnostics on 2026-11-19 explain the timer mismatch: hibernated followers may stop logical Raft
clock progression. The network DROP experiment waits for transport failure; configured gRPC timeout3s is also
used as TCP_USER_TIMEOUT, then Unreachable/StoreUnreachable wakes followers into Chaos and schedules ticks.
The source's missing-tick accounting predicts another ~0.3–1.2 s to first campaign in the common idle state,
matching the retained transport-to-campaign gaps (0.303–1.213 s in 90/90 trials). The vote exchanges themselves
are short, not four seconds long.

Three local controls per condition support the path with the same nominal1s settings: process pause with
hibernation on gives no election within12s; hibernation off gives 1.05–1.10s; process exit/closed connections
with hibernation on gives 1.22–1.51s. These are local mechanism controls, not new AWS calibration samples.
No new VMs/builds or AWS spend were needed. See `docs/plans/tikv-election-delay-trace.md` and its source/evidence
links for the causal timeline, limitations and reproducible control. No simulator defaults changed.

The next profile must specify hibernation and failure-detector/fault mode as well as RF/topology. A network
blackhole, process pause and process exit must not silently share one universal measured election clock.
Do not subtract3s from pilot samples or automatically turn hibernation off and resume large sampling.

Source links:
- https://github.com/tikv/tikv/blob/v8.5.8/components/server/src/setup.rs#L155-L163
- https://github.com/tikv/tikv/blob/v8.5.8/components/tikv_util/src/logger/mod.rs#L98-L110
- https://github.com/tikv/tikv/blob/v8.5.8/components/tikv_util/src/logger/mod.rs#L598-L608
- https://github.com/tikv/raft-rs/blob/ad13f3d90780f53aea2488c6a4b76c0d334bf136/src/raft.rs#L1176-L1277

## 10. Resume request after the hibernation-off control (2026-11-21)

The user requested continuing the overall timing study after the successful hibernation-off RF3 WAN check.
This authorizes resuming the scientific objective, **not silently increasing the existing $60 cumulative cap**.
No new full-study fleet has been launched while resolving the financial/lifetime gate below. This section
supersedes the earlier instruction to preserve the implicit hibernation setting: the resumed study explicitly
uses `hibernate-regions=false`, with all other consensus/transport settings unchanged.

### Fixed resumed measurement design

- Fresh, independent RF3/RF5/RF7 clusters across Virginia/Ohio/Oregon with the existing (1,1,1), (2,2,1), (3,2,2)
  voter placements: **18 i4i.2xlarge VMs**, including three separate PD/controllers, measured in parallel.
- Same verified instrumented TiKV v8.5.8 binary and direct nonretrying RawPut probe; no new build VM.
- Hibernation disabled; base tick100ms, heartbeat2, election/min/max10/10/20, lease900ms, pre-vote enabled,
  gRPC keepalive time10s/timeout3s. Verify effective configuration on every voter before faults.
- One designated Raft Region and one leader-peer blackhole per physical trial, with the same low-load writer,
  seeded balanced old-leader schedule, 1–1.2s quiet gate, source timestamps, clock/health/identity checks,
  write confirmation, unconditional heal, 15s fault lease, and full catch-up/reset verification.
- New 30/RF pilot, then continue only if measured complete-cycle time plus 15% margin, startup/cleanup reserve,
  and worst-case lifetime costs fit the selected envelope. Within-run valid pilot samples may count toward
  that run's target; exclude both the earlier hibernation-on pilot and the separate six-trial diagnostic.
- Never use five correlated elections from one host fault as five independent physical samples. No relaxed
  timestamp, censoring, healing, membership, or reset gate to meet a count or budget.

### Updated arithmetic and decision required

The hibernation-off RF3 check measured **5.967218s per complete physical trial/reset cycle** despite only 1.405s
median recovery. At that observed cycle, 3,000 trials require **4.972682h** before startup/cleanup. RF5/RF7 still
need their new pilots; these are planning estimates, not promised runtimes.

At the existing quoted fleet rate **$12.348/h**, that sampling interval alone costs about **$61.40 compute**.
Historical compute is approximately **$6.44** including the latest $0.343 check; conservatively reserve **$9**
for historical compute/ancillary charges and **$4** for new ancillary charges. The original cap then permits
only **3.806h** of whole-fleet time. Even the existing four-hour lifetime envelope is **$62.392**, so the current
launcher correctly refuses it. A request to continue does not justify bypassing that guard.

Choices presented before resuming; **the user selected option 1 on 2026-11-24**. Options 2/3 remain unselected:

1. **Preserve 3,000 physical trials/RF (9,000 total), raise the cumulative cap to $100.** Expected roughly
   5–6h, conditional on the new pilots; proposed maximum seven-hour instance backstop. The quoted worst-case
   envelope is `9 + 18*0.686*7 + 4 = $99.436`. Update controller/SSH deadlines and budget/lifetime guards
   consistently, test and commit those exact source inputs before allocation, and stop if pilot projection
   exceeds that window. This is not permission for unbounded retries or an eighth hour.
2. **Keep $60 and reduce to 1,000 physical trials/RF (3,000 total).** Proposed three-hour instance backstop:
   `9 + 18*0.686*3 + 4 = $50.044`. Requires explicit acceptance of the smaller dataset and exact-count audit
   changes; do not label it the originally requested 3,000-per-deployment calibration.
3. **Keep $60 and first investigate harness overhead without relaxing measurement/reset gates.** Hold the full
   fleet until an approved small validation demonstrates sufficient end-to-end cycle improvement; retaining
   all 9,000 physical trials inside the remaining budget is not currently established.

After selection: update this section with the exact approved command, count, spend and deadline limits;
run the relevant offline regression suite, verify committed input/build/probe provenance, then launch only
that bounded study. Collect/checkpoint and supervise per-cohort progress; collect and scope-teardown on any
validity/runtime failure. Independently verify owned instances, networks, keys, ENIs and volumes are gone
before reporting completion or awaiting another decision. A partial/censored run is not a completed profile.

## 11. Approved full-study resumption (2026-11-24)

The user explicitly selected **$100; 3,000/RF**, preserving **9,000 physical trials total** and approving a
**seven-hour instance backstop**. This supersedes the earlier $60/four-hour ceiling for this resumed study;
it does not authorize an eighth hour, extra clusters, or unbounded retries. A fresh AWS Price List GetProducts
check at 2026-11-24 21:47 UTC confirmed **$0.686/h** for Linux/shared on-demand i4i.2xlarge in all three Regions.
Reserve **$9 prior spend + $4 ancillary**, for a worst-case quoted envelope of **$99.436**.

Execution details, fixed before allocation:

- Use the fixed measurement design in Section 10, with hibernation false and otherwise unchanged Raft/transport
  settings. All earlier pilot/control samples are excluded. Exactly 30 fresh pilot trials/RF may count toward
  that same run's exact 3,000/RF target if validity and runtime gates pass without changing configuration.
- Keep the staged four-VM RF3 no-fault startup gate before allocating the other 14 VMs. Verify all 15 running
  voters' effective configurations. No new source build or RTT-only fleet.
- Pilot controller cap **15 minutes**. Full controller/SSH phase cap **390 minutes** (6.5h), independent of
  the **seven-hour** per-instance termination backstop. Shared controller new-trial deadline is **15 minutes
  before the global lifetime**, leaving time to heal, fetch evidence and delete owned infrastructure.
- Require pilot projection plus **15% margin**, elapsed startup and a **15-minute cleanup reserve** to fit
  both the global lifetime and the full-phase cap. Stop/collect/teardown on a failed validity or projection gate.
- Supervise all cohorts' external progress while the phase runs; checkpoint locally and emit periodic combined
  progress and all terminal/failure states. Do not leave a completed/failed fleet up awaiting feedback.
- Before the large collection, make selection of the primary event explicitly use the **first** replacement
  Leader source record, not merely the highest term in one poll. Drain again after discovery to close ordinary
  cross-node polling races; reject stale/ambiguous evidence rather than ignoring it. Retain the existing write
  confirmation and all clock/health/heal/reset gates. The full auditor independently rechecks first-event
  selection from all retained source files. This preserves the endpoint already defined in Sections 1/10;
  it does not alter TiKV's consensus implementation. Pilot cycle timing must include this observer work.
- Export exact empirical profiles only after all 9,000 physical trials and reset gates are independently
  audited. Label hibernation-off/transport settings explicitly in profile identity and metadata. Keep profiles
  next to evidence; no automatic generic simulator-default/cache migration from an incomplete dataset.

Exact planned launch after offline tests and committing the measurement inputs:

```bash
/home/ubuntu/.cache/powder/venv/bin/python -u infra/tidb/run_election_calibration.py \
  --yes --prior-spend-estimate-usd 9 \
  --build-dir outputs/tidb/election-build-20261118-181136 \
  --probe /tmp/powder-electionprobe \
  --handle electcal-rf357-h0-t1-20261124a
```

The run manifest records the source commit and hashes, all effective settings, pilot projection, per-cohort
progress, budget envelope and final outcome. Retain raw attempts even on failure; verify exact-handle cleanup
including instances, network/key resources, ENIs and volumes. Never touch other project or untagged resources.

Prelaunch validation: **254 offline tests passed** on 2026-11-24, including the full 18-VM/pilot-to-3,000 control
flow with synthetic failures, seven-hour/$100 bounds, progress scope/error handling, first-event/poll-race
selection, independent source ordering, and rejection of profile export until every cohort audits. The direct
probe checksum still matches the successful WAN control. The live TiKV binary/timing patch is unchanged.

## 12. Resumed pilot passed validity; full phase stopped by runtime gate (2026-11-24)

Run `electcal-rf357-h0-t1-20261124a`, source commit `727f1a2cac49a87f528f82a31b09946a7b573297`, deployed the
approved 18-VM fleet after the staged RF3 startup gate. All 15 voters' actual hibernation-off and unchanged
Raft/gRPC settings were verified. **All 90 physical pilot trials, write confirmations, heals and catch-up/reset
checks passed**, independently re-audited against the source files and fault/clock records. No full batch started.

| RF | Pilot N | Median recovery s | Mean recovery s | Recovery range s | Max estimated uncertainty | Mean complete cycle s |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 30 | 1.346853 | 1.362640 | 0.901026–1.915735 | 1.872084 ms | 5.995795 |
| 5 | 30 | 1.113333 | 1.129144 | 0.904657–1.461039 | 2.016073 ms | 6.367272 |
| 7 | 30 | 1.065153 | 1.114744 | 0.966970–1.418658 | 2.154414 ms | 6.904022 |

The endpoint includes timer phase relative to the last received leader message, so fault-to-Leader values
slightly below one second do not imply a sub-one-second configured randomized election threshold.

RF7's measured full cycle projects the remaining 2,970 trials plus the fixed 60s reserve to **5.712485h**;
with the preregistered 15% cushion this is **6.569358h**, exceeding the 6.5h phase cap by **249.689s**. Including
already elapsed setup/pilot and the 15-minute cleanup reserve gives a lower bound of **7.018325h**, just beyond
the seven-hour lifetime. The runner correctly stopped before `--target 3000` rather than altering gates.
The earlier six-RF3-trial planning estimate was too optimistic for RF7's observer/reset overhead. This was
**not a TiKV election failure or invalid timestamp dataset**.

The first supervision read occurred before ten-trial progress checkpoints were available. Its `completed=0`
values were fallbacks for unavailable reads, not physical zero-trial measurements. Direct read-only checks
then confirmed the pilot was advancing and checkpointing normally.

Runner cleanup completed **2026-11-24 22:21:05 UTC**. An independent AWS scan at **22:22:44 UTC** confirmed
all 18 instances terminated and no owned network, key, ENI or volume resources remaining. No other project
resources were touched. Conservative compute estimate for this attempt: **$3.16246**, plus ancillary charges;
cumulative calibration compute estimate approximately **$9.60086**, not a bill.

Evidence: `outputs/tidb/electcal-rf357-h0-t1-20261124a/` contains `pilot-summary.json`, `pilot-elections.csv`,
`pilot-evidence-hashes.json`, `audit-pilot.py`, the manifest, current AWS pricing quote, command, cost estimate,
and both cleanup proofs. Full raw trial/source/fault data remain locally retained; private configurations,
SSH keys and ordinary logs remain ignored. Audit command:

```bash
/home/ubuntu/.cache/powder/venv/bin/python -I \
  outputs/tidb/electcal-rf357-h0-t1-20261124a/audit-pilot.py
```

**Not completed:** 3,000/RF, full empirical profiles, or simulator-default promotion. The existing strict full
analyzer and renderer must continue to reject this 30/RF pilot as a completed distribution.

Before another paid attempt, reserve prior spend conservatively as **$13**, not the now-stale $9. At unchanged
18-VM/seven-hour limits, `13 + 86.436 + 4 = $103.436` exceeds the still-approved $100 cap; do not bypass the
financial guard or restart automatically. Two possible next steps, neither yet selected:

- Keep $100 and first reduce **observer RPC overhead**, without shortening the quiet interval, skipping any
  clock/health/first-event/write/catch-up gate, changing the physical fault count, or modifying TiKV. A proposed
  batched clock/health/source snapshot could replace redundant WAN request waves. Require a written design,
  offline validation, an affordable shorter lifetime and a fresh pilot before any more full-fleet allocation.
- Preserve the current measurement workflow and explicitly approve **$120 cumulative / eight-hour backstop**.
  With $13 prior and $4 ancillary reserves, the worst-case quoted envelope is **$115.784**. This would leave
  room for the measured RF7 projection and its existing cushion, but is not authorized by the $100 selection.

## 13. Completed: 3,000 physical trials per RF (2026-11-26)

After the observer batching (`tikv-election-observer-batching.md`) and the user's $200 decision, run
**`electcal-rf357-batch-h0-t1-20261126c`** (source `240170a`) completed **exactly 3,000 physical leader isolations per RF,
9,000 total, with zero censored or invalid trials**. The strict analyzer independently re-audited every trial against
the retained source captures, fault/heal audits, clock bounds, first-event selection, write confirmation and balanced
old-leader schedule, and exported three exact empirical profiles. Fresh 18-VM fleet, hibernation off, nominal 1 s
timeout, 900 ms lease, pre-vote, gRPC 10 s/3 s, batched observer, Virginia/Ohio/Oregon placements as in Section 0.

| RF | N | Mean s | p50 s | p90 s | p95 s | p99 s | Max s | Max timing uncertainty | Mean cycle s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3000 | 1.398 | 1.306 | 1.753 | 1.895 | 3.172 | 5.588 | 2.126 ms | 5.37 |
| 5 | 3000 | 1.189 | 1.138 | 1.427 | 1.531 | 2.070 | 4.140 | 2.001 ms | 5.39 |
| 7 | 3000 | 1.135 | 1.096 | 1.314 | 1.391 | 1.938 | 2.767 | 2.112 ms | 5.94 |

Profiles: `outputs/tidb/electcal-rf357-batch-h0-t1-20261126c/analysis/election-rf{3,5,7}@v1.json`, IDs
`election/tikv8.5.8-hibernate-off-grpc3s-rf{N}-t1-va-oh-or@v1`, each 3,000 samples loading as an exact
`Mixture(Constant)`; profile SHA-256 RF3 `f22ba7b0…00cb0`, RF5 `b2dc39c6…77a82`, RF7 `494f5968…63acb`. Figure:
`analysis/election-distributions.{png,svg}`. Raw trial records are committed gzip-compressed; each decompresses to the
`raw_trials` SHA-256 recorded in its profile. First-2,400 vs last-600 chronology summaries are in `summary.json`
(descriptive only, not an IID proof).

**Why some elections take well over 2 s (confirmed 2026-11-27).** Of the final run's 161 elections above 2.2 s
(116 RF3, 25 RF5, 20 RF7), **160 used two or more Raft terms**, i.e. at least one real-vote round produced no leader and
Raft retried after a fresh randomized timeout. Each extra term adds about 1.4–1.5 s (one Uniform(1,2) s timeout): RF3
medians are 1.293 s with 1 term (n = 2,877), 2.824 s with 2 (n = 112), 4.131 s with 3 (n = 10) and 5.588 s with 4 (n = 1).
Attempt 2 (`electcal-rf357-batch-h0-t1-20261126b`, same configuration) retained full TiKV logs because it ended in
failure: **all 163 of its multi-term elections were split votes**, with two or more survivors becoming candidates in the
same term. Typical RF3 trace (`rf3-00005`): both survivors time out 4 ms apart, grant each other's pre-vote (pre-vote does
not commit a vote), both become candidates in term 16, each votes for itself and rejects the other (1 of 2 votes each),
then `rf3-v1` fires first after a new timeout and wins term 17 at +2.840 s.

RF3 is most exposed because its two survivors have no third voter to break a tie; in RF5/RF7 the remaining voters back
whichever request arrives first, so a collision becomes a split only if they divide evenly. Two survivors collide when
they last heard the same heartbeat and draw the same 10–19-tick (100 ms) threshold, firing within roughly one vote-request
delay of each other. That window is wider when a survivor is in Oregon (~60–70 ms from the East) than for a Virginia+Ohio
pair (~13 ms). This matches RF3's slow rate by old-leader location: 6.0% (Virginia), 4.5% (Ohio), 1.1% (Oregon).

The remaining case (1 trial in the final run; 4 in attempt 2, all RF3) used a single term: pre-vote rounds failed without
consuming a term. In attempt 2's `rf3-00419` a survivor timed out at +0.912 s (its timer started at the last heartbeat
before the fault) and its pre-vote was **ignored because the other survivor's leader lease had not expired**, costing one
more timeout. One further trace (`rf3-01830`) shows pre-vote rounds going unanswered for about 2 s without a logged reason.
These are real TiKV behaviors under this configuration and are included in the profiles; nothing is filtered.

Spend: this run **$63.37** compute (5.13 h); all calibration attempts about **$133.41** compute, plus small ancillary
charges, under the $200 cap. All 18 instances and owned network/key/ENI/volume resources were deleted and independently
verified. Earlier partial runs (90 + 332 + 8,411 valid trials) are retained but not merged (single-deployment audit).

**Model integration (2026-11-27).** The profiles are committed under `data/election_profiles/` (pinned SHA-256) and loaded
by `powder.faults.election_profiles.measured_election_times()` / `measured_raft_protocol()`. `RaftLikeProtocol` accepts an
`ElectionTimesByRSMSize` and selects the law by the RSM's size: the Markov builder uses `election_rate_for(n)` (1/mean
for that size), the Python simulator samples by `target_cluster_size`, and the Rust job serializer writes that size's
exact mixture (no engine change). Sizes other than 3/5/7 use the nearest measured size, ties to the smaller (slower);
`strict=True` rejects them. The paper-figure pipeline (`scripts/figs/common.protocol()`) now defaults to the measured law
(`legacy_exponential=True` reproduces Exp(0.2/s)); size-dependent laws get a separate centroid-cache namespace. Standalone
experiment scripts that construct `RaftLikeProtocol(election_time_dist=Exponential(0.2))` explicitly are unchanged.

**Superseded note:** no simulator default, factory or cache key has been switched to these profiles. They describe this
hibernation-off, three-region, T = 1 s, low-load, peer-blackhole configuration only; extending them to default TiKV
(hibernation on), other timeouts/placements, crash/pause faults or quorum loss would need separate measurement or an
explicit, reviewed approximation. Rerunning the availability what-if with these laws is a separate, proposed step.
