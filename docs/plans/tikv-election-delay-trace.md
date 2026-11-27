# Trace the TiKV election-delay discrepancy

Date: 2026-11-19. Branch: `raft-election-spurious-1x`.

**Status: causal mechanism established from retained traces, pinned source and local controls; no new AWS
VMs or TiKV builds needed.** User asked to understand why nominal 1–2 s
Raft thresholds produced roughly 4–5 s disconnect-to-Leader pilot measurements. The earlier sampling/budget
choices remain unselected. Do not run a full sample collection or change simulator defaults during this work.

## Question

Which event/state accounts for the extra seconds between the effective leader partition and the first healthy
campaign? Do not assume hibernation is the cause. Distinguish:

- measurement/identity/fault-installation artifact;
- late leader traffic resetting elapsed time;
- missing/delayed logical ticks;
- hibernation/wake-up state;
- campaign eligibility/suppression or repeated unsuccessful campaigns;
- pre-vote/vote network/persistence latency.

## Existing evidence and bounds

Pinned TiKV v8.5.8 + raft-rs `ad13f3d90780f53aea2488c6a4b76c0d334bf136`, tiny Leader file hook. Pilot has
30 valid physical trials per RF, synchronized AWS NTP, estimated interval uncertainty <=2.1 ms. Startup config
was tick100ms, heartbeat2, min/max election10/20, lease900ms, pre-vote and hibernation enabled. Retained ordinary
logs suggest campaigning begins late, but their async timestamps cannot conclusively time the earlier phases.
All previous study/build instances and scoped resources were verified deleted. Cumulative compute estimate was
$6.0954, plus ancillary charges; reserve prior spend conservatively as $8 for diagnostic budgeting.

## Stage A: zero-new-VM checks

1. Independent read-only audit of harness t0/clock arithmetic, target peer/Region/term identity, data-plane isolation
   and workload/reset behavior, using only the relevant code and retained pilot. No hypothesis-led confirmation.
2. Reproduce on three local pinned TiKV processes with the actual configuration, separate PD and direct RawKV
   probe. Stop/resume ONLY the test-created leader PID as a cheap heartbeat-loss diagnostic. Keep this separate
   from the actual peer-network-partition fault mode; it is not a calibrated election sample.
3. Run a short baseline and a few deterministic faults, collecting the existing precise Leader file and bounded
   diagnostic logs/counters. Always resume/stop/reap exactly the created processes. Never alter the work VM's
   firewall or broadly kill processes. Local process results cannot replace the three-Region measurement.
4. If retained/logical-event evidence resolves a harness artifact, fix and regression-test it before paid work.

## Stage B: temporary source diagnostic tracing, only if needed

Keep the minimal production timing hook unchanged. Use a separately identified diagnostic patch/build that
captures wall/monotonic time at the source, not formatter/collection time. Record only what discriminates causes:

- each actual `Raft::tick` / election-tick counter advance;
- `election_elapsed`, chosen randomized threshold, role, leader ID, term, promotability;
- timer resets from heartbeat, AppendEntries, snapshot or role/term reset, including sender identity;
- first pre-vote, real candidacy and Leader transition;
- TiKV base-tick dispatch, hibernation state and missing-tick accounting;
- effective fault interval and scoped packet-drop counters.

Use compact RAM-backed files outside `/dev/shm` IPC cleanup. Enable tracing only for the short diagnostic;
keep source/binary/patch hashes. Record trace completeness and check overhead against the existing tiny-hook
baseline. Do not infer a production duration law from a heavily traced run.

## Stage C: bounded AWS diagnostic, only if local checks do not resolve it

- One **RF3 cluster across Virginia/Ohio/Oregon**: three i4i.2xlarge voters and one healthy PD/controller.
- Same nominal1s/lease900ms/private-peer partition and light workload as the successful pilot.
- Brief baseline followed by **3–6 physical isolations**, rotating the old leader. Trace last processed leader
  message -> ticks/reset/eligibility -> first pre-vote -> real vote -> Leader. Keep logical counters and source
  time together; no inference from HTTP polling delays.
- If the trace implicates a specific policy, a few explicitly labeled diagnostic controls (e.g. hibernation off)
  may distinguish it; do not silently replace the baseline configuration or call controls production samples.
- All configuration changes and fault modes get separate tags/records. No RF5/RF7 fleet or 3,000-sample run.
- Maximum one-hour diagnostic-cluster backstop, bounded per-trial fault lease and unconditional heal/cleanup.
  Fetch all evidence and verify exact-handle deletion before reporting or awaiting user feedback.

## Spend envelope

The user's existing overall cap is **$60**, not increased. Reserve at most **$8** from the remaining cap for
this diagnostic, including any needed one bounded m7i.8xlarge source build and the four-VM diagnostic:

- optional build: existing120min job/135min termination bounds, ~$3.63 compute maximum at $1.6128/h;
- four i4i.2xlarge VMs: ~$2.744/h combined, <=1h;
- small EBS/IPv4/transfer allowance within the $8 reservation.

Do not overlap builder and diagnostic fleet. Prefer zero-cloud/local checks first. No extra resource/time
extension or sampling-scope change just to force a result. If the diagnostic cannot resolve the issue inside
these limits, stop with the unresolved points and all resources torn down.

## Deliverable

A causal timeline from source records showing which assumption failed, plus a minimal regression test/fix where
appropriate. Clearly separate demonstrated causes from hypotheses and separate diagnostic controls from the
original deployment. No fabricated profiles, no promotion of the 30/RF pilot as a 3,000-sample law, and no
simulator-default change until the timing semantics and supported configuration are established.

## Findings (2026-11-19)

### Dominant delay: hibernated follower -> transport failure -> Raft timer wake-up

The heartbeat/election arithmetic assumed **continuously progressing Raft ticks**. That assumption fails for
TiKV's hibernated followers. The pinned implementation explicitly permits a follower to stop ticking while it
keeps receiving leader data. Therefore an apparently active write workload does not guarantee continuously
running follower election timers. When the leader's peer network is blackholed, the transport notification
can become the wake-up mechanism.

Verified causal path:

```
peer-network DROP
  -> unacknowledged TCP traffic
  -> ~3 s TCP_USER_TIMEOUT / transport failure notification
  -> StoreUnreachable / Unreachable delivered to affected follower
  -> TiKV resets hibernation state to Chaos and registers Raft base ticks
  -> missing ticks are accounted for, remaining election threshold/campaigns run
  -> pre-vote quorum + real-vote quorum
  -> precise Leader file event, around 4 s in the pilot
```

This is **not** a 100-ms network RTT taking four seconds, nor four seconds of vote exchange, nor a clock-offset
artifact. It is TiKV's hibernation/failure-detector path for this blackhole failure mode. The resumed timer need
not add a full fresh Uniform(1,2) interval: missing-tick accounting and any failed campaigns affect the residue.

### Evidence 1: retained WAN pilot

All **90/90** trials have a surviving store reporting the old leader unreachable before the captured recovery.
Diagnostic ordinary-log medians, relative to the fault:

| RF | First survivor unreachable | First survivor pre-vote | Precise total median |
|---|---:|---:|---:|
| 3 | 3.472 s | 4.082 s | 4.724 s |
| 5 | 3.430 s | 3.900 s | 4.053 s |
| 7 | 3.356 s | 3.863 s | 4.036 s |

These are medians of separate event series, not an exactly additive single-trial timeline. Transport/campaign
values are **async diagnostic print times**, so do not claim precise phase latency from them. The final endpoint
comes from the direct file hook. The Leader diagnostic prints agree with the source capture within millisecond
formatting scale at that endpoint; that is a sanity check, not proof bounding all earlier log queue delays.

In **90/90** paired timelines, the first surviving-store unreachable report precedes the first healthy
pre-vote. The gap ranges from **0.303 to 1.213 s**. The source's documented common Idle state has
`election_elapsed=1` and `missing_ticks=6` for election10/heartbeat2. A wake-up schedules a 100 ms base tick;
that first callback replays six missing ticks and one current tick, reaching elapsed8. Threshold10..19 then
fires after **3..12 callbacks from wake-up**, approximately **0.3..1.2 s**. This matches the retained range.
The specific counter values were not directly recorded in the WAN run; this is a source-predicted accounting
match, not a fabricated runtime counter trace.

Artifact: `outputs/tidb/electcal-rf357-t1-20261118b/transport-wakeup-trace.json`.

A separate audit found no multi-second timestamp inflation. Fault-install brackets were only 1.237–2.467 ms;
source time is captured before file I/O; duration excludes polling/preflight/reset/RawPut. Rechecking **all 90**
source files found no selected later Leader replacing an earlier retained post-fault target Leader. The
highest-term selection rule should still be treated carefully for future traces with multiple intervening leaders.

### Evidence 2: exact pinned source/configuration

- `components/raftstore/src/store/peer.rs:1663–1685`: receiving leader data can make it safe to stop follower ticking.
- `components/raftstore/src/store/fsm/peer.rs:2378–2422`: Idle followers defer logical ticks; after waking, missing
  ticks are replayed/accounted for before normal ticking.
- `components/raftstore/src/store/fsm/peer.rs:1565–1585`: an Unreachable/StoreUnreachable for the leader changes a
  follower to **Chaos** and registers its Raft base tick.
- `components/raftstore/src/store/fsm/store.rs:3279–3314`: store transport failure is broadcast as unreachable;
  the pilot has matching `broadcasting unreachable` records for the actual isolated store.
- `src/server/raft_client.rs:716–734`: Raft connections use configured gRPC keepalive settings. Pilot effective
  configuration is keepalive time **10 s**, timeout **3 s**.
- The exact `grpcio-sys 0.10.3+1.44.0-patched` C core sets **TCP_USER_TIMEOUT** from
  `GRPC_ARG_KEEPALIVE_TIMEOUT_MS` in `socket_utils_common_posix.cc:299–365`. A finite keepalive-time argument
  enables it. Thus the 3 s timeout applies to unacknowledged TCP data; it does **not** require first waiting
  the separate 10 s HTTP/2 ping interval. The crate matched Cargo.lock checksum
  `f23adc509a3c4dea990e0ab8d2add4a65389ee69c288b7851d75dd1df7a6d6c6`.

### Evidence 3: controlled local interventions, same 1 s Raft settings

Using the same pinned instrumented TiKV binary, three voters, the same small RawKV workload and one shared
host clock, the following three repeats per condition distinguish the mechanisms:

| Hibernation | Leader fault | Replacement times |
|---|---|---|
| On | SIGSTOP: process paused, kernel TCP sockets remain | No election within **12 s**, all 3 repeats |
| Off | Same SIGSTOP | **1.0986, 1.1024, 1.0484 s** |
| On | Process exit: kernel closes connections | **1.2171, 1.2159, 1.5080 s** |

Disabling hibernation restores the expected timer-scale response even though the leader process remains paused.
Closing the connection supplies prompt transport failure and also restores a timer-scale response with
hibernation enabled. A paused process can still have TCP data acknowledged by its kernel, unlike an IP blackhole;
transport/userland keepalive failure can therefore occur later. Do not generalize the 12 s observation into
"never elects" or reuse these local fault modes as WAN partition calibration samples.

These are **local diagnostic controls**, not the requested large AWS calibration or a new duration law.
All exact test-created processes were reaped. Database data used owned disk-backed temporary directories and
was removed after reaping; source/config/log/capture evidence remains under
`outputs/tidb/election-discrepancy-trace/local/`. A repeated local batch first hit /tmp's data quota; only stopped
known test-created database directories were reclaimed, and later runs use disk-backed owned temporary data,
checkpointed results and dynamic reserved loopback ports. No unrelated processes or data were changed.

Artifact: `outputs/tidb/election-discrepancy-trace/local-controls.json`.
Reproduction: `infra/tidb/local_election_diagnostic.py --binary <timed-tikv> --probe <portable-probe>
--hibernate on|off --fault pause|exit`. The experiment plan's Stage B rebuild and Stage C paid fleet were
unnecessary; **new AWS spend for this tracing was $0**. No VMs were left running.

### Limits and implications

We did not record every internal tick in the original WAN run or execute a new WAN A/B with the TCP timeout
changed. The full path is established by source/configuration, matched retained transport-before-campaign
records and the local hibernation/connection-closure controls; exact sub-millisecond phase attribution is not
claimed. The local controls are a mechanism test, not a substitute for measuring WAN profile tails.

- A nominal 1 s Raft setting is not a 1–2 s wall-clock guarantee while follower ticking is suspended.
- A measured disconnect-to-Leader law depends on **hibernation, transport timeout and fault mode**, not just RF.
  Process exit, process pause and silent packet loss must not silently share one universal empirical clock.
- For pure active-Raft timeout sensitivity, deliberately disable hibernation and label that configuration.
  For actual default TiKV behavior, retain and model the hibernation/wake-up path and representative fault modes.
- Do not simply subtract 3 s from pilot samples or automatically toggle hibernation and call the old/new profiles
  equivalent. Do not silently promote the 30/RF pilot or resume a large collection. The next calibration design
  remains a user decision; simulator defaults and the sampling budget remain unchanged.

Source links (TiKV v8.5.8):
- https://github.com/tikv/tikv/blob/v8.5.8/components/raftstore/src/store/peer.rs#L1663-L1685
- https://github.com/tikv/tikv/blob/v8.5.8/components/raftstore/src/store/fsm/peer.rs#L1565-L1585
- https://github.com/tikv/tikv/blob/v8.5.8/components/raftstore/src/store/fsm/peer.rs#L2378-L2422
- https://github.com/tikv/tikv/blob/v8.5.8/components/raftstore/src/store/fsm/store.rs#L3279-L3314
- https://github.com/tikv/tikv/blob/v8.5.8/src/server/raft_client.rs#L716-L734

### Follow-up: hibernation-off WAN control (2026-11-21)

The user subsequently authorized a new RF3 deployment with hibernation disabled and all other timing settings,
including the three-second gRPC timeout, unchanged. Six physical peer-blackhole trials across Virginia/Ohio/Oregon
all passed: median **1.405087 s**, range **1.092281–1.779617 s**, versus the earlier RF3 median **4.724009 s**.
All six had successful write/catch-up confirmation, and retained diagnostics showed healthy campaigns before any
survivor transport-unreachable report. All four VMs and owned infrastructure were removed and independently verified.
See `tikv-hibernation-off-wakeup-check.md` for exact configuration, bounds, source-timed evidence and limitations.
This confirms removal of the transport wait in the tested active-Raft mode, not a 3,000-sample calibrated law.
