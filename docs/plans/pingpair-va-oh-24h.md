# 24-hour Virginia ↔ Ohio delay, jitter and pause measurement

Date: 2026-12-01. Branch: `raft-election-spurious-1x`.

## Why and authorization

The election-timeout what-if (v4, `figs-02-raft-election-spurious.md`) showed that short election timeouts hinge on how
often single heartbeats are delayed by roughly 1–25 ms. No published AWS (Nitro) measurement pins that down, and the
two Pingmesh-based lognormal fits differ by orders of magnitude. The user asked for a 24-hour test with two machines
pinging each other, and chose **Virginia ↔ Ohio** (the link most RF5/RF7 quorums use, ~13 ms round trip).

## Setup

- Two `i4i.2xlarge` (8 vCPU, Nitro) on demand: `pp-a` in us-east-1, `pp-b` in us-east-2, fresh scoped VPCs with
  peering (same network planner and teardown as the election fleets). Ubuntu 24.04.
- Host quieting before any package work: apt timers and unattended-upgrades disabled, needrestart list-only
  (`election_fleet.QUIET_HOST`). Chrony on the AWS time service (169.254.169.123).
- Self-termination backstop: **26 h**. Measurement: **24 h**, then collection and scoped teardown.

## What each machine measures (both directions, simultaneously)

`infra/tidb/pingpair/` (Go, stdlib only, static binary) plus `pausecheck/pausecheck.c` (static C):

| Stream | Where | Meaning |
|---|---|---|
| `udp_rtt` | prober | 1 kHz UDP probe → peer echo → back (monotonic clock) |
| `udp_fwd_oneway`, `udp_rev_oneway` | prober | per-direction delay from chrony-synced wall clocks (absolute value carries the clock offset; variation is exact) |
| `udp_in_gap` | echo server | gaps between the peer's incoming probes: what a heartbeat receiver sees (no in-order coupling) |
| `tcp_in_gap`, `tcp_in_oneway` | TCP receiver | 1 kHz 32-byte frames on one persistent `TCP_NODELAY` connection, like Raft over gRPC: in-order delivery, retransmission stalls |
| `udp_send_lateness`, `tcp_send_lateness` | senders | how late each scheduled 1 ms send fired (OS scheduling/timer stalls on a normal thread) |
| `pause` | `pausecheck` | busy loop on one pinned core: every monotonic gap ≥ 50 µs (hypervisor/OS pauses, independent of the network) |
| counters | both | UDP sent/replied/lost (unanswered after 4.1 s)/late/out-of-order; TCP reconnects; skipped send slots |
| sampler | both | every 60 s: chrony tracking, ENA allowance counters (`ethtool -S`), CPU steal, load |

Storage: per-minute log-binned histograms (200 bins per decade, 1.2% wide, 1 µs–1000 s) for every stream, plus one event record
for each gap ≥ 5 ms, round trip ≥ 25 ms, send lateness ≥ 2 ms, pause ≥ 1 ms, loss and reconnect (capped per stream;
counters keep exact totals beyond the cap). Traffic: about 3,000 small packets/s per machine, far below instance limits.

## Bounds and cost

- Quoted on-demand rate $0.686/h (us-east-1 and us-east-2, checked 2026-11-26). Worst case with the 26 h backstop:
  2 × 0.686 × 26 = **$35.67** compute; expected ~24.5 h ≈ $33.6. Inter-Region transfer ≈ 20 GB × $0.01/GB ≈ $0.20.
- Supervised from this session: progress every 10 minutes, automatic collection and scoped teardown on completion,
  failure or interruption; independent verification that every owned resource is gone. Other `Project=powder`
  resources are never touched.

## Analysis (after collection)

Per direction and stream: delay distribution and its tail (P50–P99.999, maximum); rate of gaps ≥ 2, 5, 10, 25, 50 ms
per hour; whether gaps coincide on both hosts or with host pauses (separating host stalls from network delay); a
lognormal (and shifted-lognormal) fit with σ, compared with the Pingmesh-based 0.69 and 1.45; then feed the measured
gap distribution into the v4 jitter model in place of the assumed lognormal.

## Smoke run (2026-12-01)

`pingpair-va-oh-smoke-20261201`, 5 minutes (us-east-1a ↔ us-east-2a): deploy, cross-Region SSH, all three services,
collection, teardown and independent verification all worked; about $0.21. First numbers: round trip ≈ 11.5 ms, largest
incoming heartbeat gap 5.0 ms, ENA allowance counters unchanged, CPU steal ≈ 0.02%. Three fixes before the 24 h run:
(1) the 1,509 "lost" probes on pp-a were sequence numbers 1–1,509, sent before pp-b (started 1.5 s later) was
listening, so probing now waits 10 s after start; (2) 40 bins per decade (~0.7 ms at an 11.5 ms round trip) were too
coarse for delay percentiles, so bins are now 200 per decade; (3) the analyzer now counts excess over the median for
delay streams and reads the bin resolution from each run's `meta.json`.

## Results (2026-12-01 01:33 → 2026-12-02 01:37 UTC)

Run `pingpair-va-oh-20261201-013343`: pp-a us-east-1a ↔ pp-b us-east-2a, 24.07 h, about **$33.02** compute; both instances and all owned
network/key/ENI/volume resources deleted and independently verified. About 86.4 million UDP probes and 86.4 million TCP
heartbeats per direction. ENA allowance counters never increased; clock offset stayed within 23 µs; overall steal ≈ 0.001–0.005%.

**Delay.** Round trip p50 11.42 ms, p99 13.57 ms, p99.99 15.05 ms, max 45 ms. The Virginia→Ohio one-way delay was 5.1 ms at the
median but sat about 2.2 ms higher for more than 1% of samples, which looks like a route change for part of the run.

**Heartbeat gaps at the receiver, steady state** (events per day at 1 kHz; outside the 16:40 episode):

| Gap ≥ | Ohio→Virginia UDP | Ohio→Virginia TCP | Virginia→Ohio UDP | Virginia→Ohio TCP |
|---:|---:|---:|---:|---:|
| 2 ms | 242 | 205 | 253 | 431 |
| 5 ms | 38 | 54 | 27 | 103 |
| 10 ms | 20 | 27 | 12 | 86 |
| 20 ms | 6 | 5 | 5 | 7 |
| 50 ms | 0 | 0 | 0 | 0 |

**One correlated disruption (≈16:40:20 UTC), Virginia→Ohio only:** a ~330 ms blackout (661 round trips lost, UDP heartbeat gap
331 ms) followed by ~1.5 min of intermittent loss (695 more). TCP retransmission back-off stretched it to heartbeat gaps of
**672 ms and 1,575 ms**, longer than TiKV's 1 s election timeout. Ohio→Virginia saw no gap ≥ 5 ms during it. Apart from it, loss
was isolated single packets, about 1 in 3 million.

**Sources of the large gaps.**
1. TCP retransmission after one lost segment: ~16–19 ms (one round trip plus detection), dozens per day per direction.
2. Hypervisor steal concentrated on one physical core of pp-b (vCPUs 0 and 4, hyperthread siblings: 15.1 s and 12.7 s of steal
   over 23 h vs ≤ 0.2 s on the other six vCPUs), causing 8–31 ms stalls of the probe process, often 4 s past a minute. The pause
   detector (pinned to vCPU 7) could not see these. Not reproducible locally; treated as real host behavior.
3. Whole-host pauses seen by the pause detector: 4–7 ms, a few per day per host.

**Against the lognormal fits.** Neither Pingmesh-based fit matches: σ = 0.69 predicts ~2,600 gaps ≥ 5 ms per day at 1 kHz
(measured 54–103 on TCP) and almost no 20 ms gaps (measured 5–7/day); σ = 1.45 overpredicts by ~4 orders of magnitude. The
measured body is much tighter, and the tail is a mixture of discrete events rather than a lognormal.

**Implication for the election-timeout what-if.** Per-link events (retransmits, single-core steal) rarely silence a quorum at
once. The correlated directional disruption does: every Virginia→Ohio link stalls together, so it can trigger elections even at
T = 1 s. One such event in 24 h does not pin down its rate.

**Instrumentation lessons.** Run the pause detector on every vCPU and sample per-CPU steal each minute; the shutdown-order
"broken pipe" at the end is expected.

Evidence: `outputs/pingpair/pingpair-va-oh-20261201-013343/data/<host>/*.jsonl.gz` (all summaries, events, pause and system samples), `analysis/summary.json`,
`percpu-steal-snapshots.jsonl`, manifest, cleanup and cost records. Analysis: `scripts/analyze_pingpair.py`.

## Follow-up: 1 h run under full load (2026-12-02)

**Why.** The 24 h run had idle hosts: no steady heartbeat gap reached 50 ms. Real TiKV hosts are busy, so the user
asked to verify that bound with every core, memory and the disk loaded on both machines.

**What runs.** Same two hosts and measurement as above (`pp-a` us-east-1, `pp-b` us-east-2, `i4i.2xlarge`; UDP
probe/echo, 1 kHz TCP heartbeat stream, send lateness, pause detector on vCPU 7, minute sampler), launched with
`python infra/tidb/run_pingpair.py --yes --hours 1 --stress --handle pingpair-va-oh-stress-<UTC>`. On both hosts,
for the whole measurement, at normal priority (the probes get no priority boost):

    stress-ng --cpu 0 --vm 4 --vm-bytes 40% --hdd 4 --hdd-bytes 8g --temp-path /mnt/nvme --timeout 3600s

i.e. one CPU worker per vCPU (8), four memory workers churning 40% of RAM, four write-heavy disk workers on the
local NVMe instance store (formatted and mounted at boot; the probes write their own data to the root volume). The
sampler now also records steal per vCPU.

**Bounds.** 1 h measurement; self-shutdown backstop at 3 h; at most 2 × $0.686 × 3 h = $4.12 compute (about $2
expected). Collection and exact-handle teardown are automatic, as in the 24 h run.

**Question answered.** Under load, do all heartbeat gaps and RTTs stay under 50 ms? Compare gap/RTT/lateness/pause
maxima and ≥ 5/25/50 ms rates to the 24 h idle run.

### Results (2026-12-02 04:20 → 05:21 UTC, `outputs/pingpair/pingpair-va-oh-stress-20261202-041658`)

61 min, about 3.56 M heartbeats and 3.56 M UDP probes per direction; teardown verified; ≈ $1.49 compute. Load held
the whole time on both hosts: 0% idle (87–88% user, 11–12% system), load average 18–19, about 24 GB in the memory
workers, disk workers writing to the instance store. Steal stayed near zero (≤ 28 ticks on any vCPU in the hour), so
this run tests load only, not hypervisor interference. The stress-ng log was root-only and was not collected (fixed:
the stress service now runs as `ubuntu`); the sampler's CPU counters are the load evidence.

| Per host (pp-a / pp-b) | Idle 24 h run | Loaded 1 h run |
|---|---:|---:|
| TCP heartbeat gap max | 32.0 / 1,574 ms (disruption) | **19.5 / 22.2 ms** |
| TCP gap p99.99 | 1.6 / 2.2 ms | 7.0 / 7.0 ms |
| TCP gaps ≥ 5 ms per hour | 2 / 104 | 1,667 / 1,566 |
| TCP gaps ≥ 10 ms per hour | 1.1 / 33 | 38 / 30 |
| TCP gaps ≥ 25 ms per hour | — | 0 / 0 |
| UDP RTT max (median 11.5–11.8 ms) | 45.1 / 45.3 ms | 31.3 / 32.0 ms |
| Send lateness max | 4.6 / 30.9 ms | 11.1 / 20.3 ms |
| UDP probes lost | — | 2 / 1 of 3.57 M |
| ENA allowance counters | 0 | 0 |

**Answer.** Under full CPU, memory and disk load, no heartbeat gap, one-way delay or round trip reached 50 ms. The
largest gap was 22 ms and the largest RTT 32 ms (20 ms above the median). Load does shift the small tail: gaps
≥ 5 ms became about 15–800× more frequent (≈ 1,600 per hour) and gaps ≥ 10 ms about 1–35× more (30–38 per hour),
because the senders and receivers now compete with stress-ng for CPU. The pause detector's own maximum (29.5 ms on
pp-a) is that pinned thread being descheduled by stress-ng, not a host freeze. For the what-if this means: under
load, timeouts of 5–20 ms would see many more spurious-election candidates, and 50 ms still has no measured gap
that reaches it.
