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
