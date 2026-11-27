# Measured Raft leader-election profiles

Exact empirical laws (one `Mixture` of 3,000 `Constant` durations each) used as the default election
time by the Markov and Monte Carlo models. Load them with
`powder.faults.election_profiles.measured_election_times()` or `measured_raft_protocol()`; the model selects
the law by the RSM's size (number of voters).

| File | RF | Mean | p50 | p99 |
|---|---:|---:|---:|---:|
| `tikv8.5.8-hibernate-off-grpc3s-rf3-t1-va-oh-or@v1.json` | 3 | 1.398 s | 1.306 s | 3.172 s |
| `tikv8.5.8-hibernate-off-grpc3s-rf5-t1-va-oh-or@v1.json` | 5 | 1.189 s | 1.138 s | 2.070 s |
| `tikv8.5.8-hibernate-off-grpc3s-rf7-t1-va-oh-or@v1.json` | 7 | 1.135 s | 1.096 s | 1.938 s |

Source: run `electcal-rf357-batch-h0-t1-20261126c` (3,000 audited physical leader isolations per RF), evidence under
`outputs/tidb/electcal-rf357-batch-h0-t1-20261126c/`; method and results in `docs/plans/figs-04-tikv-election-calibration.md`
(Section 13). Measured duration: leader isolation to the new leader's source-timed Leader transition (detection, pre-vote
and voting included; do not add a timeout or vote term).

Conditions: TiKV 8.5.8, `hibernate-regions = false`, gRPC keepalive 10 s / timeout 3 s, nominal 1 s election timeout
(100 ms tick, 10–19 ticks), 900 ms leader lease, pre-vote, Virginia/Ohio/Oregon, low write load, peer-network blackhole
of the leader with a surviving quorum.

Sizes other than 3, 5 and 7 use the nearest measured size, ties to the smaller (slower) one: RF1–4 use RF3, RF6 uses RF5,
RF8+ use RF7. That is an approximation, not a measurement; pass `strict=True` to reject unmeasured sizes.
Not covered: default TiKV (hibernation on), other timeouts or placements, crash/pause faults, quorum loss.

Files are immutable: `measured_election_times()` checks each against a pinned SHA-256 fingerprint. A new measurement
needs a new versioned file. This directory is outside `data/fault_library/` on purpose (the library loader only accepts
fault-library entry kinds).
