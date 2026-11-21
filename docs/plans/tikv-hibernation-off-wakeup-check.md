# TiKV hibernation-off WAN wake-up check

Date: 2026-11-21. Branch: `raft-election-spurious-1x`.

## Authorization and scope

The user explicitly requested changing `hibernate-regions` to `false` and launching a new deployment to test the effect. This is a **small mechanism check**, not authorization to resume the 3,000-per-RF calibration. It follows the RF3, 3–6-fault diagnostic scope in `tikv-election-delay-trace.md`. No measured profile or simulator default is promoted.

## Exact experiment

- One new RF3 cluster: one voter each in Virginia (`us-east-1`), Ohio (`us-east-2`), and Oregon (`us-west-2`). A separate controller/PD VM is in Virginia: **four `i4i.2xlarge` VMs total**, local NVMe, scoped fresh infrastructure.
- Reuse the already-built TiKV v8.5.8 binary and its minimal source Leader-timestamp hook. Verify checksums and the prior builder's cleanup; no new build VM.
- **Only consensus-mode change from the retained WAN pilot: `raftstore.hibernate-regions = false`.** Keep 100 ms base ticks, heartbeat2 (200 ms), election10/min10/max20 (10–19 randomized ticks), lease900ms, and pre-vote. Keep gRPC keepalive time10s/timeout3s unchanged.
- Explicitly verify effective runtime configuration on all three voters before installing any fault. A mismatch or failed startup stops the check.
- Same light, closed-loop RawKV workload targeting approximately 10 writes/s, same probe key, catch-up fence, leader preparation, 1–1.2 s quiet interval, and clock/trace gates as the earlier pilot. The writer remains aimed at the old leader during isolation, as before; this is not a production client-routing benchmark.
- **Six physical packet-blackhole trials**, using the existing seeded RF3 schedule: each voter is the pre-fault leader twice. No RF5/RF7 hosts and no automatic expansion to a pilot/full study.
- Same private voter-peer `DROP` isolation, leaving controller/PD/SSH paths intact. Retain the existing 12 s observation limit, 15 s local fault lease, unconditional heal, and complete reset/fence gate between trials. A failed, invalid, or censored trial stops the batch; never silently retry or discard it.

## Measurement and interpretation

Primary endpoint: fault-application interval midpoint to the first post-fault target-Region Leader source event, with per-trial clock/application-window uncertainty. Cross-check selected events against all retained target peer captures. Keep write confirmation separate and retain all six outcomes.

Retain ordinary logs to compare first surviving-follower pre-vote with transport-unreachable messages. These are coarse asynchronous diagnostics, not precise phase clocks. The expected effect is campaigns at the configured Raft-timer scale without waiting for the unchanged ~3 s transport detector. A six-trial valid set with median recovery below 3 s and coarse campaign ordering consistent with that path supports the intended effect. Report all samples, failures, and ordering exceptions rather than fitting a distribution or treating a retry outlier as impossible. Compare descriptively against the earlier RF3 pilot median 4.724 s (30 samples); this is not a paired confidence-bound or tail study.

## Bounds and cleanup

- **One-hour instance shutdown/termination backstop** installed before package work, a 45-minute active-run deadline, a six-minute startup validation cap, and a ten-minute six-trial controller cap. Collect evidence and tear down immediately on success or failure; do not leave a deployment running while awaiting feedback.
- Existing quote: four VMs at $0.686/h each = $2.744/h. One-hour compute estimate $2.744; reserve $2 for ancillary charges, an incremental allowance of **$4.744 (<$5)**. These are estimates, not an AWS billing guarantee.
- Conservatively reserve **$8 prior spend** (previous measured compute estimate $6.0954 plus ancillary allowance). Projected aggregate allowance $12.744, below the unchanged **$60** overall cap. Do not reuse the stale $4 prior-spend value or the 18-VM/full-study budget envelope.
- Teardown only resources with this exact new handle. Independently rescan owned instances, networks, keys, ENIs, and volumes. Other `Project=powder` resources, including untagged runs, must not be touched. Never use `--all`.
- Preserve private SSH keys/tokens and ordinary raw logs only in ignored run storage; commit only reviewed compact evidence and code.

## Execution

Add an explicit `--wakeup-check` mode to the existing launcher; this mode must select RF3 only, six trials, and the shorter limits. Preserve the ordinary full-study safety gates. Make hibernation explicit in generated configs and manifests and keep local controls able to select either mode without duplicate TOML keys. Run offline regression tests before launching and commit only the relevant source inputs for provenance, as required by the deployment runner.

```bash
/home/ubuntu/.cache/powder/venv/bin/python -m pytest \
  tests/test_deploy_election_fleet.py tests/test_deploy_election_controller.py \
  tests/test_deploy_election_wakeup_check.py \
  tests/test_deploy_election_trial.py tests/test_deploy_election_timing.py \
  tests/test_deploy_election_agent.py tests/test_local_election_diagnostic.py \
  tests/test_election_analysis.py tests/test_election_profiles.py \
  tests/test_prepare_election_build.py tests/test_figs_election_timeout.py

/home/ubuntu/.cache/powder/venv/bin/python infra/tidb/run_election_calibration.py \
  --wakeup-check --dry-run

/home/ubuntu/.cache/powder/venv/bin/python infra/tidb/run_election_calibration.py \
  --wakeup-check --yes --prior-spend-estimate-usd 8 \
  --build-dir outputs/tidb/election-build-20261118-181136 \
  --probe /tmp/powder-electionprobe \
  --handle electcal-hibernate-off-<UTC timestamp>
```

The timestamped handle, exact command, source commit/hashes, per-voter effective configuration, trials, cleanup verification, and estimated cost are recorded under `outputs/tidb/<handle>/`. No paid experiment was launched while writing this plan.

## Prelaunch validation

- 232 offline tests passed, including no-consent/dry-run purity, exact four-VM/six-trial scope, effective-config mismatch rejection, and scoped cleanup after synthetic deployment/config/trial failures.
- The pinned instrumented TiKV binary accepted the generated configuration (`config check successful`). The probe SHA-256 matches the retained WAN pilot exactly.
- Independent review identified executor unwinding as an obstacle to the diagnostic deadline. The short check now performs bootstrap waits, voter setup, and its single-cohort phase in the main thread, with regression coverage that forbids worker creation and checks immediate deadline propagation. Parallelism remains available for the ordinary full-study path.

## Completed result

Run: `electcal-hibernate-off-20261121a`. Deployment source commit: `4c01df687b84d66c2bbdebf1e8ffbf36639396bd`. Same TiKV timing-build SHA-256 `76c7ac4516bc4e2d66c7ed490895bed2251259f41d8a606066761e97487a61b9` and probe as the earlier pilot.

All three running voters reported hibernation **false**, gRPC keepalive **10 s / 3 s**, and all declared Raft timing/lease/pre-vote settings. Six of six physical trials, write confirmations, and post-heal catch-up/reset gates passed. Each voter was the old leader twice. All selected Leader events were independently verified to be the first retained post-fault target-Region Leader, not a later higher-term selection.

| Quantity | Earlier RF3 pilot, hibernation on | New RF3 check, hibernation off |
|---|---:|---:|
| Samples | 30 | 6 |
| Median disconnect-to-Leader | 4.724009 s | **1.405087 s** |
| Mean | 4.722706 s | 1.452129 s |
| Range | 3.918813–6.521641 s | **1.092281–1.779617 s** |

New individual durations, in trial order: **1.742356, 1.779617, 1.386878, 1.092281, 1.423296, 1.288348 s**. Maximum estimated interval half-width: **1.843336 ms**. Ordinary logs place first healthy pre-vote approximately **0.987–1.675 s** after isolation in all six trials, with **no survivor transport-unreachable report preceding recovery**. These phase times remain asynchronous diagnostics, while the primary durations use source captures.

**Conclusion:** the intended effect is demonstrated for this bounded WAN check. With hibernation off, elections no longer wait for the unchanged three-second transport timeout. This is a different explicitly labeled mode from default TiKV, not a new universal recovery distribution. The six samples do not replace the requested 3,000-per-RF calibration, and simulator defaults remain unchanged. Mean complete trial/reset cycle was 5.967218 s, which would still imply about 4.97 h for 3,000 serial RF3 trials before startup; do not silently resume the earlier four-hour study.

All four VMs were terminated on 2026-11-21 at approximately 01:34:22–01:34:23 UTC. Runner cleanup completed by 01:35:31; an independent AWS rescan at **01:37:51 UTC** verified all four terminated and no owned network/key/ENI/volume resources remaining. No other project resources were touched. Conservative compute estimate **$0.343** (all four charged from run creation through cleanup); ancillary charges extra, not a bill.

Evidence under `outputs/tidb/electcal-hibernate-off-20261121a/`: `wakeup-check-summary.json`, `wakeup-check-elections.csv`, `wakeup-check-evidence-hashes.json`, `manifest.json`, `cleanup.json`, `cleanup-independent.json`, and `cost-estimate.json`. Private agent/controller configuration and ordinary full logs stay ignored.

Audit command:

```bash
/home/ubuntu/.cache/powder/venv/bin/python -I scripts/analyze_election_wakeup_check.py \
  outputs/tidb/electcal-hibernate-off-20261121a \
  outputs/tidb/electcal-rf357-t1-20261118b
```

Final offline regression set: **237 passed**, including diagnostic audit rejection of other modes, incomplete cleanup, and insufficient physical trials. The live CLI completed with exit status 0.
