# AWS RTT and Raft pre-vote timing calibration

Date: 2026-11-18. Branch: `raft-election-spurious-1x`.

**Status: superseded by `figs-04-tikv-election-calibration.md`; no VMs launched.** The user now wants actual
TiKV leader-isolation measurements at a 1 s timeout, with 3,000 samples for each of RF3/RF5/RF7 across three
Regions. Do not launch this older standalone four-Region RTT fleet. Original proposal follows for history.

The user explicitly authorized
spawning VMs to test cross-region latency. Per the earlier request to understand the exact experiment before
execution, this document specifies the procedure and limits first. VM permission is already granted; the
remaining gate is review of this measurement scope, not reauthorization of generic VM access.

## 1. Why the election model needs another round

The pinned system is TiKV **v8.5.8** (`third_party/tidb/VERSIONS`). Its configuration template enables
`raftstore.prevote=true` and describes a two-phase election. Its Cargo.lock uses raft-rs **0.7.0**, revision
**`ad13f3d90780f53aea2488c6a4b76c0d334bf136`**.

For a normal timeout-driven campaign in that implementation:

1. Election timeout expires; start a pre-election and request pre-votes.
2. After a pre-vote quorum, immediately start the real election and request votes. There is **not another full
   randomized timeout** between successful pre-vote and real-vote phases.
3. After a real-vote quorum, become leader and broadcast appends. Becoming leader appends an empty current-term
   entry; its commit requires replication/acknowledgment beyond winning the election.
4. A deliberate leadership transfer can bypass pre-vote, so do not confuse transfer timings with failure recovery.

Requests fan out within each phase. With n voters and quorum q=floor(n/2)+1, a candidate counts its own vote and
needs q-1 eligible peer responses. Thus a phase depends on the **quorum response time**, not the slowest peer or
an average of all region-pair latencies.

The earlier figure's fixed **100 ms** term represents only one assumed successful vote round. The analytic
spurious-election filter assumes pre-vote, but the recovery clock does not separately charge for it. That is a
known timing gap, not an AWS latency measurement. A more explicit successful-campaign model is:

```
detection wait + pre-vote quorum response + real-vote quorum response
```

Time to the first successful commit additionally includes replication/persistence/catch-up work. Keep that
endpoint separate from "leader elected". First measure transport; do not silently relabel two TCP exchanges as
an actual Raft election. Ordinary WAN jitter, election retries, deadline phase and split votes also require
more than simply doubling the old fixed 100 ms term.

## 2. Evidence available before launching anything

- Official AWS Infrastructure Performance measures **synthetic RTT**, summarized as **p50 for five-minute
  intervals**, across AWS-managed probes. It is not an application's RPC distribution and provides no p99.
- A read-only query for the six Region pairs returned **UnauthorizedOperation** for
  `ec2:GetAwsNetworkPerformanceData` under the current role. Do not change IAM or ask another session/account
  to bypass it. Direct VM probes would produce a separate, explicitly authorized measurement dataset.
- Cloudping's public matrix provides useful order-of-magnitude context, but the fetched page does not expose
  enough method/aggregation/window metadata to use its numbers as this deployment's calibrated RTT distribution.
- No existing measured cross-region RTT matrix was found in the inspected project scripts/library/docs.
  In particular, `vote_round_s=0.1` was an assumption, not a measurement.

## 3. Proposed bounded VM experiment

### Resources and networking

- **Four on-demand i4i.2xlarge VMs**, one in each of `us-east-1`, `us-east-2`, `us-west-1`, `us-west-2`.
  This matches the experiment's 8-vCPU x86/NVMe machine type; no heterogeneous fallback without review.
- Ubuntu 24.04, one recorded AZ per Region. Record AZ names **and IDs**, AMI, instance type, timestamps and IDs.
- Fresh VPCs with distinct CIDRs, one subnet per Region, and the **six-pair private VPC-peering mesh**, matching
  the deployment's private routing rather than measuring public Internet endpoints.
- Reuse the scoped network/state/teardown primitives in `powder/deploy/{netplan,aws_net,aws_nodes,state,teardown}.py`.
  Supply minimal probe user-data, not the full TiDB bootstrap; no TiDB/PD/TiKV install or workload is included.
- Unique `Project=powder, Run=<measurement-handle>` tags; persist each resource ID immediately. Do not touch
  existing runs or `(no Run tag)` resources. No broad `--all` teardown.
- SSH only from the operator's /32. Probe TCP/ICMP only between this run's private peer CIDRs; no world-open
  listener. No credentials or application data in probe payloads; use sequence numbers and padding only.

### Probe workload

- Test **all 12 directed inter-Region paths concurrently**; do not assume symmetry.
- **30 s warm-up + 10 minutes of recorded measurements** at a target **5 probe starts/second per direction**.
- ICMP echo supplies a kernel-network reference. In parallel, a small persistent TCP echo protocol uses **64-byte
  messages**, checked sequence numbers and `TCP_NODELAY` on both ends. Exclude connection establishment from
  steady-state RTT; record connection/reconnection time separately.
- For each scheduled TCP probe, perform **two sequential request/reply exchanges**, recording each RTT and their
  combined elapsed time. This is a **two-round transport baseline**, NOT a quorum election or a persistence test.
- Maximum one probe pair outstanding per directed flow. Use a 1 s response timeout, preserve timeout/disconnect
  status and lateness/missed scheduled starts; never turn failed probes into fast successful samples.
- Intended counts: **3,000 scheduled TCP pairs per direction** (36,000 pairs / 72,000 exchanges across the mesh)
  plus **36,000 ICMP probes**. Record actual attempt/completion counts if deadlines or scheduling prevent targets.
- Use source-side monotonic clocks, so RTT does not depend on cross-host clock synchronization. Record wall-clock
  windows for reproducibility, not for estimating one-way latency by subtracting remote timestamps.

### What to report

- Directed matrices of successful-probe **p50, p95, p99, min, max**, sample counts and timeout/loss/disconnect rates.
  Report conditional quantiles explicitly; if censoring affects a percentile, report a bound rather than silently
  dropping it. Do not claim a robust p99.9 from this short window.
- Raw timestamped samples and the paired two-round distribution, not just an average.
- Compare ICMP and TCP results. A ten-minute idle-host observation is an **unloaded transport baseline**, not a
  production tail, stall-arrival-frequency estimate, fsync benchmark, or confidence bound over all AWS locations.
- One AZ and one host per Region do not measure Region-wide variation or intra-Region peer RTT; diagonal matrix
  cells remain unmeasured. Do not pretend local loopback supplies the missing intra-Region distribution.
- Preserve the actual private route/peering configuration. Do not silently substitute public paths after a private
  route failure.

## 4. Cost, runtime and cleanup limits

AWS Pricing GetProducts was queried read-only on 2026-11-18. Linux shared on-demand quotes:

| Region | i4i.2xlarge $/hour |
|---|---:|
| us-east-1 | 0.686 |
| us-east-2 | 0.686 |
| us-west-1 | 0.757 |
| us-west-2 | 0.686 |
| **Four-VM total** | **2.815** |

Quote records are local at `outputs/figs/whatif/latency-baseline/pricing.json`. These are price quotes, not a bill.

- Target total lifetime **under 30 minutes**, about **$1.41 compute** if all four run for the full half-hour.
- **60-minute self-termination backstop per VM**, at most about **$2.82 compute** at the quoted rates; root EBS,
  public IPv4 and small inter-Region transfers are additional. Keep total probe traffic under 100 MB.
- Bound provisioning/setup and the measurement process; abort rather than extend resources or add nodes silently.
- Always collect available samples, terminate instances, remove peerings/network/keys in dependency order, and
  independently verify **this Run only** has no live instances, ENIs, volumes or network resources in any of the
  four Regions. Teardown before waiting for further user feedback. Keep owned IDs if cleanup is incomplete.

## 5. Validation and outputs (before changing availability results)

1. Add local protocol tests for framing/sequence checks, partial reads, disconnect/timeouts, monotonic timing,
   late/missed-probe accounting, quantiles and two-round aggregation. Test lifecycle construction with mocks;
   tests must not deploy implicitly.
2. Run the bounded four-VM probe only after this scope is reviewed. The explicit VM authorization is recorded,
   but no instances have been created while the procedure is being written.
3. Save raw JSONL/CSV, matrices, environment/source manifest and scoped cleanup proof under
   `outputs/figs/whatif/latency-baseline/<handle>/`. Add a measured source record before using these values in
   the fault library; do not label unknown parameters V/S merely because an echo probe ran.
4. Review how measured transport maps to per-placement quorum completion, persistence and leader-ready/first-commit
   endpoints. Only then specify a corrected pre-vote-aware recovery distribution and propose the availability
   rerun. **No new 70M-run sweep or extra stall-rate/duration sweep is included in this network test.**
5. A full TiKV leader-failure/pre-vote/first-commit calibration under load is a separate canary with explicit
   topology/workload/fault-injection scope and cost approval. It is not silently part of four network probe VMs.

## Sources

- Pinned TiKV config: https://raw.githubusercontent.com/tikv/tikv/v8.5.8/etc/config-template.toml
- TiKV Cargo.lock: https://raw.githubusercontent.com/tikv/tikv/v8.5.8/Cargo.lock
- Pinned raft-rs campaign implementation:
  https://github.com/tikv/raft-rs/blob/ad13f3d90780f53aea2488c6a4b76c0d334bf136/src/raft.rs
- TiKV v8.5 configuration: https://docs.pingcap.com/tidb/v8.5/tikv-configuration-file/
- AWS metric definition:
  https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-InfrastructurePerformance-How-It-Works.html
- AWS API/CLI:
  https://docs.aws.amazon.com/cli/latest/reference/ec2/get-aws-network-performance-data.html
- Public context only: https://www.cloudping.co/
