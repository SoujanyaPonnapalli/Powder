# Batch TiKV election observer RPCs without changing measurement gates

Date: 2026-11-24. Branch: `raft-election-spurious-1x`.

## Authorization and current state

The user selected **Optimize within $100** after the valid 30/RF pilot hit the conservative runtime gate.
Authorization covers **offline design, implementation and tests first**. **Do not launch another VM/fleet
until this revised design, lifetime and budget have been reviewed.** All previous study resources are verified
removed. Preserve the requested 3,000 physical faults/RF; never pool extra Regions from one fault.

Baseline: `electcal-rf357-h0-t1-20261124a`, source `727f1a2`, measured RF7 cycle 6.904022s. Elections themselves
had median 1.065153s. The excess is observer/preparation/reset work, not a return of the TCP failure-detector wait.
See `figs-04-tikv-election-calibration.md` Section 12 for the complete audited pilot and cleanup evidence.

### Where the RF7 cycle goes (retained pilot timings)

Per-trial controller diagnostics from the 30/RF pilot, means in seconds:

| RF | Complete cycle | Trial call | Pre-fault waves (health, log, clock, log) | Post-detect log+clock | Outside trial (prepare, 1–1.2s quiet, fences) |
|---|---:|---:|---:|---:|---:|
| 3 | 5.996 | 2.988 | 0.702 | 0.174 | 3.008 |
| 5 | 6.367 | 2.985 | 0.837 | 0.207 | 3.382 |
| 7 | 6.904 | 3.303 | 1.007 | 0.255 | 3.601 |

Each RF7 observer wave costs roughly 0.25s, set by the slowest (Oregon) voter. Collapsing four pre-fault waves
to one and two post-detection waves to one is **estimated** to save about 0.87s, giving an RF7 cycle near
6.0s. This is an estimate from these WAN timings, not a measured result; the fresh pilot decides.

## What changes—and what must not

Only the observer transport/API changes. Keep the same TiKV/PD binaries and tiny Leader source hook, RF/Region
placements, hibernation=false, 1s nominal election setting, heartbeat200ms, lease900ms, pre-vote, gRPC10s/3s,
low-load writer, balanced old-leader schedule, 1–1.2s quiet interval, physical packet blackhole, fault lease,
source-time endpoint, clock/error checks, direct nonretrying write, unconditional heal and post-heal catch-up gate.

### Batched API contract

Add authenticated **GET `/snapshot?offset=N[&limit=...]`**, returning:

```json
{
  "health": "the existing state/health object",
  "clock": "the existing clock_snapshot object",
  "capture": "the existing fixed-file log cursor chunk"
}
```

The three values are obtained in **health -> clock -> source-file read** order. HTTP 200 means the bundle was
fetched, **not** that the node is healthy. Embedded bad health/clock data must still invalidate the trial.
Never hold the fault-controller lock across `chronyc` or file I/O; a read must not delay the lease watchdog.
Reuse `/log` cursor, size, complete-line, UTF-8, byte-limit and error behavior. No arbitrary path/command endpoint,
no auth change, no changes to fault installation or healing, and no silent fallback to separate RPCs.
The existing endpoints remain available for legacy reproduction, readiness and post-heal health checks.

### Client sequence

- Keep legacy mode explicitly available. The new mode is opt-in and versioned **`batched-snapshot-v1`**;
  record it in the public controller/run/profile configuration and fingerprints.
- **Before fault:** one parallel snapshot per voter replaces the separate health, first log drain, clock,
  and final log drain waves. Validate every health/clock/cursor/source-identity condition before isolation.
  The source read is after the clock sample, as required for the final pre-fault baseline. A full buffer may
  require additional `/log` chunks: never skip records merely to keep the fast path to one request.
- **After a candidate Leader is observed:** one parallel snapshot per voter replaces the extra source drain
  and post-clock wave. Ingest all source records and reselect the **first** replacement event across files
  before computing the endpoint and selecting the winning node's pre/post clock bounds. Do not discard stale
  or ambiguous records. Keep first-write confirmation through that selected Leader separate from timing.
- **After heal:** retain the existing independent health check, because health before healing is not proof of
  restored connectivity or a cleared fault. Keep both catch-up/fence gates and the quiet interval unchanged.
- Retain full failing clock/health metadata where available and sanitize non-finite clock errors before JSON
  serialization, including when several parallel nodes return invalid data.

This structurally removes **four serial WAN observer request waves per trial** on the small-chunk path
(4n fewer GETs for n voters). This is a request-count result, **not a measured runtime speedup**. Source-time
recovery must remain identical for identical captures even if controller observation becomes faster.

## Offline validation before proposing another paid run

1. Server tests: authentication, fixed-file scope, payload order, old-route compatibility, missing/invalid
   cursors, bounded reads, partial-line/UTF-8 handling, append races, unhealthy-state visibility and lock release.
   Use fake/dry-run controllers and loopback HTTP only; never iptables, chronyc, AWS or TiKV processes.
2. Client parity tests for legacy and batched modes: source timing/uncertainty, ordinary success, clock failure,
   dead process, missing trace directory, watchdog failure, conflicting captures, stale transitions, late earlier
   Leader, capture cursor races, timeouts, lost isolate replies, failed write and failed heal. Every applicable
   failure remains retained and stops the caller; every attempted fault is healed.
3. Deterministic request-count/virtual-WAN tests may demonstrate the four-wave saving, but label them synthetic;
   do not report their durations as TiKV recovery measurements or real AWS cycle times.
4. Test explicit mode validation, metadata/provenance, unchanged legacy behavior, and pure dry-run/no-consent
   paths. Keep the strict full-study 3,000/RF audit and no-partial-profile-promotion rules.
5. Re-run the complete election regression set and commit only the relevant implementation/tests/plan.

## Proposed next deployment—not authorized yet

Historical conservative prior-spend reserve is now **$13**, not $9. Keep the total cap **$100**. A proposed
shorter **400-minute (6h40m) per-instance backstop** yields `13 + 18*0.686*(400/60) + 4 = $99.32` using the
2026-11-24 official quote, including the unchanged $4 ancillary reserve. Implement minute-granularity lifetime
selection bounded by the already approved seven-hour maximum, with consistent budget, controller, projection
and SSH limits. Do not merely lower a bookkeeping reserve or remove the 15% runtime cushion to force a fit.

At 400 minutes, with the last run's 713s setup+pilot age, the gate passes only if the slowest pilot cohort's
complete cycle is at most **6.480s** (phase cap binds; the lifetime alone would allow 6.534s). The legacy RF7
cycle of 6.904s fails it; the estimated batched ~6.0s would pass with roughly 0.45s/trial headroom. $100 at a
$13 prior reserve affords at most 403 minutes, so no larger lifetime is available without a new budget decision.

Proposed fresh full study still has a 30/RF validity/runtime pilot, then exactly 3,000/RF only if the new measured
complete cycles plus **15%** margin, elapsed startup, and a **15-minute cleanup reserve** fit the shorter
lifetime and phase cap. Exclude all previous pilots because the observer implementation/profile changes.
One physical isolation still yields only one designated Region sample toward the target.

Proposed command, **for review only; do not execute without renewed deployment authorization**:

```bash
/home/ubuntu/.cache/powder/venv/bin/python -u infra/tidb/run_election_calibration.py \
  --yes --observer-mode batched-snapshot-v1 --max-minutes 400 \
  --prior-spend-estimate-usd 13 \
  --build-dir outputs/tidb/election-build-20261118-181136 \
  --probe /tmp/powder-electionprobe \
  --handle electcal-rf357-batch-h0-t1-<UTC timestamp>
```

Keep scoped creation/collection/cleanup and progress supervision. If an affordable projection cannot be
established, stop with the offline result; no automatic budget increase, shortened quiet interval, skipped
fence/clock/health gate, correlated five-group counting, or promoted pilot law.

## User decision and launch scope (2026-11-26)

After reviewing this design, the user approved proceeding with a **$200 cumulative budget**, instructing to stop
**only if the $200 budget would be exceeded**. This supersedes the $100 cap and the 400-minute proposal above.

- Approved backstop raised to **14 h (840 min)**: `13 + 18*0.686*14 + 4 = $189.872` worst-case quoted envelope,
  including the conservative $13 historical and $4 ancillary reserves. The phase cap is 810 minutes; the pilot
  projection gate (15% cushion, 15-minute cleanup reserve) is now a budget/lifetime guard, not a $100 squeeze.
- Validity failures (invalid/censored trial, unconfirmed heal, clock/identity/catch-up failure) are measurement
  gates, not spending decisions; they still stop the batch, retain evidence and tear down. Nothing is relaxed.
- Command, observer `batched-snapshot-v1`, default 840-minute lifetime:

```bash
/home/ubuntu/.cache/powder/venv/bin/python -u infra/tidb/run_election_calibration.py \
  --yes --observer-mode batched-snapshot-v1 --prior-spend-estimate-usd 13 \
  --build-dir outputs/tidb/election-build-20261118-181136 \
  --probe /tmp/powder-electionprobe \
  --handle electcal-rf357-batch-h0-t1-20261126a
```

## Attempt 1 (2026-11-26): pilot passed, reset gate stopped full phase

Run `electcal-rf357-batch-h0-t1-20261126a` (source `997c4b4`). The batched observer cut the pilot's complete cycles to
**RF3 5.194s, RF5 5.387s, RF7 5.969s** (RF7 legacy: 6.904s), and the pilot projected the remaining work at 4.94h. Full
sampling began; **332 trials were all valid** (114/111/107 for RF3/RF5/RF7) before the RF5 controller stopped.

Cause: trial `rf5-00110` measured normally (1.346s) and its write was confirmed. After the heal at 01:29:10.34,
the new leader's gRPC channel to the former leader still aborted on the 3s TCP timeout (01:29:11.78, retransmission
backoff had not resent before it) and reconnected only after gRPC backoff (`cost=5.02s`, 01:29:16.80). The former
leader caught up immediately after. The post-heal catch-up fence's 5s wait expired first. This is a **reset-gate
timeout, not a measurement-validity failure**; see `reset-stall-diagnosis.json` (from asynchronous logs).

Fix (`election_controller.py`): `CATCH_UP_TIMEOUT_S = 30`. Full catch-up of every voter at the leader's term is still
required before the next trial; a voter that never catches up still stops the batch. Each reset's `post_settle_s` is
recorded. All 18 VMs and owned network/ENI/volume resources were removed; independent scan verified. Compute estimate
**$4.65** for this attempt; cumulative calibration compute about **$14.25**, so the next run reserves **$19** prior
spend: `19 + 172.872 + 4 = $195.87` within the $200 cap. The partial 332 trials are retained but are not merged with
the next run; the exact-3,000-per-RF audit applies to one deployment.

## Attempt 2 (2026-11-26): 8,411 valid trials, stopped by a harness-agent restart

Run `electcal-rf357-batch-h0-t1-20261126b` (source `cb59a5a`) passed its pilot (RF3/RF5/RF7 cycles 5.468/5.365/5.811s) and
ran 4.5h. Valid trials before the stop: **RF3 2,901, RF5 2,874, RF7 2,636**; the longer catch-up wait absorbed resets up
to 6.28s as intended. Trial `rf5-02874` became invalid (`observe:ConnectionResetError`, heal request `URLError`) because
the **fault agent on rf5-v3 was shut down and re-initialized** 0.59s after applying the isolation (audit:
`healed reason=agent_shutdown` at 06:01:46.186, `initialized` at 06:01:46.277). The agent's own shutdown path healed the
fault, so **no node was left isolated**; TiKV kept the same PID. The stop was correct: the trial is genuinely invalid.

The agent unit is `Restart=no`, so an external actor restarted it. The bootstrap left Ubuntu's `apt-daily-upgrade`
timer (06:00 UTC + up to 60 min random delay) and unattended-upgrades enabled, and `needrestart` restarts services whose
interpreter/libraries were upgraded. This is the likely cause; it is **not proven** because the host journal was not
retained. It was the only agent restart across all three recent runs. See `stop-diagnosis.json`.

Fix: `QUIET_HOST` in `election_fleet.user_data` disables the apt timers and unattended-upgrades before any package work
and sets needrestart to list-only. Failure diagnostics now also collect the agent journal, apt history and
unattended-upgrades log, and apt timer state. Cleanup independently verified; compute **$55.79**; cumulative calibration
compute **$70.04**. The 8,411 trials are retained but not merged into the next run (single-deployment audit rule).

Next attempt: 540-minute backstop (needs ~5.5h with margin and setup), prior reserve $75:
`75 + 18*0.686*9 + 4 = $190.13` worst case within the $200 cap; expected about $62.

## Attempt 3 (2026-11-26): completed

Run `electcal-rf357-batch-h0-t1-20261126c` (source `240170a`, 540-minute backstop) completed exactly 3,000 valid trials
per RF in 5.13 h for $63.37 compute; all hosts were verified quiet (apt timers and unattended-upgrades disabled, needrestart
list-only) before the pilot. Results and audit: `figs-04-tikv-election-calibration.md` Section 13.
