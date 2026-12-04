# Availability from machine logs

Status: in progress 2026-12-04. A third availability measurement next to the client requests and the prober
(`powder/deploy/availability.py`): RSM availability reconstructed from the fault log and the TiKV logs.

## 0. Decisions (user, 2026-12-04)

1. **Definition.** An RSM (a TiKV Region, i.e. one Raft group) is available at time t when it has a leader and that
   leader has a quorum of up-to-date voters: (a) its latest `became leader at term T` peer has not been superseded,
   stepped down or destroyed, its store is up and not isolated, and it is a voter; (b) a majority of the voters
   (counting the leader) are usable. In joint consensus (membership change in flight) both the incoming and the
   outgoing voter sets need a majority.
2. **Up to date = log proxy (option A).** The leader is up to date by Raft's election restriction. A voter is usable
   when its store is up (fault log, back once its TiKV logs `TiKV is ready to serve`), it is not isolated (fault log
   isolate/unisolate times) and it is not waiting for a snapshot (`requesting snapshot [request_peer=P]` from the
   leader until `apply snapshot with state ok [peer_id=P]`). Polling raft indices (option B) was rejected: indices
   sampled by a third party on different stores at different instants are not comparable.
3. **Transaction logs.** TiKV does not log transactions and TiDB's general log is off by default; the load generator's
   per-request log and the prober already play that role and are used as a cross-check, not as the measurement.

## 1. Sources

| What | Source |
|---|---|
| store down/up, isolation | `faults/applied.jsonl` (emulator labels, or the command for other schedules); `TiKV is ready to serve` for the end of a restart; a `Welcome to TiKV` with no fault before it is an unplanned crash (down from the store's previous log line) |
| leader | `became leader at term T`; `became follower/candidate/pre-candidate` on the leader's store, or `peer destroy itself` there, ends it |
| voters | region descriptors in `conf change successfully`, `insert new region` (splits), `apply snapshot with state ok`, plus PD's Region-map snapshots; the highest `conf_ver` known at t wins |
| snapshot catch-up | `requesting snapshot` .. `apply snapshot with state ok` per peer |
| key partitions | PD Region-map snapshots (which Region holds each partition's probe key) |

## 2. Output (`summary.json["log_availability"]`)

Per RSM: user/system class, seconds present, unavailable seconds by cause (`quorum_lost`, `snapshot_catch_up`,
`no_leader` = leader gone while a quorum is up, i.e. election), intervals. Per key partition: unavailable seconds and
fraction. Overall: mean and worst partition, time-weighted user-RSM unavailability, seconds with any user RSM down,
event counts and warnings (unknown membership, unplanned restarts).

Known limits: a restarted follower counts as usable as soon as its TiKV serves, before its log catches up (seconds;
only matters when the quorum depends on it); partition-to-Region mapping between Region-map snapshots is 10 s coarse.

## 3. Checklist

- [ ] Parser + timeline + evaluation, tests on synthetic logs and on the exec #7 self-test logs (FluffyTiger).
- [ ] `summarize_experiment` integration.
- [ ] Local check: emulator faults on the local cluster, log-derived intervals vs the prober.
