#!/usr/bin/env python3
"""Audit this retained pilot; intentionally never creates an empirical profile."""
from bisect import bisect_left
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import sys

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN.parents[2]))
from powder.deploy.election_timing import LeaderCapture, election_duration, parse_captures


def load(path):
    return json.loads(path.read_text())


def rows(path):
    text = path.read_text()
    if text and not text.endswith('\n'):
        raise ValueError('truncated evidence')
    return [json.loads(s) for s in text.splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


meta = load(RUN/'manifest.json')
if meta['status'] != 'failed_or_partial' or 'pilot projects beyond' not in meta['error']:
    raise ValueError('unexpected run outcome')
if load(RUN/'cleanup.json')['verified'] is not True or load(RUN/'cleanup-independent.json')['verified'] is not True:
    raise ValueError('independent cleanup not verified')
summary = {'status':'pilot_only_not_promoted', 'endpoint':'disconnect_to_leader',
           'source_commit':meta['source_commit'], 'samples_per_rf':30, 'hibernate_regions':False,
           'grpc_keepalive_timeout_s':3, 'full_phase_started':False, 'cleanup_verified':True, 'cohorts':{}}
cohorts = {c['rf']:c for c in load(RUN/'cohorts.json')}
flat, hashes = [], {}
for rf in (3, 5, 7):
    base = RUN/'cohorts'/f'rf{rf}'; result = base/'results'
    trials, attempts, cycles = [rows(result/name) for name in ('trials.jsonl','attempts.jsonl','cycle-times.jsonl')]
    if len(trials) != 30 or len(attempts) != 30 or len(cycles) != 30:
        raise ValueError('require all 30 physical trials, attempts and resets')
    ids = {r['trial_id'] for r in trials}
    if len(ids) != 30 or ids != {r['trial_id'] for r in attempts} or ids != {r['trial_id'] for r in cycles}:
        raise ValueError('trial/reset accounting differs')
    target = load(result/'target-region.json'); peers = {p['id'] for p in target['region']['peers']}
    events, audits = [], {}
    for node in cohorts[rf]['nodes']:
        cfg_path = base/f"{node['name']}-effective-config.json"; cfg = load(cfg_path)
        if cfg['raftstore']['hibernate-regions'] is not False or cfg['server']['grpc-keepalive-timeout'] != '3s':
            raise ValueError('runtime settings differ')
        trace = base/node['name']/'powder-election'/f"leader-{node['pid']}.csv"
        events.extend(e for e in parse_captures(trace.read_text()) if e.peer_id in peers)
        audit = base/node['name']/'fault-audit.jsonl'; audits[node['name']] = rows(audit)
        for path in (trace, audit, cfg_path): hashes[str(path.relative_to(RUN))] = digest(path)
    events.sort(key=lambda e:e.wall_ns); times = [e.wall_ns for e in events]
    if any(n > 1 for n in Counter(e.term for e in events).values()):
        raise ValueError('ambiguous target leader term')
    for index, r in enumerate(trials):
        if r['status'] != 'ok' or r['censored'] or r['index'] != index or r['rf'] != rf:
            raise ValueError('invalid pilot observation')
        old, new, fault = r['old_leader'], r['new_leader'], r['fault']
        event = LeaderCapture(**r['source_event'])
        start = bisect_left(times, fault['wall_before_ns'])
        first = next((e for e in events[start:] if e.term > r['old_source_event']['term'] and e.peer_id != old['peer_id']), None)
        if event != first or event.peer_id != new['peer_id']:
            raise ValueError('result is not first retained target Leader')
        evidence = audits[old['name']]
        if fault not in evidence or r['heal'] not in evidence or r['heal']['event'] != 'healed':
            raise ValueError('missing physical fault/heal evidence')
        bounds = {n['name']:max(r['clocks'][when][n['name']]['chrony_error_s'] for when in ('pre','post')) for n in (old,new)}
        check = election_duration(event, fault, old_clock_error_s=bounds[old['name']], winner_clock_error_s=bounds[new['name']])
        if any(abs(check[k]-r[k]) > 1e-12 for k in ('election_s','clock_uncertainty_s')):
            raise ValueError('source clock arithmetic differs')
        if r['clock_step_error_s'] > .0015 or r['diagnostics']['rawput']['ok'] is not True:
            raise ValueError('invalid clock or missing write confirmation')
        flat.append({'rf':rf, 'trial_id':r['trial_id'], 'old_region':old['region'], 'new_region':new['region'],
                     'election_s':r['election_s'], 'uncertainty_s':r['clock_uncertainty_s'],
                     'fault_before_ns':fault['wall_before_ns'], 'fault_after_ns':fault['wall_after_ns'],
                     'leader_wall_ns':event.wall_ns, 'leader_mono_before_ns':event.mono_before_ns,
                     'leader_mono_after_ns':event.mono_after_ns, 'old_chrony_bound_s':bounds[old['name']],
                     'winner_chrony_bound_s':bounds[new['name']], 'write_confirmed':True})
    leader_counts = Counter(r['old_leader']['name'] for r in trials)
    if len(leader_counts) != rf or max(leader_counts.values())-min(leader_counts.values()) > 1:
        raise ValueError('old leaders not balanced')
    values = [r['election_s'] for r in trials]
    summary['cohorts'][str(rf)] = {'n':30, 'mean_s':statistics.fmean(values), 'median_s':statistics.median(values),
        'min_s':min(values), 'max_s':max(values), 'max_uncertainty_s':max(r['clock_uncertainty_s'] for r in trials),
        'mean_cycle_s':statistics.fmean(r['cycle_s'] for r in cycles), 'all_writes_and_resets_confirmed':True}
    for name in ('trials.jsonl','attempts.jsonl','cycle-times.jsonl','target-region.json'):
        path = result/name; hashes[str(path.relative_to(RUN))] = digest(path)
worst = max(c['mean_cycle_s'] for c in summary['cohorts'].values())
projected = worst*2970 + 60
state = load(RUN/'state.json')
created_ns = int(dt.datetime.fromisoformat(state['created_at']).timestamp()*1e9)
last_pilot_ns = max(p['wall_ns'] for p in meta['pilot'])
summary['projection'] = {'slowest_rf':7, 'remaining_2970_plus_60s_h':projected/3600,
    'remaining_with_15pct_margin_h':projected*1.15/3600, 'full_phase_cap_h':6.5,
    'phase_excess_s':projected*1.15-390*60,
    'global_hours_lower_bound_including_setup_margin_cleanup':(last_pilot_ns-created_ns)/3.6e12 + projected*1.15/3600 + .25,
    'global_cap_h':7}
summary['note'] = 'All 90 pilot observations audited; no 3000-per-RF law, fitted tail, or simulator default promoted.'
for name in ('manifest.json','cleanup.json','cleanup-independent.json','cost-estimate.json','command.json','pricing-quote.json'):
    hashes[name] = digest(RUN/name)
hashes['audit-pilot.py'] = digest(Path(__file__))
(RUN/'pilot-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
(RUN/'pilot-evidence-hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
with (RUN/'pilot-elections.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(flat[0]),lineterminator='\n'); writer.writeheader(); writer.writerows(flat)
print(json.dumps(summary,indent=2))
