#!/usr/bin/env python3
"""Audit one six-trial diagnostic. Never exports a calibrated profile."""
import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powder.deploy.election_timing import LeaderCapture, election_duration, parse_captures


def load(path):
    return json.loads(path.read_text())


def lines(path):
    text = path.read_text()
    if text and not text.endswith('\n'):
        raise ValueError(f'truncated file: {path}')
    return [json.loads(s) for s in text.splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_ns(line):
    match = re.match(r'^\[([^]]+)\]', line)
    if not match:
        return None
    try:
        stamp = dt.datetime.strptime(match[1], '%Y/%m/%d %H:%M:%S.%f %z')
    except ValueError:
        return None
    delta = stamp - dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000


def analyze(run, baseline):
    meta, clean = load(run/'manifest.json'), load(run/'cleanup.json')
    if meta['status'] != 'wakeup_check_completed' or clean['verified'] is not True:
        raise ValueError('requires six completed trials and verified scoped teardown')
    plan = meta['plan']
    if (plan['mode'], plan['instances'], plan['trials_per_rf'], plan['hibernate_regions'],
        plan['grpc_keepalive_timeout_s']) != ('wakeup_check', 4, 6, False, 3):
        raise ValueError('wrong diagnostic scope or mode')
    directory = run/'cohorts/rf3'
    result = directory/'results'
    rows = lines(result/'trials.jsonl')
    attempts, cycles = lines(result/'attempts.jsonl'), lines(result/'cycle-times.jsonl')
    if not len(rows) == len(attempts) == len(cycles) == 6:
        raise ValueError('require six trials, six attempts, and six completed resets')
    ids = {r['trial_id'] for r in rows}
    if len(ids) != 6 or ids != {r['trial_id'] for r in attempts} or ids != {r['trial_id'] for r in cycles}:
        raise ValueError('trial/attempt/reset identities differ')
    if set(Counter(r['old_leader']['name'] for r in rows).values()) != {2}:
        raise ValueError('leader selection is not balanced two per voter')
    cohorts = load(run/'cohorts.json')
    if len(cohorts) != 1 or cohorts[0]['rf'] != 3 or len(cohorts[0]['nodes']) != 3:
        raise ValueError('wrong cohort membership')
    target = load(result/'target-region.json')
    peers = {p['id'] for p in target['region']['peers']}
    captures, audits, logs, hashes = [], {}, {}, {}
    for node in cohorts[0]['nodes']:
        name = node['name']
        cfg_path = directory/f'{name}-effective-config.json'
        cfg = load(cfg_path)
        if cfg['raftstore']['hibernate-regions'] is not False or cfg['server']['grpc-keepalive-timeout'] != '3s':
            raise ValueError('effective runtime config mismatch')
        files = sorted((directory/name/'powder-election').glob('leader-*.csv'))
        if len(files) != 1 or files[0].name != f"leader-{node['pid']}.csv":
            raise ValueError('missing trace or process restart')
        captures.extend(parse_captures(files[0].read_text()))
        audit = directory/name/'fault-audit.jsonl'
        audits[name] = lines(audit)
        log = directory/name/'tikv-startup.log'
        logs[name] = [(log_ns(s), s) for s in log.read_text().splitlines()]
        for path in (files[0], audit, log, cfg_path):
            hashes[str(path.relative_to(run))] = digest(path)
    table = []
    for index, row in enumerate(rows):
        if row['status'] != 'ok' or row['censored'] or row['rf'] != 3 or row['index'] != index:
            raise ValueError('invalid or reordered diagnostic trial')
        event = LeaderCapture(**row['source_event'])
        old, new, fault = row['old_leader'], row['new_leader'], row['fault']
        if old['peer_id'] == new['peer_id'] or event.term <= row['old_source_event']['term'] or event.peer_id != new['peer_id']:
            raise ValueError('not a higher-term replacement leader')
        possible = [e for e in captures if e.peer_id in peers and e.peer_id != old['peer_id']
                    and e.term > row['old_source_event']['term'] and e.wall_ns >= fault['wall_before_ns']]
        if not possible or event != min(possible, key=lambda e:e.wall_ns):
            raise ValueError('selected source event is not first retained post-fault target leader')
        if fault not in audits[old['name']] or row['heal'] not in audits[old['name']] or row['heal']['event'] != 'healed':
            raise ValueError('fault/heal not backed by retained audit')
        errors = {n['name']: max(row['clocks'][when][n['name']]['chrony_error_s'] for when in ('pre','post'))
                  for n in (old,new)}
        checked = election_duration(event, fault, old_clock_error_s=errors[old['name']], winner_clock_error_s=errors[new['name']])
        for field in ('election_s','clock_uncertainty_s'):
            if abs(checked[field]-row[field]) > 1e-12:
                raise ValueError('clock arithmetic does not match raw evidence')
        if row['clock_step_error_s'] > .0015 or row['diagnostics']['rawput']['ok'] is not True:
            raise ValueError('clock step or write confirmation invalid')
        t0 = fault['wall_before_ns'] + (fault['wall_after_ns']-fault['wall_before_ns'])//2
        prevote, unreachable = [], []
        for name, entries in logs.items():
            if name == old['name']:
                continue
            for stamp, text in entries:
                if stamp is None or not t0 <= stamp <= event.wall_ns + 5_000_000:
                    continue
                if 'became pre-candidate' in text and f"[region_id={row['region_id']}]" in text:
                    prevote.append(stamp)
                if 'broadcasting unreachable' in text and f"[unreachable_store_id={old['store_id']}]" in text:
                    unreachable.append(stamp)
        table.append({'trial_id': row['trial_id'], 'old_leader_region': old['region'], 'new_leader_region':new['region'],
                      'election_s':row['election_s'], 'uncertainty_s':row['clock_uncertainty_s'],
                      'old_peer_id':old['peer_id'], 'new_peer_id':new['peer_id'], 'new_term':event.term,
                      'fault_before_ns':fault['wall_before_ns'], 'fault_after_ns':fault['wall_after_ns'],
                      'fault_mono_before_ns':fault['mono_before_ns'], 'fault_mono_after_ns':fault['mono_after_ns'],
                      'leader_wall_ns':event.wall_ns, 'leader_mono_before_ns':event.mono_before_ns,
                      'leader_mono_after_ns':event.mono_after_ns,
                      'old_chrony_bound_s':errors[old['name']], 'winner_chrony_bound_s':errors[new['name']],
                      'first_healthy_prevote_s_approx':(min(prevote)-t0)/1e9 if prevote else None,
                      'first_survivor_unreachable_s_approx':(min(unreachable)-t0)/1e9 if unreachable else None,
                      'write_confirmed':True})
    values = [r['election_s'] for r in rows]
    previous = load(baseline/'pilot-summary.json')['cohorts']['3']
    summary = {'kind':'hibernation_off_wakeup_check_not_calibrated_profile', 'run':run.name,
               'source_commit':meta['source_commit'], 'rf':3, 'n':6, 'hibernate_regions':False,
               'grpc_keepalive_timeout_s':3, 'median_s':statistics.median(values), 'mean_s':statistics.fmean(values),
               'min_s':min(values), 'max_s':max(values), 'all_recoveries_below_3s':all(v < 3 for v in values),
               'max_uncertainty_s':max(r['clock_uncertainty_s'] for r in rows),
               'campaigns_observed_before_3s':sum(r['first_healthy_prevote_s_approx'] is not None and r['first_healthy_prevote_s_approx'] < 3 for r in table),
               'unreachable_observed_before_leader':sum(r['first_survivor_unreachable_s_approx'] is not None for r in table),
               'baseline':{'run':baseline.name,'n':previous['n'],'median_s':previous['median_s']},
               'cleanup_verified':True,'write_confirmations':6,
               'limitations':'Six-trial mechanism check, not a tail distribution or paired statistical comparison. Earlier phase times are asynchronous log diagnostics; primary duration uses source timestamps.'}
    for path in (run/'manifest.json',run/'cleanup.json',result/'trials.jsonl',result/'attempts.jsonl',result/'cycle-times.jsonl',
                 result/'target-region.json',baseline/'pilot-summary.json'):
        hashes[str(path)] = digest(path)
    hashes['analysis_script_sha256'] = digest(Path(__file__))
    (run/'wakeup-check-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (run/'wakeup-check-evidence-hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    with (run/'wakeup-check-elections.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]),lineterminator='\n');writer.writeheader();writer.writerows(table)
    print(json.dumps(summary,indent=2))
    return summary


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('baseline',type=Path)
    args=ap.parse_args(argv)
    return analyze(args.run.resolve(),args.baseline.resolve())


if __name__ == '__main__':
    main()
