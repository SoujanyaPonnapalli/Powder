"""Offline gates/descriptive quantiles; synthetic fixtures are not measurements."""
import importlib.util
import json
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[1] / "scripts/analyze_election_calibration.py"
S = importlib.util.spec_from_file_location("election_analysis_under_test", P)
A = importlib.util.module_from_spec(S)
S.loader.exec_module(A)


def test_quantiles_are_empirical_without_interpolation():
    values = [1., 1., 2., 3.]
    assert A.quantile(values, .5) == 1
    assert A.quantile(values, .75) == 2
    stats = A.statistics_for(values)
    assert stats['mean_s'] == 1.75 and stats['p99_s'] == 3 and stats['n'] == 4


@pytest.mark.parametrize('values', [[], [0., 1.], [1., float('nan')], [1., float('inf')]])
def test_statistics_reject_nonphysical_data(values):
    with pytest.raises(ValueError):
        A.statistics_for(values)


@pytest.mark.parametrize('status,clean', [('failed_or_partial', True), ('measurement_completed', False),
                                        ('wakeup_check_completed', True)])
def test_no_partial_profile_promotion(tmp_path, status, clean):
    (tmp_path/'manifest.json').write_text(json.dumps({'status':status}))
    (tmp_path/'cleanup.json').write_text(json.dumps({'verified':clean}))
    with pytest.raises(SystemExit):
        A.main([str(tmp_path)])
    assert not (tmp_path/'analysis').exists()


def test_requires_3000_physical_trials_and_resets_not_raft_event_count(tmp_path):
    out=tmp_path/'cohorts/rf3/results'
    out.mkdir(parents=True)
    for name in ('trials.jsonl','attempts.jsonl','cycle-times.jsonl'):
        (out/name).write_text('{"trial_id":"synthetic-only"}\n')
    with pytest.raises(ValueError, match='3000'):
        A.audit_cohort(tmp_path,3,{}, {})


WP = Path(__file__).resolve().parents[1] / 'scripts/analyze_election_wakeup_check.py'
WS = importlib.util.spec_from_file_location('wakeup_analysis_under_test', WP)
W = importlib.util.module_from_spec(WS)
WS.loader.exec_module(W)


def test_diagnostic_log_parser_keeps_integer_nanoseconds():
    import datetime
    expected = int(datetime.datetime(2026, 11, 21, 1, tzinfo=datetime.timezone.utc).timestamp()) * 10**9 + 123_000_000
    assert W.log_ns('[2026/11/21 01:00:00.123 +00:00] [INFO]') == expected
    assert W.log_ns('not a timestamp') is None
    assert W.log_ns('[not a timestamp]') is None


@pytest.mark.parametrize('status,clean', [('failed_or_partial', True), ('measurement_completed', True),
                                        ('wakeup_check_completed', False)])
def test_wakeup_auditor_rejects_other_modes_or_missing_cleanup(tmp_path, status, clean):
    (tmp_path/'manifest.json').write_text(json.dumps({'status':status}))
    (tmp_path/'cleanup.json').write_text(json.dumps({'verified':clean}))
    with pytest.raises(ValueError, match='six completed'):
        W.analyze(tmp_path, tmp_path)
    assert not (tmp_path/'wakeup-check-summary.json').exists()


def test_no_profile_files_until_every_cohort_audits(tmp_path, monkeypatch):
    (tmp_path/'manifest.json').write_text('{"status":"measurement_completed"}')
    (tmp_path/'cleanup.json').write_text('{"verified":true}')
    (tmp_path/'cohorts.json').write_text(json.dumps([{'rf':rf} for rf in (3, 5, 7)]))
    def audit(_run, rf, _meta, _cohort):
        if rf == 5:
            raise ValueError('synthetic audit failure')
        return [], {}, {}
    monkeypatch.setattr(A, 'audit_cohort', audit)
    with pytest.raises(ValueError, match='synthetic audit failure'):
        A.main([str(tmp_path)])
    assert not list((tmp_path/'analysis').glob('*.json'))


def test_full_audit_selects_first_event_not_highest_term():
    from powder.deploy.election_timing import LeaderCapture
    events = [LeaderCapture(20, 99, 10, 1, 2), LeaderCapture(21, 5, 20, 1, 2),
              LeaderCapture(22, 6, 30, 1, 2)]
    times = [event.wall_ns for event in events]
    assert A.first_source_replacement(events, times, after_term=4, exclude_peer_id=20,
                                      not_before_ns=1) == events[1]
    assert A.first_source_replacement(events, times, after_term=4, exclude_peer_id=20,
                                      not_before_ns=25) == events[2]
    assert A.first_source_replacement(events, times, after_term=6, exclude_peer_id=20,
                                      not_before_ns=1) is None


def test_wakeup_auditor_does_not_substitute_events_for_six_trials(tmp_path):
    from powder.deploy.election_fleet import preview
    (tmp_path/'manifest.json').write_text(json.dumps({'status':'wakeup_check_completed',
                                                    'plan':preview(wakeup_check=True)}))
    (tmp_path/'cleanup.json').write_text('{"verified":true}')
    result = tmp_path/'cohorts/rf3/results'
    result.mkdir(parents=True)
    for name in ('trials.jsonl','attempts.jsonl','cycle-times.jsonl'):
        (result/name).write_text('{"trial_id":"synthetic-only"}\n')
    with pytest.raises(ValueError, match='six trials'):
        W.analyze(tmp_path, tmp_path)
