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
