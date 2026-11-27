"""Offline full-study budget, phase, and progress policy; no AWS calls."""
import concurrent.futures
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('full_timing_launcher_under_test', ROOT/'infra/tidb/run_election_calibration.py')
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)


def pilot(cycle=6):
    return [{'rf':rf, 'completed':30, 'mean_cycle_s':cycle} for rf in (3, 5, 7)]


def test_pilot_projection_uses_complete_cycles_and_reserves():
    assert R.validate_pilot_projection(pilot(), 600) == 6*2970 + 60
    # Beyond the 14-hour lifetime (late start) or the 810-minute phase cap (slow cycle).
    for age, cycle in ((30000, 6), (600, 15)):
        with pytest.raises(RuntimeError, match='approved lifetime/phase'):
            R.validate_pilot_projection(pilot(cycle), age)


@pytest.mark.parametrize('bad', ['missing-rf', 'duplicate-rf', 'wrong-count', 'nan', 'bool'])
def test_bad_pilot_metadata_never_opens_full_sampling(bad):
    rows = pilot()
    if bad == 'missing-rf': rows.pop()
    elif bad == 'duplicate-rf': rows[-1]['rf'] = 3
    elif bad == 'wrong-count': rows[-1]['completed'] = 29
    elif bad == 'nan': rows[-1]['mean_cycle_s'] = float('nan')
    elif bad == 'bool': rows[-1]['mean_cycle_s'] = True
    with pytest.raises(ValueError):
        R.validate_pilot_projection(rows, 600)


def test_progress_scope_missing_data_and_errors_are_diagnostic(tmp_path, monkeypatch):
    def runner(_state, rf):
        def get(ctl, remote, dest, *, timeout):
            assert ctl == f'rf{rf}-ctl' and timeout == 10
            if rf == 7: raise OSError('synthetic secret must not be logged')
            dest.write_text(json.dumps({'rf':rf, 'completed':42 if rf == 3 else 3001}))
        return SimpleNamespace(get=get)
    monkeypatch.setattr(R, 'runner_for', runner)
    rows = R.checkpoint_progress(None, tmp_path, (3, 5, 7), 3000)
    assert rows[0] == {'rf':3, 'completed':42}
    assert all(row['status'] == 'progress_unavailable' for row in rows[1:])
    saved = (tmp_path/'progress-live.json').read_text()
    assert 'synthetic secret' not in saved and json.loads(saved)['target_per_rf'] == 3000


class ImmediateExecutor:
    def __init__(self, *args): pass
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def submit(self, fn, arg):
        future = concurrent.futures.Future()
        try: future.set_result(fn(arg))
        except BaseException as error: future.set_exception(error)
        return future


@pytest.mark.parametrize('fail', [False, True])
def test_full_phase_limits_and_failure_stop_all_selected_cohorts(tmp_path, monkeypatch, fail):
    calls = []
    def runner(_state, rf):
        def run(node, command, **kwargs):
            calls.append((rf, command))
            if 'touch ' in command:
                return SimpleNamespace(returncode=0)
            assert '810m' in command and '--target 3000' in command
            assert kwargs['timeout'] == 810 * 60 + 100
            return SimpleNamespace(returncode=int(fail and rf == 5), stdout='synthetic', stderr='')
        def get(node, remote, dest, **kwargs):
            dest.write_text(json.dumps({'rf':rf, 'completed':3000}))
        return SimpleNamespace(run=run, get=get)
    monkeypatch.setattr(R, 'runner_for', runner)
    monkeypatch.setattr(R.futures, 'ThreadPoolExecutor', ImmediateExecutor)
    if fail:
        with pytest.raises(RuntimeError, match='RF5'):
            R.run_phase(None, tmp_path, 3000)
        assert {rf for rf, command in calls if 'touch ' in command} == {3, 5, 7}
    else:
        rows = R.run_phase(None, tmp_path, 3000)
        assert {row['rf'] for row in rows} == {3, 5, 7}
    with pytest.raises(ValueError):
        R.run_phase(None, tmp_path, 3000, timeout_minutes=811)


def test_projection_uses_the_selected_shorter_lifetime():
    # 400-minute instance backstop, 370-minute phase cap, same 15% cushion.
    assert R.validate_pilot_projection(pilot(6.0), 720, max_minutes=400) == 6.0 * 2970 + 60
    with pytest.raises(RuntimeError, match='approved lifetime/phase'):
        R.validate_pilot_projection(pilot(6.6), 720, max_minutes=400)
    # The legacy RF7 cycle measured on 2026-11-24 cannot pass the shorter lifetime.
    with pytest.raises(RuntimeError):
        R.validate_pilot_projection(pilot(6.904022415866674), 717, max_minutes=400)
