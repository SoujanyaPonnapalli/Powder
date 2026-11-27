"""No-process tests of the local diagnostic's isolation/scope helpers."""
import importlib.util
from pathlib import Path

import pytest

P=Path(__file__).resolve().parents[1]/'infra/tidb/local_election_diagnostic.py'
S=importlib.util.spec_from_file_location('local_election_diagnostic_under_test',P)
D=importlib.util.module_from_spec(S);S.loader.exec_module(D)


def test_ports_are_reserved_distinctly_and_released_by_caller():
    sockets=D.reserve_ports(9)
    try:
        ports=[s.getsockname()[1] for s in sockets]
        assert len(set(ports))==9
        assert all(s.getsockname()[0]=='127.0.0.1' for s in sockets)
    finally:
        for s in sockets:s.close()


@pytest.mark.parametrize('fault,hold',[('other',12),('pause',0),('exit',16),('pause',float('nan'))])
def test_bad_scope_refused_before_process_or_filesystem_work(monkeypatch,fault,hold):
    monkeypatch.setattr(D.subprocess,'Popen',lambda *a,**k:pytest.fail('must not start a process'))
    with pytest.raises(ValueError):D.run(Path('unused'),Path('unused'),fault=fault,hold_s=hold)
