"""Pure bounded fleet/config construction, no AWS calls."""
from collections import Counter
import pytest
from powder.deploy import election_fleet as F


def test_exact_three_region_independent_voter_and_controller_counts():
    nodes = F.nodes()
    assert len(nodes) == 18 and len({n.name for n in nodes}) == 18
    assert {n.instance_type for n in nodes} == {'i4i.2xlarge'}
    assert Counter(n.role for n in nodes) == {'tikv': 15, 'calibration-controller': 3}
    assert {n.region for n in nodes} == set(F.REGIONS)
    for rf, want in F.PLACEMENTS.items():
        voters = [n for n in nodes if n.name.startswith(f'rf{rf}-v')]
        assert len(voters) == rf
        assert tuple(sum(n.region == r for n in voters) for r in F.REGIONS) == want
    assert F.preview()['compute_usd_per_hour_quote'] == pytest.approx(12.348)
    assert F.preview()['max_compute_usd'] == pytest.approx(49.392)


def test_one_second_config_has_consistent_lease_and_preserves_prevote():
    import tomllib
    cfg = tomllib.loads(F.tikv_config('us-east-1', 'use1-az1', 'rf7-v1'))
    raft = cfg['raftstore']
    assert raft['raft-base-tick-interval'] == '100ms'
    assert raft['raft-heartbeat-ticks'] == 2
    assert raft['raft-election-timeout-ticks'] == raft['raft-min-election-timeout-ticks'] == 10
    assert raft['raft-max-election-timeout-ticks'] == 20
    assert raft['raft-store-max-leader-lease'] == '900ms' and raft['prevote'] is True
    assert cfg['server']['labels']['host'] == 'rf7-v1'
    assert tomllib.loads(F.pd_config(7))['replication']['max-replicas'] == 7


def test_bootstrap_has_lifetime_and_tmpfs_gates_before_experiment():
    script = F.user_data()
    assert script.index('shutdown -h +240') < script.index('apt-get update')
    assert 'mkdir -p /run/powder-election' in script and 'grep -qx tmpfs' in script
    assert 'mkdir -p /dev/shm/powder-election' not in script
    assert '169.254.169.123' in script and 'election-bootstrap.done' in script


def test_retries_cannot_spend_the_budget_again_from_zero():
    assert F.budget_envelope(4.0)['estimated_total_ceiling_usd'] == pytest.approx(57.392)
    for prior in (7., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            F.budget_envelope(prior)


def test_services_do_not_auto_restart_or_accept_injected_commands():
    unit = F.service_unit('powder-election-tikv', '/own/bin/tikv --config /own/config')
    assert 'User=ubuntu' in unit and 'Restart=no' in unit
    with pytest.raises(ValueError):
        F.service_unit('other-service', '/bin/true')
    with pytest.raises(ValueError):
        F.service_unit('powder-election-x', '/bin/true\nExecStart=/other')
