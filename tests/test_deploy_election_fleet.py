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
    assert F.preview()['max_compute_usd'] == pytest.approx(18 * 0.686 * 14)
    assert F.preview()['max_hours'] == 14 and F.preview()['approved_total_budget_usd'] == 200
    assert F.preview()['full_phase_cap_minutes'] == 810
    assert F.preview()['cleanup_reserve_s'] == 900


def test_one_second_config_has_consistent_lease_and_preserves_prevote():
    import tomllib
    cfg = tomllib.loads(F.tikv_config('us-east-1', 'use1-az1', 'rf7-v1'))
    raft = cfg['raftstore']
    assert raft['raft-base-tick-interval'] == '100ms'
    assert raft['raft-heartbeat-ticks'] == 2
    assert raft['raft-election-timeout-ticks'] == raft['raft-min-election-timeout-ticks'] == 10
    assert raft['raft-max-election-timeout-ticks'] == 20
    assert raft['raft-store-max-leader-lease'] == '900ms' and raft['prevote'] is True
    assert raft['hibernate-regions'] is False
    assert cfg['server']['grpc-keepalive-time'] == '10s'
    assert cfg['server']['grpc-keepalive-timeout'] == '3s'
    assert cfg['server']['labels']['host'] == 'rf7-v1'
    assert tomllib.loads(F.pd_config(7))['replication']['max-replicas'] == 7


def test_bootstrap_has_lifetime_and_tmpfs_gates_before_experiment():
    script = F.user_data()
    assert script.index('shutdown -h +840') < script.index('apt-get update')
    assert 'mkdir -p /run/powder-election' in script and 'grep -qx tmpfs' in script
    assert 'mkdir -p /dev/shm/powder-election' not in script
    assert '169.254.169.123' in script and 'election-bootstrap.done' in script


def test_retries_cannot_spend_the_budget_again_from_zero():
    assert F.budget_envelope(13.0)['estimated_total_ceiling_usd'] == pytest.approx(13 + 18 * 0.686 * 14 + 4)
    for prior in (24., -1., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            F.budget_envelope(prior)


def test_wakeup_check_scope_and_budget_are_independent_of_full_study():
    p = F.preview(wakeup_check=True)
    assert p['instances'] == 4 and p['voters'] == 3 and p['controllers'] == 1
    assert p['cohorts'] == {'3': {'us-east-1': 1, 'us-east-2': 1, 'us-west-2': 1}}
    assert p['trials_per_rf'] == 6 and p['pilot_per_rf'] == 0 and p['max_hours'] == 1
    assert p['hibernate_regions'] is False and p['grpc_keepalive_timeout_s'] == 3
    assert p['max_compute_usd'] == pytest.approx(2.744)
    b = F.budget_envelope(8, wakeup_check=True)
    assert b['estimated_total_ceiling_usd'] == pytest.approx(12.744)
    assert b['incremental_allowance_usd'] < 5
    with pytest.raises(ValueError):
        F.budget_envelope(196, wakeup_check=True)


def test_short_bootstrap_backstop_and_explicit_hibernation_controls():
    import tomllib
    script = F.user_data(max_minutes=60)
    assert script.index('shutdown -h +60') < script.index('apt-get update')
    for bad in (59, 841, 60.0, True):
        with pytest.raises(ValueError):
            F.user_data(max_minutes=bad)
    for mode in (True, False):
        cfg = tomllib.loads(F.tikv_config('us-east-1', 'az1', 'rf3-v1', hibernate_regions=mode))
        assert cfg['raftstore']['hibernate-regions'] is mode
    with pytest.raises(ValueError):
        F.tikv_config('us-east-1', 'az1', 'rf3-v1', hibernate_regions='false')


def test_services_do_not_auto_restart_or_accept_injected_commands():
    unit = F.service_unit('powder-election-tikv', '/own/bin/tikv --config /own/config')
    assert 'User=ubuntu' in unit and 'Restart=no' in unit
    with pytest.raises(ValueError):
        F.service_unit('other-service', '/bin/true')
    with pytest.raises(ValueError):
        F.service_unit('powder-election-x', '/bin/true\nExecStart=/other')


def test_minute_lifetime_envelope_is_bounded_by_the_approved_backstop():
    p = F.preview(max_minutes=400, observer_mode='batched-snapshot-v1')
    assert p['max_minutes'] == 400 and p['full_phase_cap_minutes'] == 370
    assert p['observer_mode'] == 'batched-snapshot-v1'
    assert p['max_compute_usd'] == pytest.approx(18 * 0.686 * 400 / 60)
    b = F.budget_envelope(13, max_minutes=400)
    assert b['estimated_total_ceiling_usd'] == pytest.approx(99.32)
    assert F.budget_envelope(13)['estimated_total_ceiling_usd'] == pytest.approx(189.872)
    with pytest.raises(ValueError, match='exceed'):
        F.budget_envelope(24)
    assert 'shutdown -h +400 ' in F.user_data(max_minutes=400)
    for bad in (59, 841, 400.0, True, '400'):
        with pytest.raises(ValueError):
            F.preview(max_minutes=bad)
    with pytest.raises(ValueError):
        F.preview(wakeup_check=True, max_minutes=60)
    with pytest.raises(ValueError, match='observer'):
        F.preview(observer_mode='fallback')


def test_bootstrap_disables_automatic_upgrades_and_service_restarts_first():
    script = F.user_data(max_minutes=540)
    first_apt = script.index('apt-get update')
    for needle in ('disable --now apt-daily.timer apt-daily-upgrade.timer',
                   'stop apt-daily.service apt-daily-upgrade.service unattended-upgrades.service',
                   'disable unattended-upgrades.service', "$nrconf{restart} = 'l';"):
        assert 0 < script.index(needle) < first_apt, needle
    assert script.index('shutdown -h +540') < script.index('apt-daily.timer')
