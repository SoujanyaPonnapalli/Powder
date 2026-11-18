"""Synthetic unit fixtures only; these are not measured TiKV profiles."""

import copy
import hashlib
import json

import numpy as np
import pytest

from powder.faults.election_profiles import (
    create_election_profile,
    load_election_profile,
    profile_fingerprint,
)
from powder.mc_jobs import distribution_spec
from powder.simulation.distributions import Constant, Mixture


SAMPLES = [1.0, 1.0, 1.5, 2.25, 2.25, 2.25, 4.0, 4.0]
REGIONS = ["us-east-1", "us-east-2", "us-west-2"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def topology(rf=3):
    placement = {3: [1, 1, 1], 5: [2, 2, 1], 7: [3, 2, 2]}[rf]
    voters = []
    for region, count in zip(REGIONS, placement):
        for az in range(count):
            voters.append({"store_id": len(voters) + 1, "region": region,
                           "az": f"{region}{chr(97 + az)}",
                           "az_id": f"synthetic-{region}-az{az + 1}"})
    return {"voters": voters, "network_route": "synthetic unit-test route"}


@pytest.fixture
def metadata():
    return {
        "profile_id": "synthetic-test-election@v1", "rf": 3, "timeout_s": 1.0,
        "regions": REGIONS.copy(), "topology": topology(),
        "configuration": {"binary": "synthetic unit-test binary", "pre_vote": True},
        "workload": {"mode": "synthetic active low load", "writes_per_s": 10},
        "failure": {"mode": "synthetic leader isolation", "surviving_quorum": True},
        "source_hashes": {"synthetic_raw_records": digest(SAMPLES),
                          "synthetic_binary": hashlib.sha256(b"unit-test binary").hexdigest()},
        "observation_counts": {"attempted": 8, "successful": 8, "censored": 0, "invalid": 0},
        "validated": True, "conditional_on_success": False, "clock_uncertainty_s": 0.001,
    }


@pytest.fixture
def profile(metadata):
    return create_election_profile(SAMPLES, **metadata)


def draws(distribution, seed, n=2000):
    rng = np.random.default_rng(seed)
    return np.array([distribution.sample(rng) for _ in range(n)])


def test_exact_law_moments_ties_frequencies_and_quantiles(profile):
    law = load_election_profile(profile)
    assert isinstance(law, Mixture)
    assert all(isinstance(c, Constant) for c in law.components)
    assert [c.value for c in law.components] == [1.0, 1.5, 2.25, 4.0]
    assert law.weights == [2 / 8, 1 / 8, 3 / 8, 2 / 8]
    assert law.mean == pytest.approx(np.mean(SAMPLES))
    second_moment = sum(w * c.value ** 2 for w, c in zip(law.weights, law.components))
    assert second_moment == pytest.approx(np.mean(np.square(SAMPLES)))
    assert second_moment - law.mean ** 2 == pytest.approx(np.var(SAMPLES))
    for value in sorted(set(SAMPLES)):
        assert law.cdf(value) == pytest.approx(np.mean(np.asarray(SAMPLES) <= value))
        assert law.cdf(np.nextafter(value, -np.inf)) == pytest.approx(
            np.mean(np.asarray(SAMPLES) < value))
    for p in (0.0, 0.1, 0.25, 0.3, 0.6, 0.75, 0.9, 1.0):
        expected = sorted(SAMPLES)[max(0, int(np.ceil(p * len(SAMPLES))) - 1)]
        assert law.ppf(p) == pytest.approx(expected, abs=1e-10)
    sampled = draws(law, seed=457, n=60_000)
    assert set(sampled) == set(SAMPLES)  # No interpolation, tails, timer or vote term.
    assert np.mean(sampled) == pytest.approx(law.mean, abs=0.02)
    assert np.mean(sampled ** 2) == pytest.approx(second_moment, abs=0.09)
    frequencies = [np.mean(sampled == c.value) for c in law.components]
    assert frequencies == pytest.approx(law.weights, abs=0.008)


def test_json_round_trip_and_rust_distribution_spec(profile, tmp_path):
    path = tmp_path / "synthetic-election.json"
    path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    law = load_election_profile(path)
    expected = {"type": "mixture", "components": [
        {"weight": 2 / 8, "dist": {"type": "constant", "value": 1.0}},
        {"weight": 1 / 8, "dist": {"type": "constant", "value": 1.5}},
        {"weight": 3 / 8, "dist": {"type": "constant", "value": 2.25}},
        {"weight": 2 / 8, "dist": {"type": "constant", "value": 4.0}},
    ]}
    assert json.loads(json.dumps(distribution_spec(law))) == expected
    assert distribution_spec(load_election_profile(json.loads(path.read_text()))) == expected
    assert profile_fingerprint(path) == profile["profile_sha256"]
    assert profile["dataset_sha256"] == digest({"samples_s": profile["samples_s"],
                                                "counts": profile["counts"]})
    assert profile["topology_sha256"] == digest(profile["topology"])
    assert profile_fingerprint(profile) == digest({k: v for k, v in profile.items()
                                                  if k != "profile_sha256"})


@pytest.mark.parametrize("seed", [0, 17, 2026])
def test_seeded_sampling_is_deterministic(profile, seed):
    a = draws(load_election_profile(profile), seed)
    b = draws(load_election_profile(profile), seed)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, draws(load_election_profile(profile), seed + 1))


def test_expanded_compact_and_key_order_have_identical_fingerprints(metadata, profile):
    compact = create_election_profile([4, 1, 2.25, 1.5], counts=[2, 2, 3, 1], **metadata)
    assert compact == profile
    raw = dict(reversed(list(profile.items())))
    raw.pop("counts")
    raw["samples_s"] = list(reversed(SAMPLES))
    raw["regions"] = list(reversed(REGIONS))
    before = copy.deepcopy(raw)
    assert profile_fingerprint(raw) == profile_fingerprint(profile)
    assert np.array_equal(draws(load_election_profile(raw), 42),
                          draws(load_election_profile(compact), 42))
    assert raw == before  # Validation never mutates caller-owned data.


def test_single_tied_value_still_uses_mixture(metadata):
    law = load_election_profile(create_election_profile([1.75] * 8, **metadata))
    assert isinstance(law, Mixture)
    assert distribution_spec(law) == {"type": "mixture", "components": [
        {"weight": 1.0, "dist": {"type": "constant", "value": 1.75}}]}
    assert np.all(draws(law, 5) == 1.75)


@pytest.mark.parametrize("rf", [3, 5, 7])
def test_supported_rfs_and_explicit_compatibility(metadata, rf):
    metadata.update(rf=rf, topology=topology(rf))
    p = create_election_profile(SAMPLES, **metadata)
    law = load_election_profile(p, expected_rf=rf, expected_timeout_s=1,
                                expected_regions=list(reversed(REGIONS)),
                                expected_topology=metadata["topology"])
    assert law.mean == pytest.approx(np.mean(SAMPLES))


@pytest.mark.parametrize("expected", [
    {"expected_rf": 5}, {"expected_rf": 7}, {"expected_rf": True},
    {"expected_timeout_s": 2}, {"expected_timeout_s": 0.1},
    {"expected_timeout_s": float("inf")},
    {"expected_regions": ["us-east-1", "us-east-2", "eu-west-1"]},
    {"expected_regions": ["us-east-1", "us-east-1", "us-west-2"]},
])
def test_incompatible_deployments_rejected(profile, expected):
    with pytest.raises(ValueError):
        load_election_profile(profile, **expected)


def test_concrete_placement_and_extra_topology_metadata_are_checked(profile):
    changed = copy.deepcopy(profile["topology"])
    changed["voters"][0]["az_id"] += "-different"
    with pytest.raises(ValueError, match="expected_topology"):
        load_election_profile(profile, expected_topology=changed)
    changed = copy.deepcopy(profile["topology"])
    changed["network_route"] = "different synthetic route"
    with pytest.raises(ValueError, match="expected_topology"):
        load_election_profile(profile, expected_topology=changed)
    reordered = dict(reversed(list(profile["topology"].items())))
    load_election_profile(profile, expected_topology=reordered)


@pytest.mark.parametrize("sample", [0, -0.01, float("nan"), float("inf"),
                                    -float("inf"), "1.2", True, None])
def test_invalid_samples_rejected(metadata, sample):
    with pytest.raises(ValueError, match="samples_s"):
        create_election_profile([sample] * 8, **metadata)


@pytest.mark.parametrize("samples, counts", [
    ([], None), ([1, 2], [8]), ([1, 2], [0, 8]), ([1, 2], [-1, 9]),
    ([1, 2], [2.0, 6.0]), ([1, 2], [True, 7]), ([1, 1], [4, 4]),
    ([1, 2], [10 ** 400, 1]),
])
def test_invalid_sample_arrays_and_weights_rejected(metadata, samples, counts):
    with pytest.raises(ValueError):
        create_election_profile(samples, counts=counts, **metadata)


@pytest.mark.parametrize("field, value", [
    ("schema_version", 2), ("schema_version", True), ("kind", "empirical"),
    ("status", "S"), ("status", "U"), ("endpoint", "disconnect_to_commit"),
    ("endpoint", "campaign_to_leader"), ("id", "not-versioned"), ("id", "test@v0"),
    ("rf", 4), ("rf", 3.0), ("rf", True), ("timeout_s", 2),
    ("regions", []), ("regions", ["us-east-1"] * 3),
    ("configuration", {}), ("workload", {}), ("failure", {}),
    ("source_hashes", {}), ("source_hashes", {"raw": "not-a-sha256"}),
    ("validated", False), ("validated", 1), ("conditional_on_success", True),
    ("conditional_on_success", 0), ("counts", None), ("censored", 0),
])
def test_invalid_schema_metadata_and_promotion_flags(profile, field, value):
    profile[field] = value
    with pytest.raises(ValueError):
        load_election_profile(profile)
    with pytest.raises(ValueError):
        profile_fingerprint(profile)


@pytest.mark.parametrize("uncertainty", [-0.001, None, True, float("nan"), float("inf")])
def test_clock_uncertainty_must_be_explicit_and_finite(metadata, uncertainty):
    metadata["clock_uncertainty_s"] = uncertainty
    with pytest.raises(ValueError, match="clock_uncertainty_s"):
        create_election_profile(SAMPLES, **metadata)


@pytest.mark.parametrize("change", ["wrong_rf", "missing_az", "duplicate_store", "wrong_region"])
def test_inconsistent_placement_metadata_rejected(profile, change):
    voters = profile["topology"]["voters"]
    if change == "wrong_rf":
        voters.pop()
    elif change == "missing_az":
        voters[0].pop("az")
    elif change == "duplicate_store":
        voters[0]["store_id"] = str(voters[1]["store_id"])
    else:
        voters[0]["region"] = "eu-west-1"
    with pytest.raises(ValueError):
        load_election_profile(profile)


@pytest.mark.parametrize("change", ["sample_total", "attempt_total", "negative", "fractional", "missing"])
def test_observation_counts_must_account_for_every_attempt(profile, change):
    observed = profile["observation_counts"]
    if change == "sample_total":
        observed["successful"] -= 1
    elif change == "attempt_total":
        observed["attempted"] += 1
    elif change == "negative":
        observed["invalid"] = -1
    elif change == "fractional":
        observed["attempted"] = 8.0
    else:
        observed.pop("censored")
    with pytest.raises(ValueError):
        load_election_profile(profile)


def test_censored_trials_cannot_be_hidden_or_promoted(metadata, profile):
    metadata["observation_counts"].update(attempted=9, censored=1)
    with pytest.raises(ValueError, match="censored trials"):
        create_election_profile(SAMPLES, **metadata)
    profile["observation_counts"].update(attempted=9, censored=1)
    with pytest.raises(ValueError, match="censored flag"):
        load_election_profile(profile)  # False flag cannot hide the retained attempt.
    profile["censored"] = True
    with pytest.raises(ValueError, match="censored trials"):
        load_election_profile(profile)  # Even a claimed validated profile is rejected.


def test_invalid_exclusions_need_audited_reasons(metadata):
    metadata["observation_counts"].update(attempted=10, invalid=2)
    with pytest.raises(ValueError, match="invalid_reasons"):
        create_election_profile(SAMPLES, **metadata)
    p = create_election_profile(SAMPLES, invalid_reasons={"synthetic observer failure": 2},
                                **metadata)
    assert p["invalid_reasons"] == {"synthetic observer failure": 2}
    assert load_election_profile(p).mean == pytest.approx(np.mean(SAMPLES))
    metadata["validated"] = False
    with pytest.raises(ValueError, match="validated"):
        create_election_profile(SAMPLES, invalid_reasons={"synthetic observer failure": 2},
                                **metadata)


@pytest.mark.parametrize("field", ["samples_s", "counts", "topology", "dataset_sha256",
                                    "topology_sha256", "profile_sha256", "source_hashes",
                                    "configuration", "workload", "failure", "clock_uncertainty_s"])
def test_hash_tampering_is_rejected(profile, field):
    if field == "samples_s":
        profile[field][0] = 1.01
    elif field == "counts":
        profile[field][0] += 1
        profile[field][-1] -= 1  # Preserve the total: this must still invalidate the hash.
    elif field == "topology":
        profile[field]["voters"][0]["az"] += "-changed"
    elif field.endswith("sha256"):
        profile[field] = hashlib.sha256(b"different synthetic content").hexdigest()
    elif field == "source_hashes":
        profile[field]["synthetic_raw_records"] = hashlib.sha256(b"other raw fixture").hexdigest()
    elif field == "clock_uncertainty_s":
        profile[field] = 0.002
    else:
        profile[field]["changed"] = True
    with pytest.raises(ValueError, match="sha256.*mismatch"):
        load_election_profile(profile)


def test_fingerprint_changes_with_law_and_metadata(metadata, profile):
    baseline = profile_fingerprint(profile)
    for field, value in (("workload", {"mode": "different synthetic load"}),
                         ("clock_uncertainty_s", 0.002),
                         ("source_hashes", {"other_raw": digest(["other synthetic data"])})):
        changed = copy.deepcopy(metadata)
        changed[field] = value
        assert profile_fingerprint(create_election_profile(SAMPLES, **changed)) != baseline
    assert profile_fingerprint(create_election_profile([1.1] * 8, **metadata)) != baseline
    changed = copy.deepcopy(metadata)
    changed["topology"]["network_route"] = "other synthetic route"
    assert profile_fingerprint(create_election_profile(SAMPLES, **changed)) != baseline
    changed["topology"]["network_route"] = metadata["topology"]["network_route"]
    changed["profile_id"] = "synthetic-test-election@v2"
    assert profile_fingerprint(create_election_profile(SAMPLES, **changed)) != baseline


def test_missing_unknown_and_duplicate_json_fields_are_rejected(profile, tmp_path):
    missing = copy.deepcopy(profile)
    missing.pop("validated")
    with pytest.raises(ValueError, match="missing"):
        load_election_profile(missing)
    with pytest.raises(ValueError, match="unknown"):
        load_election_profile({**profile, "weights": profile["counts"]})
    duplicate = json.dumps(profile).replace('"rf": 3', '"rf": 5, "rf": 3')
    path = tmp_path / "duplicate.json"
    path.write_text(duplicate, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: rf"):
        load_election_profile(path)


def test_metadata_is_detached_and_nonfinite_metadata_rejected(metadata, profile):
    metadata["configuration"]["pre_vote"] = False
    assert profile["configuration"]["pre_vote"] is True
    metadata["workload"]["writes_per_s"] = float("nan")
    with pytest.raises(ValueError, match="finite JSON"):
        create_election_profile(SAMPLES, **metadata)
