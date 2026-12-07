"""Auditable, exact resampling of measured full-election recovery times.

No measurements or default deployment are bundled here. ``create_election_profile``
returns a JSON-ready document; save it with ``json.dump``. ``load_election_profile``
accepts that document or its JSON path and returns an ordinary ``Mixture`` of
``Constant`` durations. These disconnect-to-leader samples already include
failure detection, pre-vote and voting: do not add a timer or vote delay.

Schema 1 requires a versioned ID (``name@v1``), primary-source status V, RF 3/5/7,
a 1 s nominal timeout, explicit regions and nonempty configuration/workload/failure
objects. ``topology.voters`` records each voter's ``store_id``, ``region``, ``az``
and ``az_id``; extra topology metadata (hosts, routes, management plane) is retained.
``source_hashes`` names SHA-256 hashes of the retained raw records and measurement
sources (including exact binaries/configuration). Those external files must be
verified during the measurement audit; this module cannot authenticate them.

``observation_counts.attempted`` is the sum of disjoint ``successful``, ``censored``
and ``invalid`` counts. Invalid trials need counted ``invalid_reasons``. Promotion
requires explicit ``validated=True``, ``conditional_on_success=False`` and no
censoring; schema 1 cannot resolve a censored recovery law. Clock uncertainty is
an explicit, finite, nonnegative bound in seconds, not an assumed zero.

Durations can be expanded ``samples_s`` or unique ``samples_s`` with positive
integer ``counts``. Hashes use sorted-key compact JSON (ASCII, no NaN), after
sorting/compacting the empirical law and sorting region names. ``dataset_sha256``
hashes {samples_s, counts}; ``topology_sha256`` hashes the topology object;
``profile_sha256`` hashes the entire normalized document except itself. The last
is the score/cache fingerprint: it includes both the law and all provenance.
Raw trial order/strata remain in the separately hashed source records. Content
hashes detect changes, not a dishonest or mistaken measurement validation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from numbers import Integral, Real
from os import PathLike
from pathlib import Path
from typing import Any

from powder.simulation.distributions import Constant, Mixture

_COUNT_FIELDS = {"attempted", "successful", "censored", "invalid"}
_FIELDS = {
    "schema_version", "kind", "id", "status", "endpoint", "rf", "timeout_s",
    "regions", "topology", "topology_sha256", "configuration", "workload",
    "failure", "source_hashes", "dataset_sha256", "samples_s", "counts",
    "observation_counts", "invalid_reasons", "censored", "validated",
    "conditional_on_success", "clock_uncertainty_s", "profile_sha256",
}
Source = Mapping[str, Any] | str | PathLike[str]


def _json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("profile must contain finite JSON values with string keys") from exc


def _hash(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _object(value: Any, name: str, *, allow_empty: bool = False) -> dict:
    if not isinstance(value, dict) or (not value and not allow_empty):
        raise ValueError(f"{name} must be a {'possibly empty' if allow_empty else 'nonempty'} object")
    if any(not isinstance(k, str) or not k.strip() for k in value):
        raise ValueError(f"{name} keys must be nonempty strings")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result) or (result <= 0 if positive else result < 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return result


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _law(samples: Iterable[float], counts: Iterable[int] | None) -> dict:
    if isinstance(samples, (str, bytes, Mapping)):
        raise ValueError("samples_s must be a nonempty sequence")
    try:
        values = [_number(v, "samples_s", positive=True) for v in samples]
        weights = ([1] * len(values) if counts is None else
                   [_integer(c, "counts", minimum=1) for c in counts])
    except TypeError as exc:
        raise ValueError("samples_s and counts must be sequences") from exc
    if not values or len(values) != len(weights):
        raise ValueError("samples_s and counts must be nonempty and equal length")
    if counts is not None and len(set(values)) != len(values):
        raise ValueError("compact samples_s with counts must be unique")
    combined = Counter()
    for value, weight in zip(values, weights):
        combined[value] += weight
    try:
        finite_total = math.isfinite(float(sum(weights)))
    except OverflowError:
        finite_total = False
    if not finite_total:
        raise ValueError("counts total exceeds finite mixture weights")
    support = sorted(combined)
    return {"samples_s": support, "counts": [combined[v] for v in support]}


def _regions(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("regions must be a nonempty list")
    regions = [_text(r, "region") for r in value]
    if len(set(regions)) != len(regions):
        raise ValueError("regions must be unique")
    return sorted(regions)


def _topology(value: Any, rf: int, regions: list[str]) -> dict:
    topology = _object(value, "topology")
    voters = topology.get("voters")
    if not isinstance(voters, list) or len(voters) != rf:
        raise ValueError("topology.voters must contain exactly rf voters")
    stores, placed_regions = set(), set()
    for voter in voters:
        voter = _object(voter, "topology voter")
        store = voter.get("store_id")
        if isinstance(store, Integral) and not isinstance(store, bool):
            store = str(_integer(store, "store_id", minimum=1))
        else:
            store = _text(store, "store_id")
        if store in stores:
            raise ValueError("topology store_id values must be unique")
        stores.add(store)
        placed_regions.add(_text(voter.get("region"), "voter region"))
        _text(voter.get("az"), "voter az")
        _text(voter.get("az_id"), "voter az_id")
    if placed_regions != set(regions):
        raise ValueError("topology voter regions must match regions")
    return topology


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _validated(source: Source) -> dict[str, Any]:
    if isinstance(source, Mapping):
        profile = json.loads(_json(dict(source)))  # Detached, JSON-only metadata.
    else:
        profile = json.loads(Path(source).read_text(encoding="utf-8"),
                             object_pairs_hook=_unique_keys)
    profile = _object(profile, "profile")
    missing, extra = _FIELDS - {"counts"} - profile.keys(), profile.keys() - _FIELDS
    if missing or extra:
        raise ValueError(f"profile fields: missing={sorted(missing)}, unknown={sorted(extra)}")
    if type(profile["schema_version"]) is not int or profile["schema_version"] != 1:
        raise ValueError("schema_version must be 1")
    for field, required in (("kind", "measured_election"), ("status", "V"),
                            ("endpoint", "disconnect_to_leader")):
        if profile[field] != required:
            raise ValueError(f"{field} must be {required!r}")
    if not re.fullmatch(r"\S+@v[1-9][0-9]*", _text(profile["id"], "id")):
        raise ValueError("id must be versioned as name@v1 (or a later version)")
    rf = _integer(profile["rf"], "rf")
    if rf not in (3, 5, 7):
        raise ValueError("rf must be 3, 5 or 7")
    profile["timeout_s"] = _number(profile["timeout_s"], "timeout_s", positive=True)
    if profile["timeout_s"] != 1.0:
        raise ValueError("schema 1 measured profiles support only timeout_s=1")
    profile["regions"] = _regions(profile["regions"])
    topology = _topology(profile["topology"], rf, profile["regions"])
    for field in ("configuration", "workload", "failure"):
        _object(profile[field], field)
    for name, digest in _object(profile["source_hashes"], "source_hashes").items():
        _sha256(digest, f"source_hashes[{name!r}]")
    profile["clock_uncertainty_s"] = _number(profile["clock_uncertainty_s"],
                                             "clock_uncertainty_s")
    if "counts" in profile and not isinstance(profile["counts"], list):
        raise ValueError("counts must be an integer array when present")
    law = _law(profile["samples_s"], profile.get("counts"))
    profile.update(law)
    observed = _object(profile["observation_counts"], "observation_counts")
    if observed.keys() != _COUNT_FIELDS:
        raise ValueError(f"observation_counts must contain {sorted(_COUNT_FIELDS)}")
    for name, count in observed.items():
        _integer(count, f"observation_counts.{name}")
    if observed["successful"] != sum(law["counts"]):
        raise ValueError("successful count must equal the total sample counts")
    if observed["attempted"] != sum(observed[k] for k in ("successful", "censored", "invalid")):
        raise ValueError("attempted count must equal successful + censored + invalid")
    reasons = _object(profile["invalid_reasons"], "invalid_reasons", allow_empty=True)
    if sum(_integer(n, "invalid_reasons count", minimum=1) for n in reasons.values()) != observed["invalid"]:
        raise ValueError("invalid_reasons counts must sum to the invalid trial count")
    if type(profile["censored"]) is not bool or profile["censored"] != (observed["censored"] > 0):
        raise ValueError("censored flag must match the censored trial count")
    if profile["censored"]:
        raise ValueError("censored trials cannot be promoted to an exact recovery law")
    if profile["validated"] is not True:
        raise ValueError("profile must be explicitly validated before promotion")
    if profile["conditional_on_success"] is not False:
        raise ValueError("successful-only conditional profiles cannot be promoted")
    for field, expected in (("dataset_sha256", _hash(law)),
                            ("topology_sha256", _hash(topology)),
                            ("profile_sha256", _hash({k: v for k, v in profile.items()
                                                      if k != "profile_sha256"}))):
        if _sha256(profile[field], field) != expected:
            raise ValueError(f"{field} mismatch")
    return profile


def create_election_profile(
    samples_s: Iterable[float], *, profile_id: str, rf: int, timeout_s: float,
    regions: Sequence[str], topology: dict[str, Any], configuration: dict[str, Any],
    workload: dict[str, Any], failure: dict[str, Any], source_hashes: dict[str, str],
    observation_counts: dict[str, int], validated: bool, conditional_on_success: bool,
    clock_uncertainty_s: float, counts: Iterable[int] | None = None,
    invalid_reasons: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Create a validated JSON-ready profile; all measurement metadata is supplied.

    ``samples_s`` are observed full disconnect-to-leader durations, not campaign
    durations. Optional ``counts`` compact repeated values and must be positive
    integers aligned with unique samples. Attempt counts and validation/selection
    declarations are mandatory; none are inferred from just successful samples.
    Invalid trials require explicit counted exclusion reasons. Raw attempts and
    their source files must be retained separately. No files are written here.
    """
    law = _law(samples_s, counts)
    _object(observation_counts, "observation_counts")
    profile = {
        "schema_version": 1, "kind": "measured_election", "id": profile_id,
        "status": "V", "endpoint": "disconnect_to_leader", "rf": rf,
        "timeout_s": _number(timeout_s, "timeout_s", positive=True),
        "regions": _regions(regions), "topology": topology,
        "topology_sha256": _hash(topology), "configuration": configuration,
        "workload": workload, "failure": failure, "source_hashes": source_hashes,
        "dataset_sha256": _hash(law), **law, "observation_counts": observation_counts,
        "invalid_reasons": {} if invalid_reasons is None else invalid_reasons,
        "censored": observation_counts.get("censored", 0) != 0,
        "validated": validated, "conditional_on_success": conditional_on_success,
        "clock_uncertainty_s": _number(clock_uncertainty_s, "clock_uncertainty_s"),
    }
    profile["profile_sha256"] = _hash(profile)
    return _validated(profile)


def load_election_profile(
    source: Source, *, expected_rf: int | None = None,
    expected_timeout_s: float | None = None, expected_regions: Sequence[str] | None = None,
    expected_topology: dict[str, Any] | None = None,
) -> Mixture:
    """Validate a mapping/JSON path and return its exact empirical ``Mixture``.

    Expected values opt into strict deployment compatibility, never rescaling or
    reweighting a profile. Regions compare as sets; topology compares its complete
    canonical JSON hash, including placement and extra metadata. Dict key order
    is irrelevant; topology list order is retained. Use ``profile_fingerprint``
    alongside this law in every score/cache key. No detection/vote term is added.
    """
    profile = _validated(source)
    if expected_rf is not None and _integer(expected_rf, "expected_rf") != profile["rf"]:
        raise ValueError("profile rf does not match expected_rf")
    if (expected_timeout_s is not None and
            _number(expected_timeout_s, "expected_timeout_s", positive=True) != profile["timeout_s"]):
        raise ValueError("profile timeout_s does not match expected_timeout_s")
    if expected_regions is not None and _regions(expected_regions) != profile["regions"]:
        raise ValueError("profile regions do not match expected_regions")
    if expected_topology is not None and _hash(expected_topology) != profile["topology_sha256"]:
        raise ValueError("profile topology does not match expected_topology")
    return Mixture(weights=profile["counts"],
                   components=[Constant(value) for value in profile["samples_s"]])


def profile_fingerprint(source: Source) -> str:
    """Return the validated SHA-256 law + metadata fingerprint for provenance.

    Expanded and compact representations of the same observations have the same
    fingerprint. Changing sample multiplicities, source hashes, placement, timing
    uncertainty or other metadata changes it and must use a new versioned ID.
    This does not enforce immutability across separately stored historical files.
    """
    return _validated(source)["profile_sha256"]


# ---------------------------------------------------------------------------
# Measured per-RSM-size election laws used by the Markov and Monte Carlo models
# ---------------------------------------------------------------------------

#: Committed profiles from run electcal-rf357-batch-h0-t1-20261126c (docs/plans/figs-04-tikv-election-calibration.md,
#: Section 13): TiKV 8.5.8, hibernation off, gRPC timeout 3 s, nominal 1 s election timeout, pre-vote, Virginia/Ohio/Oregon,
#: low load, leader peer-network blackhole. 3,000 audited physical trials per RF. Pinned: an edited file fails to load.
MEASURED_PROFILE_DIR = Path(__file__).resolve().parents[2] / "data" / "election_profiles"
MEASURED_PROFILES = {
    3: ("tikv8.5.8-hibernate-off-grpc3s-rf3-t1-va-oh-or@v1.json",
        "f22ba7b02dabd3e593836744c1aea02a175fdb2930c7ca68be7e160ffcb00cb0"),
    5: ("tikv8.5.8-hibernate-off-grpc3s-rf5-t1-va-oh-or@v1.json",
        "b2dc39c6a0af76558a3bf1f4e184b3d7fb342d80cc8ecca95cda4decffa77a82"),
    7: ("tikv8.5.8-hibernate-off-grpc3s-rf7-t1-va-oh-or@v1.json",
        "494f5968a87764c4ffc73e127c2020849455970bf78193b7f6bb76dc4e863acb"),
}


def measured_election_times(directory: str | PathLike[str] | None = None, *, strict: bool = False):
    """The measured RF3/RF5/RF7 laws as an ``ElectionTimesByRSMSize``.

    Each file must match its pinned fingerprint. Other RSM sizes use the nearest measured size
    (ties to the smaller, slower size) unless ``strict``; see ``powder.simulation.election_times``.
    """
    from powder.simulation.election_times import ElectionTimesByRSMSize

    root = Path(directory) if directory is not None else MEASURED_PROFILE_DIR
    laws, fingerprints, shared = {}, [], None
    for rf, (name, pinned) in MEASURED_PROFILES.items():
        path = root / name
        fingerprint = profile_fingerprint(path)
        if fingerprint != pinned:
            raise ValueError(f"{path}: fingerprint {fingerprint} does not match pinned {pinned}; "
                             "a changed measurement needs a new versioned profile")
        doc = json.loads(path.read_text(encoding="utf-8"))
        # The three laws must describe one configuration, differing only in voter count.
        config = {k: v for k, v in doc["configuration"].items() if k != "measurement_source_commit"}
        if shared is None:
            shared = config
        elif config != shared:
            raise ValueError(f"{path}: configuration differs from the other measured profiles")
        laws[rf] = load_election_profile(path, expected_rf=rf, expected_timeout_s=1.0)
        fingerprints.append(fingerprint)
    combined = hashlib.sha256("|".join(fingerprints).encode()).hexdigest()
    return ElectionTimesByRSMSize(laws, fingerprint=combined, strict=strict,
                                  source="measured TiKV 8.5.8 hibernation-off RF3/RF5/RF7 profiles")


def measured_raft_protocol(**kwargs):
    """``RaftLikeProtocol`` whose election time is the measured law for the RSM's size."""
    from powder.simulation.protocol import RaftLikeProtocol

    strict = kwargs.pop("strict", False)
    return RaftLikeProtocol(election_time_dist=measured_election_times(strict=strict), **kwargs)


#: Virginia-Ohio round trip p50 (docs/plans/pingpair-va-oh-24h.md, 24 h ping pair): the measured profiles' quorum RTT.
VA_OH_RTT_P50_S = 0.01142
#: Network rounds in an election: pre-vote and vote.
ELECTION_ROUNDS = 2


def timeout_scaled_election_times(scale: float = 10.0, *, network_s: float = ELECTION_ROUNDS * VA_OH_RTT_P50_S,
                                  strict: bool = False):
    """The measured 1 s-timeout laws stretched to a ``scale`` x longer election timeout (docs/plans/exec-09-mc-match.md).

    Everything in a measured duration scales with the Raft tick (the randomized timeout, the heartbeat offset at the
    isolation) except the network part ``network_s`` (two vote rounds at the profiles' quorum RTT), so each sample
    ``t`` becomes ``scale * (t - network_s) + network_s``. At ``scale = 10`` this is TiKV's default 10 s timeout. A
    derivation, not a measurement: the exec #9 live RF5 crash elections (10 s default, hibernation on) averaged 13.06 s
    vs this law's 11.68 s."""
    from powder.simulation.distributions import Constant, Mixture
    from powder.simulation.election_times import ElectionTimesByRSMSize

    base = measured_election_times(strict=strict)
    laws = {}
    for rf in base.sizes:
        law = base.for_size(rf) if hasattr(base, "for_size") else base._by_size[rf]
        laws[rf] = Mixture(weights=list(law.weights),
                           components=[Constant(scale * (c.value - network_s) + network_s) for c in law.components])
    fp = hashlib.sha256(f"{base.fingerprint}|x{scale:g}|net{network_s:.6f}".encode()).hexdigest()
    return ElectionTimesByRSMSize(laws, fingerprint=fp, strict=strict,
                                  source=f"{base.source}, timeout x{scale:g} (network {network_s * 1000:.1f} ms unscaled)")


def timeout_scaled_raft_protocol(scale: float = 10.0, **kwargs):
    """``RaftLikeProtocol`` with :func:`timeout_scaled_election_times`."""
    from powder.simulation.protocol import RaftLikeProtocol

    strict = kwargs.pop("strict", False)
    return RaftLikeProtocol(election_time_dist=timeout_scaled_election_times(scale, strict=strict), **kwargs)
