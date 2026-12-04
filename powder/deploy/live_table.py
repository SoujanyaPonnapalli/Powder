"""Build the gradient table from a running cluster (docs/plans/tidb-pd-gradient-live.md §4).

Inputs are PD's own documents (``/pd/api/v1/stores``, ``/pd/api/v1/regions``) and the catalogue-mode spec the cluster
was deployed from. A store is bound to its catalogue machine through its ``host`` label (the node name, set by
``topology.store_labels``) and the spec's slots; its other labels must match what the topology rendered, so a store
that was re-labelled or replaced by an unexpected host is rejected instead of being scored with the wrong rates.
All Regions get entries, system Regions included.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from powder.faults.library import canonical_json

from .pd_gradients import (DEFAULT_CAP_FRACTION, DEFAULT_CAP_MIN, DEFAULT_CAP_WINDOW_S, DEFAULT_TIE_REL, LEVELS,
                           GradientTable, RepairWaveCap, build_gradient_table)
from .pd_oracle import OracleError, StoreSignature
from .placement import SYSTEM_CLASS
from .regionmap import from_pd_json, parse_stores
from .spec import ClusterSpec, load_catalogue, plan_nodes
from .topology import label_value, machine_class_label

ROOT = Path(__file__).resolve().parents[2]


class LiveTableError(ValueError):
    pass


def expected_labels(spec: ClusterSpec) -> dict[str, dict[str, str]]:
    """Node name -> the store labels the topology renders (zone from the catalogue AZ)."""
    if not spec.uses_catalogue:
        raise LiveTableError("the live gradient table needs a catalogue-mode spec (every TiKV slot a catalogue machine)")
    out = {}
    for n in plan_nodes(spec):
        if n.role in ("tikv", "systikv"):
            out[n.name] = {"region": label_value(n.region), "zone": label_value(n.zone or n.region),
                           "host": label_value(n.name),
                           "machine_class": SYSTEM_CLASS if n.role == "systikv" else machine_class_label(n.machine)}
    return out


def store_machines(stores_doc: dict, spec: ClusterSpec) -> dict[int, str]:
    """PD store ID -> catalogue machine ID, for every store; errors on unknown hosts or changed labels."""
    machine_of = {n.name: n.machine for n in plan_nodes(spec) if n.role in ("tikv", "systikv")}
    labels = expected_labels(spec)
    out: dict[int, str] = {}
    seen_hosts: set[str] = set()
    for sid, s in parse_stores(stores_doc).items():
        if s.state.lower() == "tombstone":
            continue
        if s.host not in machine_of:
            raise LiveTableError(f"store {sid} has host label {s.host!r}, which is not a TiKV slot of the spec")
        if s.host in seen_hosts:
            raise LiveTableError(f"two live stores claim host {s.host!r}")
        seen_hosts.add(s.host)
        got = {"region": s.region, "zone": s.zone, "host": s.host, "machine_class": s.machine_class}
        if got != labels[s.host]:
            raise LiveTableError(f"store {sid} labels {got} differ from the deployed topology {labels[s.host]}")
        out[sid] = machine_of[s.host]
    return out


@dataclass(frozen=True)
class ClusterInputs:
    machines: dict[int, str]                 # PD store -> catalogue machine
    rates: dict[int, Any]                    # PD store -> ExtractedRates
    signatures: dict[int, StoreSignature]
    cost: dict[int, float]
    groups: dict[int, str]                   # "user" / "system"


def cluster_inputs(spec: ClusterSpec, stores_doc: dict) -> ClusterInputs:
    """Each live store's machine, rates ($/h) and labels, checked against the spec and the catalogue file."""
    from scripts.export_pd_oracle_scores import machine_rates

    machines = store_machines(stores_doc, spec)
    cat, sha = load_catalogue(spec.catalogue)
    if sha != spec.catalogue_sha256:
        raise LiveTableError("the catalogue file changed since the spec was parsed")
    rates = machine_rates(cat, set(machines.values()), scenario=spec.scenario, price=spec.catalogue_price,
                          rate_scale=spec.fault_rate_scale)
    parsed = parse_stores(stores_doc)
    sigs = {sid: StoreSignature(parsed[sid].machine_class, parsed[sid].region, parsed[sid].zone, parsed[sid].host)
            for sid in machines}
    return ClusterInputs(machines, {sid: rates[m][0] for sid, m in machines.items()}, sigs,
                         {sid: rates[m][1] for sid, m in machines.items()}, store_groups(sigs))


def store_groups(sigs: dict[int, StoreSignature]) -> dict[int, str]:
    """Placement-rule domain of each store: system data lives only on system stores, user data only elsewhere."""
    return {sid: "system" if sig.machine_class == SYSTEM_CLASS else "user" for sid, sig in sigs.items()}


def region_placements(regions_doc: dict) -> list[tuple[int, ...]]:
    """Distinct voter store sets of all Regions (system Regions included)."""
    m = from_pd_json(regions_doc, 0.0)
    return sorted({tuple(sorted(r.voters)) for r in m.regions if r.voters})


def _code_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def model_id(spec: ClusterSpec, protocol_fingerprint: str, *, tie_rel: float, cap: RepairWaveCap,
             commit: str | None = None) -> str:
    """Immutable identity of everything that determines the gradients and the scorer's rules."""
    from powder.faults import FaultLibrary

    lib = FaultLibrary.load()
    doc = {"spec": spec.spec_hash(), "catalogue": spec.catalogue_sha256, "scenario": spec.scenario,
           "scenario_entry": hashlib.sha256(canonical_json(lib.get(spec.scenario, "scenario")).encode()).hexdigest(),
           "levels": LEVELS,
           "election": protocol_fingerprint, "tie_rel": tie_rel,
           "cap": [cap.fraction, cap.min_cap, cap.window_s], "commit": commit or _code_commit()}
    return "powder-" + hashlib.sha256(canonical_json(doc).encode()).hexdigest()[:20]


def _protocol_and_fingerprint(protocol=None):
    if protocol is not None:
        return protocol, getattr(getattr(protocol, "election_time_dist", None), "fingerprint", "custom")
    from powder.faults.election_profiles import measured_raft_protocol

    proto = measured_raft_protocol()
    return proto, getattr(proto.election_time_dist, "fingerprint", "measured")


def build_live_table(spec: ClusterSpec, stores_doc: dict, regions_doc: dict, *, protocol=None, workers: int = 1,
                     backend: str = "auto", tie_rel: float = DEFAULT_TIE_REL, cap: RepairWaveCap | None = None,
                     placements: Iterable[Iterable[int]] | None = None) -> GradientTable:
    """The gradient table for this cluster: rates of each store's catalogue machine under the spec's scenario."""
    inputs = cluster_inputs(spec, stores_doc)
    store_rates, sigs, store_cost = inputs.rates, inputs.signatures, inputs.cost
    wanted = [tuple(sorted(p)) for p in placements] if placements is not None else region_placements(regions_doc)
    unknown = sorted({s for p in wanted for s in p} - set(inputs.machines))
    if unknown:
        raise LiveTableError(f"Regions use stores without a catalogue machine: {unknown}")
    cap = cap or RepairWaveCap(DEFAULT_CAP_FRACTION, DEFAULT_CAP_MIN, DEFAULT_CAP_WINDOW_S)
    proto, fingerprint = _protocol_and_fingerprint(protocol)
    mid = model_id(spec, str(fingerprint), tie_rel=tie_rel, cap=cap)
    try:
        return build_gradient_table(wanted, store_rates, sigs, store_cost, protocol=proto, model_id=mid,
                                    backend=backend, workers=workers, tie_rel=tie_rel, cap=cap,
                                    store_group=inputs.groups)
    except OracleError as e:
        raise LiveTableError(str(e)) from e


def main(argv: list[str] | None = None) -> None:
    import argparse

    from .spec import parse_spec
    from .pd_gradients import write_table

    ap = argparse.ArgumentParser(description="Build the gradient table for a running catalogue-mode cluster.")
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--stores", type=Path, required=True, help="GET /pd/api/v1/stores")
    ap.add_argument("--regions", type=Path, required=True, help="GET /pd/api/v1/regions")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(argv)
    table = build_live_table(parse_spec(a.spec), json.loads(a.stores.read_text()), json.loads(a.regions.read_text()),
                             workers=a.workers)
    write_table(table, a.output)
    print(f"{a.output}: model {table.model_id}, {len({e.placement for e in table.slots})} placements, "
          f"{len(table.stores)} stores")


if __name__ == "__main__":
    main()
