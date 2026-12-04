#!/usr/bin/env python3
"""Export a PD oracle table for one TiDB cluster's PD store IDs.

Version 1 (``--candidates``): scored physical placements. Version 2 (``--placements``): replacement-ranking gradients
(docs/plans/tidb-pd-gradient-repair.md), computed from the fault catalogue's rates of the machine behind every store.

The machine mapping must correspond to the same physical machines used for scoring. A mismatched mapping or changed PD
store labels causes the runtime oracle to defer to PD; do not map a sampled catalogue machine to an unrelated deployed
machine just to fill the table.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from powder.deploy.pd_oracle import OracleError, StoreSignature, from_candidates  # noqa: E402
from powder.deploy.regionmap import parse_stores  # noqa: E402
from powder.placement_optimizer import PlacementCandidate  # noqa: E402

DEFAULT_SCENARIO = "scenario/canonical-central-az-aware@v3"


def _signatures(stores_doc: dict) -> dict[int, StoreSignature]:
    return {store_id: StoreSignature(s.machine_class, s.region, s.zone, s.host)
            for store_id, s in parse_stores(stores_doc).items()}


def export(candidates_doc: dict, mapping: dict, stores_doc: dict, model_id: str) -> dict:
    machine_to_store = dict(mapping)
    candidates = [PlacementCandidate(str(c["candidate_id"]), tuple(c["machine_ids"]),
                                     c["availability"], c["cost_per_hour"])
                  for c in candidates_doc["candidates"]]
    return from_candidates(candidates, machine_to_store, _signatures(stores_doc), model_id).to_dict()


def machine_rates(catalogue: dict, machine_ids, *, scenario: str = DEFAULT_SCENARIO, horizon_h: float = 24.0,
                  failure_timeout_s: float = 600.0, price: str = "rho1", rate_scale: float = 1.0):
    """``{machine ID: (ExtractedRates, $/h)}`` from the catalogue under ``scenario``'s planned downtime; ``rate_scale``
    multiplies every machine hazard and the planned-downtime rate (the run's fault-rate scale)."""
    from powder.faults import FaultLibrary
    from powder.faults import catalogue as C
    from powder.faults.convert import planned_as_cause
    from powder.markov_builders.common import extract_rates
    from powder.simulation import NodeReplacementStrategy

    lib = FaultLibrary.load()
    sc = lib.get(scenario, "scenario")
    from powder.faults.emulation import scaled_machine, scaled_planned_causes
    planned = scaled_planned_causes(planned_as_cause(lib, sc, sc.get("level", "central")), rate_scale)
    strategy = NodeReplacementStrategy(failure_timeout=failure_timeout_s)
    by_id = {m["id"]: m for m in catalogue["machines"]}
    out = {}
    for mid in machine_ids:
        if mid not in by_id:
            raise OracleError(f"machine {mid} is not in the catalogue")
        cost = C.machine_price(by_id[mid], price) or 0.0
        cfg = C.node_config(scaled_machine(by_id[mid], rate_scale), horizon_h=horizon_h, planned=planned,
                            system=sc.get("system"),
                            cost_per_hour=cost)
        out[mid] = (extract_rates(cfg, strategy), cost)
    return out


def export_gradients(placements_doc: dict, mapping: dict, stores_doc: dict, model_id: str, *,
                     rates_by_machine: dict, protocol=None, workers: int = 1, backend: str = "auto") -> dict:
    """Version-2 table. ``rates_by_machine``: ``{machine ID: (ExtractedRates, $/h)}`` (see :func:`machine_rates`)."""
    from powder.deploy.pd_gradients import build_gradient_table

    if protocol is None:
        from powder.faults.election_profiles import measured_raft_protocol
        protocol = measured_raft_protocol()
    signatures = _signatures(stores_doc)
    machine_to_store = dict(mapping)
    if len(set(machine_to_store.values())) != len(machine_to_store):
        raise OracleError("two machines map to the same PD store")
    for mid, sid in machine_to_store.items():
        if sid not in signatures:
            raise OracleError(f"machine {mid} maps to PD store {sid}, which is not in the store snapshot")
        if mid not in rates_by_machine:
            raise OracleError(f"no rates for machine {mid}")
    placements = []
    for machines in placements_doc["placements"]:
        try:
            placements.append([machine_to_store[m] for m in machines])
        except KeyError as exc:
            raise OracleError(f"missing PD store mapping for {exc.args[0]}") from exc
    store_rates = {sid: rates_by_machine[mid][0] for mid, sid in machine_to_store.items()}
    store_cost = {sid: rates_by_machine[mid][1] for mid, sid in machine_to_store.items()}
    table = build_gradient_table(placements, store_rates, signatures, store_cost, protocol=protocol,
                                 model_id=model_id, workers=workers, backend=backend)
    return table.to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--candidates", type=Path, help="v1: JSON object with scored candidates")
    kind.add_argument("--placements", type=Path, help='v2: JSON {"placements": [[machine IDs], ...]} (Regions)')
    parser.add_argument("--machine-map", type=Path, required=True, help="JSON: optimizer machine ID -> PD store ID")
    parser.add_argument("--stores", type=Path, required=True, help="PD /pd/api/v1/stores JSON snapshot")
    parser.add_argument("--model-id", required=True, help="immutable score/fault-library version for this run")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, help="v2: machine catalogue (.json or .json.gz)")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO, help="v2: fault-library scenario")
    parser.add_argument("--price", default="rho1", help="v2: catalogue price assignment for the tie-break")
    parser.add_argument("--workers", type=int, default=1, help="v2: parallel (placement, slot) solves")
    args = parser.parse_args()
    mapping = json.loads(args.machine_map.read_text())
    stores = json.loads(args.stores.read_text())
    if args.candidates:
        result = export(json.loads(args.candidates.read_text()), mapping, stores, args.model_id)
    else:
        if args.catalogue is None:
            parser.error("--placements needs --catalogue")
        opener = gzip.open if args.catalogue.suffix == ".gz" else open
        with opener(args.catalogue, "rt") as f:
            catalogue = json.load(f)
        rates = machine_rates(catalogue, mapping, scenario=args.scenario, price=args.price)
        result = export_gradients(json.loads(args.placements.read_text()), mapping, stores, args.model_id,
                                  rates_by_machine=rates, workers=args.workers)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
