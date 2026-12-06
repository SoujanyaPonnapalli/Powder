"""Candidate ILP with unique machine billing, solved by Gurobi (docs/plans/ilp-fleet-sampling.md).

The original count-based model remains the default; its optional ``rsm_cost`` adds a per-RSM running
cost (e.g. replication traffic) of each candidate to the bill, and optional ``gates`` add shared RSMs (one
placement each, e.g. TiDB's schema metadata and system tables) whose unavailability gates every RSM. ``solve_transition_gurobi``
adds a named-shard choice, recurring replication transfer and one-time migration
amortized over an explicit decision horizon. Both models charge a physical machine
once when used, regardless of whether it was part of the previous deployment.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Collection, Literal, Mapping, Sequence

from powder.placement_optimizer import PlacementCandidate, PlacementSolution, SelectedCandidate
from .composed_availability import CandidateTimeline
from .transition_costs import ShardSpec, edge_average_per_gb, migration_cost


@dataclass(frozen=True)
class TransitionProblem:
    """Named-shard workload and old placement for one optimization decision.

    ``traffic_price(src_region, dst_region, same_az)`` uses real traffic pricing;
    ``region_price(src_region, dst_region)`` is directed inter-region transfer.
    Same-region migration is always free, independently of traffic pricing.
    """

    shards: tuple[ShardSpec, ...]
    locations: Mapping[str, tuple[str, str]]
    traffic_price: Callable[[str, str, bool], float]
    region_price: Callable[[str, str], float]
    horizon_h: float
    max_replica_moves: int | None = None


#: What the fleet ILP minimizes per RSM: "sum" = unavailability 1 - a (max mean availability), "product" = -log a
#: (max product of availabilities, i.e. all RSMs up if independent). Set per process, like a solver option.
LOSS = "sum"


def loss(a: float) -> float:
    """Per-RSM loss of availability ``a`` under :data:`LOSS` (the ILP's objective and cap use it)."""
    if LOSS == "sum":
        return 1.0 - a
    if LOSS == "product":
        return -math.log(max(a, 1e-300))
    raise ValueError(f"unknown LOSS {LOSS!r}")


def solve_unique_cost_gurobi(candidates: Sequence[PlacementCandidate], price: dict[str, float], *,
                             capacity: int, num_rsms: int, budget: float | None,
                             warm_start: Sequence[tuple[str, ...]] = (), time_limit: float = 120.0,
                             mip_gap: float = 1e-5, threads: int = 1, seed: int = 0, minimize_cost: bool = False,
                             max_unavailability_ppm: float | None = None,
                             rsm_cost: Sequence[float] | None = None,
                             gates: Sequence[Sequence[PlacementCandidate]] = (),
                             gate_weight: float | None = None,
                             gate_warm_start: Sequence[tuple[str, ...]] = (),
                             gate_uses_capacity: bool = False) -> PlacementSolution:
    """Max summed availability (or, with ``minimize_cost``, min $/h under an unavailability cap) over candidate
    counts; each used machine is billed once. ``rsm_cost[j]`` ($/h, optional) is billed per RSM that uses
    candidate j, so the budget and the cost objective cover machines + running cost (total $/h).

    ``gates[g]`` is the candidate menu of shared gate RSM g (``availability`` = 1 - its gating unavailability,
    e.g. a post-threshold tail): exactly one is chosen per gate, its machines are billed (and, with
    ``gate_uses_capacity``, its replicas take slots like any RSM's; by default not: TiDB's metadata Regions are
    tiny next to a user partition, so they do not use up the per-machine partition capacity), and its unavailability enters the summed unavailability ``gate_weight`` times (default ``num_rsms``: an
    outage of a gate stops all of them; for availabilities near 1, mean RSM availability x prod(gates)
    ~= 1 - mean unavailability - sum gate unavailability). The cap ``max_unavailability_ppm`` covers both.
    ``gate_warm_start``: one placement per gate."""
    import gurobipy as gp

    t0 = time.time()
    if rsm_cost is not None:
        rsm_cost = [float(v) for v in rsm_cost]
        if len(rsm_cost) != len(candidates) or any(not math.isfinite(v) or v < 0 for v in rsm_cost):
            raise ValueError("rsm_cost needs one finite nonnegative $/h per candidate")
    gates = [list(g) for g in gates]
    if any(not g for g in gates):
        raise ValueError("every gate needs at least one candidate")
    weight = float(num_rsms if gate_weight is None else gate_weight)
    used = sorted({m for c in candidates for m in c.machine_ids} | {m for g in gates for c in g for m in c.machine_ids})
    model = gp.Model("fleet_ilp")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = float(time_limit)
    model.Params.MIPGap = float(mip_gap)
    model.Params.Threads = int(threads)
    model.Params.Seed = int(seed)
    x = model.addVars(len(candidates), vtype=gp.GRB.INTEGER, lb=0, ub=num_rsms)
    y = model.addVars(used, vtype=gp.GRB.BINARY)
    model.addConstr(x.sum() == num_rsms)
    by_machine: dict[str, list[int]] = {m: [] for m in used}
    for j, c in enumerate(candidates):
        for m in c.machine_ids:
            by_machine.setdefault(m, []).append(j)
            model.addConstr(x[j] <= capacity * y[m])
    z = {(g, k): model.addVar(vtype=gp.GRB.BINARY) for g, menu in enumerate(gates) for k in range(len(menu))}
    gate_by_machine: dict[str, list[tuple[int, int]]] = {m: [] for m in used}
    for g, menu in enumerate(gates):
        model.addConstr(gp.quicksum(z[g, k] for k in range(len(menu))) == 1)
        for k, c in enumerate(menu):
            for m in c.machine_ids:
                gate_by_machine[m].append((g, k))
                model.addConstr(z[g, k] <= y[m])
    for m in used:
        model.addConstr(gp.quicksum(x[j] for j in by_machine.get(m, ()))
                        + (gp.quicksum(z[gk] for gk in gate_by_machine[m]) if gate_uses_capacity else 0)
                        <= capacity * y[m])
    bill = gp.quicksum(price[m] * y[m] for m in used)
    if rsm_cost is not None:
        bill += gp.quicksum(rsm_cost[j] * x[j] for j in range(len(candidates)) if rsm_cost[j])
    if budget is not None:
        model.addConstr(bill <= budget)
    unavailability = gp.quicksum(loss(c.availability) * 1e6 * x[j] for j, c in enumerate(candidates))
    if gates:
        unavailability += gp.quicksum(weight * loss(gates[g][k].availability) * 1e6 * v for (g, k), v in z.items())
    if minimize_cost:
        if max_unavailability_ppm is None:
            raise ValueError("minimize_cost needs max_unavailability_ppm")
        model.addConstr(unavailability <= max_unavailability_ppm)
        model.setObjective(bill, gp.GRB.MINIMIZE)
    else:
        model.setObjective(unavailability, gp.GRB.MINIMIZE)
    if warm_start:
        index = {c.machine_ids: j for j, c in enumerate(candidates)}
        counts = Counter(tuple(sorted(p)) for p in warm_start)
        if all(p in index for p in counts):
            for j in range(len(candidates)):
                x[j].Start = 0
            for p, n in counts.items():
                x[index[p]].Start = n
            on = {m for p in counts for m in p}
            gate_start = [tuple(sorted(p)) for p in gate_warm_start]
            if gates and len(gate_start) == len(gates):
                for g, menu in enumerate(gates):
                    for k, c in enumerate(menu):
                        z[g, k].Start = 1 if c.machine_ids == gate_start[g] else 0
                on |= {m for p in gate_start for m in p}
            for m in used:
                y[m].Start = 1 if m in on else 0
    model.optimize()
    status = {gp.GRB.OPTIMAL: "optimal", gp.GRB.TIME_LIMIT: "time_limit", gp.GRB.INFEASIBLE: "infeasible"}.get(
        model.Status, str(model.Status))
    if model.SolCount == 0:
        return PlacementSolution(status, "no incumbent", "sum_availability", float("nan"), float("nan"), budget, (),
                                 solver_runtime_seconds=time.time() - t0)
    counts = {j: int(round(x[j].X)) for j in range(len(candidates)) if x[j].X > 0.5}
    selected = tuple(SelectedCandidate(candidates[j], n) for j, n in counts.items())
    gate_selected = tuple(next(menu[k] for k in range(len(menu)) if z[g, k].X > 0.5) for g, menu in enumerate(gates))
    active = {m for it in selected for m in it.candidate.machine_ids} | {m for c in gate_selected for m in c.machine_ids}
    machine_usd_h = sum(price[m] for m in active)
    running_usd_h = sum(rsm_cost[j] * n for j, n in counts.items()) if rsm_cost is not None else None
    return PlacementSolution(status, "", "sum_availability",
                             sum(it.candidate.availability * it.count for it in selected),
                             machine_usd_h + (running_usd_h or 0.0), budget, selected,
                             solver_runtime_seconds=time.time() - t0, mip_gap=model.MIPGap,
                             best_bound=model.ObjBound,
                             machine_cost_per_hour=machine_usd_h if rsm_cost is not None else None,
                             replication_cost_per_hour=running_usd_h, gate_selected=gate_selected)


def local_repair_menus(shards: Sequence[ShardSpec],
                       alternatives: Mapping[str, Sequence[Sequence[str]]]) -> dict[str, set[tuple[str, ...]]]:
    """Menus for a local repair: shards with alternatives may keep their placement or take one of them; every other
    shard is pinned to its current placement (docs/plans/tidb-pd-gradient-repair.md §4)."""
    menus = {}
    for shard in shards:
        if not shard.old_placement:
            raise ValueError(f"shard {shard.shard_id!r} needs its current placement")
        current = tuple(sorted(shard.old_placement))
        menus[shard.shard_id] = {current} | {tuple(sorted(p)) for p in alternatives.get(shard.shard_id, ())}
    unknown = set(alternatives) - set(menus)
    if unknown:
        raise ValueError(f"alternatives for unknown shards {sorted(unknown)}")
    return menus


def solve_transition_gurobi(candidates: Sequence[PlacementCandidate], price: Mapping[str, float], *,
                            capacity: int, budget: float | None, transition: TransitionProblem,
                            warm_start: Sequence[tuple[str, ...]] = (), time_limit: float = 120.0,
                            mip_gap: float = 1e-5, threads: int = 1, seed: int = 0,
                            minimize_cost: bool = False,
                            max_unavailability_ppm: float | None = None,
                            composed: CandidateTimeline | None = None,
                            composed_objective: Literal["single", "full"] = "single",
                            shard_weights: Mapping[str, float] | None = None,
                            min_single_access: float | None = None,
                            min_full_access: float | None = None,
                            shard_menus: Mapping[str, Collection[Sequence[str]]] | None = None,
                            majority_rule: bool = False,
                            data_band_gb: float | None = None,
                            machine_groups: Mapping[str, str] | None = None) -> PlacementSolution:
    """Choose one candidate per named shard under an all-in hourly budget.

    ``shard_menus`` optionally restricts named shards to the listed placements (machine IDs, any order); shards not
    in it may choose any candidate. A one-entry menu pins a shard: it cannot move but still uses machine capacity,
    the budget and its share of the availability objective or floors (see :func:`local_repair_menus`).

    PD agreement (docs/plans/tidb-pd-gradient-live.md §6): ``majority_rule`` drops candidates that put more than
    (RF-1)/2 replicas in one region (``transition.locations[m][0]``). ``data_band_gb`` keeps the data (sum of
    ``partition_gb``) of every *active* machine within ``data_band_gb`` of the least-loaded active machine of its
    ``machine_groups`` group (default: one group), i.e. inside PD's balance tolerance (2 tau, see
    ``powder.deploy.pd_acceptance``), so PD's balance-region has no reason to move the solution.

    With ``composed``, candidate outcomes come from the SAME shared-fault
    trajectory; ``single`` maximizes weighted one-shard access, ``full`` uses
    scenario AND variables for simultaneous access to every shard. These are
    candidate-menu optima, not a claim of a globally optimal fault model.
    Legacy calls without ``composed`` retain the original availability goal.
    """
    import gurobipy as gp

    t0 = time.time()
    shards = transition.shards
    if not shards or len({s.shard_id for s in shards}) != len(shards):
        raise ValueError("shards must be nonempty and have unique IDs")
    if not math.isfinite(transition.horizon_h) or transition.horizon_h <= 0:
        raise ValueError("horizon_h must be positive and finite")
    if not isinstance(capacity, int) or capacity <= 0:
        raise ValueError("capacity must be a positive integer")
    if budget is not None and (not math.isfinite(budget) or budget < 0):
        raise ValueError("budget must be finite and nonnegative")
    if transition.max_replica_moves is not None and (not isinstance(transition.max_replica_moves, int)
                                                      or transition.max_replica_moves < 0):
        raise ValueError("max_replica_moves must be a nonnegative integer")
    has_old = [bool(s.old_placement) for s in shards]
    if any(has_old) and not all(has_old):
        raise ValueError("supply old placements for every shard or none")
    if transition.max_replica_moves is not None and not all(has_old):
        raise ValueError("movement cap requires old placements")
    if composed is None:
        if (composed_objective != "single" or shard_weights is not None
                or min_single_access is not None or min_full_access is not None):
            raise ValueError("composed objectives and floors require a shared CandidateTimeline")
        weights = None
    else:
        if composed_objective not in ("single", "full"):
            raise ValueError("composed_objective must be single or full")
        if set(composed.local_ok) != {s.shard_id for s in shards}:
            raise ValueError("candidate timeline must contain every and only modeled shard")
        weights = ({s.shard_id: 1.0 / len(shards) for s in shards}
                   if shard_weights is None else dict(shard_weights))
        if (set(weights) != set(composed.local_ok)
                or any(not math.isfinite(v) or v < 0 for v in weights.values())
                or not math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9, rel_tol=0)):
            raise ValueError("shard_weights must be nonnegative and sum to one")
        for floor in (min_single_access, min_full_access):
            if floor is not None and (not math.isfinite(floor) or not 0 <= floor <= 1):
                raise ValueError("composed access floors must lie in [0,1]")
        if minimize_cost and min_single_access is None and min_full_access is None:
            raise ValueError("minimize_cost with composed scores requires an access floor")
        if max_unavailability_ppm is not None:
            raise ValueError("use min_single_access or min_full_access with composed scores")
        if len(shards) * len(composed.seconds) > 2_000_000:
            raise ValueError("full scenario model exceeds 2,000,000 shard-interval rows; reduce the menu")
    used = sorted({m for c in candidates for m in c.machine_ids})
    if any(m not in price or not math.isfinite(price[m]) or price[m] < 0 for m in used):
        raise ValueError("all candidate machines need finite nonnegative prices")
    if len({c.machine_ids for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate placements")
    menus = None
    if shard_menus is not None:
        known = {tuple(sorted(c.machine_ids)) for c in candidates}
        shard_ids = {s.shard_id for s in shards}
        menus = {}
        for shard_id, menu in shard_menus.items():
            if shard_id not in shard_ids:
                raise ValueError(f"shard_menus names unknown shard {shard_id!r}")
            keys = {tuple(sorted(p)) for p in menu}
            if not keys:
                raise ValueError(f"shard_menus[{shard_id!r}] is empty")
            if not keys <= known:
                raise ValueError(f"shard_menus[{shard_id!r}] lists a placement that is not a candidate")
            menus[shard_id] = keys
    for c in candidates:
        if not c.machine_ids or len(set(c.machine_ids)) != len(c.machine_ids):
            raise ValueError("candidate placements must have distinct machines")
        if not math.isfinite(c.availability) or not 0 <= c.availability <= 1:
            raise ValueError("candidate availability must lie in [0,1]")
    # Precompute only once per placement. Region-pair prices are directional;
    # same-AZ and inter-AZ traffic use the caller's original transfer policy.
    edge = [edge_average_per_gb(c.machine_ids, transition.locations, transition.traffic_price)
            for c in candidates]
    arcs: dict[tuple[int, int], tuple[float, int, int, float, float]] = {}
    for i, shard in enumerate(shards):
        if not math.isfinite(shard.write_gb_per_s) or shard.write_gb_per_s < 0 or not math.isfinite(
                shard.partition_gb) or shard.partition_gb < 0:
            raise ValueError("shard sizes and write rates must be finite and nonnegative")
        for j, c in enumerate(candidates):
            if composed is not None and c.machine_ids not in composed.local_ok[shard.shard_id]:
                continue  # candidate not evaluated for this shard on the shared trace
            if menus is not None and shard.shard_id in menus and tuple(sorted(c.machine_ids)) not in menus[shard.shard_id]:
                continue  # restricted (e.g. pinned) shard
            if majority_rule and len(c.machine_ids) >= 3:
                per_region = Counter(transition.locations[m][0] for m in c.machine_ids)
                if max(per_region.values()) > (len(c.machine_ids) - 1) // 2:
                    continue  # one region outage would take quorum
            moved = migration_cost(shard.old_placement, c.machine_ids, shard.partition_gb,
                                   transition.locations, transition.region_price) if has_old[i] else None
            additions = moved.replica_additions if moved else 0
            if transition.max_replica_moves is not None and additions > transition.max_replica_moves:
                continue
            traffic = 3600 * shard.write_gb_per_s * (len(c.machine_ids) - 1) * edge[j]
            if not math.isfinite(traffic):
                raise ValueError("replication hourly cost must be finite")
            arcs[i, j] = (traffic, additions, moved.replica_removals if moved else 0,
                          moved.gb_moved if moved else 0.0, moved.migration_usd if moved else 0.0)
    model = gp.Model("transition_fleet_ilp")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = float(time_limit)
    model.Params.MIPGap = float(mip_gap)
    model.Params.Threads = int(threads)
    model.Params.Seed = int(seed)
    x = model.addVars(arcs, vtype=gp.GRB.BINARY)
    y = model.addVars(used, vtype=gp.GRB.BINARY)
    for i in range(len(shards)):
        model.addConstr(gp.quicksum(x[i, j] for j in range(len(candidates)) if (i, j) in arcs) == 1)
    by_machine: dict[str, list[tuple[int, int]]] = {m: [] for m in used}
    for i, j in arcs:
        for m in candidates[j].machine_ids:
            by_machine[m].append((i, j))
    for m, members in by_machine.items():
        use = gp.quicksum(x[i, j] for i, j in members)
        model.addConstr(use <= capacity * y[m])
        model.addConstr(y[m] <= use)  # no phantom billed activations in the reported solution
    if data_band_gb is not None:
        if not math.isfinite(data_band_gb) or data_band_gb < 0:
            raise ValueError("data_band_gb must be finite and nonnegative")
        big_m = sum(s.partition_gb for s in shards) or 1.0
        groups = sorted({(machine_groups or {}).get(m, "") for m in used})
        floor = model.addVars(groups, lb=0.0, name="group_min_load")
        for m, members in by_machine.items():
            load = gp.quicksum(shards[i].partition_gb * x[i, j] for i, j in members)
            g = (machine_groups or {}).get(m, "")
            model.addConstr(load <= floor[g] + data_band_gb)
            model.addConstr(load >= floor[g] - big_m * (1 - y[m]))
    machine_rate = gp.quicksum(price[m] * y[m] for m in used)
    traffic_rate = gp.quicksum(vals[0] * x[i, j] for (i, j), vals in arcs.items())
    migration = gp.quicksum(vals[4] * x[i, j] for (i, j), vals in arcs.items())
    effective_rate = machine_rate + traffic_rate + migration / transition.horizon_h
    if budget is not None:
        model.addConstr(effective_rate <= budget)
    if transition.max_replica_moves is not None:
        model.addConstr(gp.quicksum(vals[1] * x[i, j] for (i, j), vals in arcs.items())
                        <= transition.max_replica_moves)
    if composed is None:
        unavailability = gp.quicksum((1 - candidates[j].availability) * 1e6 * x[i, j] for i, j in arcs)
        if minimize_cost:
            if max_unavailability_ppm is None:
                raise ValueError("minimize_cost needs max_unavailability_ppm")
            model.addConstr(unavailability <= max_unavailability_ppm)
            model.setObjective(effective_rate, gp.GRB.MINIMIZE)
        else:
            model.setObjective(unavailability, gp.GRB.MINIMIZE)
    else:
        single_success = gp.quicksum(
            weights[shards[i].shard_id] * composed.candidate_access(shards[i].shard_id, candidates[j].machine_ids)
            * x[i, j] for i, j in arcs)
        full_success = None
        if composed_objective == "full" or min_full_access is not None:
            z = model.addVars(len(composed.seconds), vtype=gp.GRB.BINARY, name="all_shards_work")
            for k, global_ok in enumerate(composed.global_ok):
                model.addConstr(z[k] <= int(global_ok))
                if global_ok:
                    for i, shard in enumerate(shards):
                        model.addConstr(z[k] <= gp.quicksum(
                            int(composed.local_ok[shard.shard_id][candidates[j].machine_ids][k]) * x[i, j]
                            for j in range(len(candidates)) if (i, j) in arcs))
            full_success = gp.quicksum(
                composed.seconds[k] / composed.horizon_seconds * z[k]
                for k in range(len(composed.seconds)))
        if min_single_access is not None:
            model.addConstr(single_success >= min_single_access)
        if min_full_access is not None:
            model.addConstr(full_success >= min_full_access)
        if minimize_cost:
            model.setObjective(effective_rate, gp.GRB.MINIMIZE)
        elif composed_objective == "single":
            model.setObjective((1 - single_success) * 1e6, gp.GRB.MINIMIZE)
        else:
            model.setObjective((1 - full_success) * 1e6, gp.GRB.MINIMIZE)
    if len(warm_start) == len(shards):
        index = {c.machine_ids: j for j, c in enumerate(candidates)}
        pairs = [(i, index.get(tuple(sorted(p)))) for i, p in enumerate(warm_start)]
        if all(j is not None and (i, j) in arcs for i, j in pairs):
            chosen = {(i, j) for i, j in pairs}
            on = {m for _, j in chosen for m in candidates[j].machine_ids}
            for ij in arcs:
                x[ij].Start = int(ij in chosen)
            for m in used:
                y[m].Start = int(m in on)
    model.optimize()
    status = {gp.GRB.OPTIMAL: "optimal", gp.GRB.TIME_LIMIT: "time_limit", gp.GRB.INFEASIBLE: "infeasible"}.get(
        model.Status, str(model.Status))
    if not model.SolCount:
        return PlacementSolution(status, "no incumbent", "sum_availability", float("nan"), float("nan"), budget, (),
                                 solver_runtime_seconds=time.time() - t0, horizon_h=transition.horizon_h,
                                 composed_objective=composed_objective if composed is not None else None)
    picks = [(i, j) for i, j in arcs if x[i, j].X > 0.5]
    picks.sort()
    counts = Counter(j for _, j in picks)
    selected = tuple(SelectedCandidate(c, counts[j]) for j, c in enumerate(candidates) if counts[j])
    active = {m for _, j in picks for m in candidates[j].machine_ids}
    machine_usd_h = sum(price[m] for m in active)
    traffic_usd_h = sum(arcs[i, j][0] for i, j in picks)
    migration_usd = sum(arcs[i, j][4] for i, j in picks)
    composed_result = (composed.compose({shards[i].shard_id: candidates[j].machine_ids for i, j in picks},
                                        weights) if composed is not None else None)
    quality = (sum(candidates[j].availability for _, j in picks) if composed_result is None else
               (composed_result.single_access if composed_objective == "single" else composed_result.full_access))
    return PlacementSolution(status, "", "sum_availability",
                             quality,
                             machine_usd_h + traffic_usd_h + migration_usd / transition.horizon_h,
                             budget, selected, solver_runtime_seconds=time.time() - t0,
                             mip_gap=model.MIPGap, best_bound=model.ObjBound,
                             shard_placements=tuple((shards[i].shard_id, candidates[j].machine_ids) for i, j in picks),
                             machine_cost_per_hour=machine_usd_h,
                             replication_cost_per_hour=traffic_usd_h,
                             migration_usd=migration_usd,
                             gb_moved=sum(arcs[i, j][3] for i, j in picks),
                             replica_moves=sum(arcs[i, j][1] for i, j in picks),
                             replica_removals=sum(arcs[i, j][2] for i, j in picks),
                             horizon_h=transition.horizon_h,
                             composed_objective=composed_objective if composed_result is not None else None,
                             single_access_availability=(composed_result.single_access if composed_result else None),
                             full_access_availability=(composed_result.full_access if composed_result else None),
                             global_access_availability=(composed_result.global_access if composed_result else None),
                             per_shard_access=(composed_result.per_shard if composed_result else None))
