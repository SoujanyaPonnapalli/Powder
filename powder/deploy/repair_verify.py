"""After a PD repair: re-certify affected Regions with Monte Carlo, check the fleet targets, repair the plan locally.

Plan: ``docs/plans/tidb-pd-gradient-repair.md`` §4. Regions are ILP *shards* named by ``shard_id`` and placed on
physical machine IDs (the optimizer's namespace; map to PD store IDs only when emitting operators).

1. :func:`affected_shards` - Regions whose placement changed in this repair wave (or still waiting for repair).
2. :class:`Certifier` - MC certification per distinct placement (``powder.faults.mc_scoring``), cached. Affected
   Regions use the lower confidence bound.
3. :func:`check_fleet` - the fleet targets hold iff ``solve_transition_gurobi`` with *every* Region pinned to its
   current placement is feasible: capacity, all-in budget and the availability target use the solver's own definitions.
4. :func:`local_search` - one-peer then two-peer moves of affected Regions, MC-certified until the time budget runs out.
5. :func:`repair_plan` - the restricted ILP over all scored alternatives (unaffected Regions pinned); escalate to the
   caller's global solve if it is infeasible.

Nothing here talks to PD. :func:`pd_move_commands` turns a decision into ``pd-ctl`` commands for a human or a separately
approved executor.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Callable, Iterable, Literal, Mapping, Sequence

from powder.faults.gurobi_ilp import TransitionProblem, local_repair_menus, solve_transition_gurobi
from powder.faults.mc_scoring import BatchSummary, MCDecision, MCScoringConfig, certify_availability
from powder.faults.transition_costs import ShardSpec
from powder.placement_optimizer import PlacementCandidate

Placement = tuple[str, ...]


def _key(placement: Iterable[str]) -> Placement:
    p = tuple(sorted(placement))
    if not p or len(set(p)) != len(p):
        raise ValueError("a placement needs distinct machine IDs")
    return p


def affected_shards(before: Mapping[str, Sequence[str]], after: Mapping[str, Sequence[str]],
                    waiting: Iterable[str] = ()) -> set[str]:
    """Shards whose machine set changed, plus shards still waiting for repair. Both maps must name the same shards."""
    if set(before) != set(after):
        raise ValueError("before and after must name the same shards (splits/merges are not repairs)")
    waiting = set(waiting)
    if not waiting <= set(after):
        raise ValueError("waiting names an unknown shard")
    return {s for s in after if _key(before[s]) != _key(after[s])} | waiting


@dataclass(frozen=True)
class Certified:
    """Certification of one placement. ``availability`` is the value used in fleet checks (the lower bound)."""

    placement: Placement
    decision: MCDecision

    @property
    def availability(self) -> float:
        return self.decision.ci_low


class Certifier:
    """Caches MC certification per placement. ``sampler_for(placement)`` returns ``sample(count, seed) ->
    BatchSummary`` (e.g. :func:`powder.faults.mc_scoring.catalogue_batch_sampler`). Every placement uses the same
    ``base_seed``, so alternatives of one Region are compared on common random numbers."""

    def __init__(self, sampler_for: Callable[[Placement], Callable[[int, int], BatchSummary]],
                 config: MCScoringConfig, *, base_seed: int = 0):
        self.sampler_for, self.config, self.base_seed = sampler_for, config, base_seed
        self.cache: dict[Placement, Certified] = {}

    def certify(self, placement: Iterable[str]) -> Certified:
        key = _key(placement)
        if key not in self.cache:
            decision = certify_availability(self.sampler_for(key), self.config, base_seed=self.base_seed)
            self.cache[key] = Certified(key, decision)
        return self.cache[key]


@dataclass(frozen=True)
class FleetTargets:
    """The constraints the active placement was solved with (``solve_transition_gurobi``)."""

    capacity: int
    budget: float | None
    max_unavailability_ppm: float | None = None
    min_single_access: float | None = None
    min_full_access: float | None = None
    shard_weights: Mapping[str, float] | None = None

    @property
    def composed(self) -> bool:
        return self.min_single_access is not None or self.min_full_access is not None


@dataclass(frozen=True)
class FleetState:
    """Current Regions and the machine/transfer pricing used by the transition ILP."""

    shards: tuple[ShardSpec, ...]          # old_placement = the *current* placement of each Region
    price: Mapping[str, float]
    locations: Mapping[str, tuple[str, str]]
    traffic_price: Callable[[str, str, bool], float]
    region_price: Callable[[str, str], float]
    horizon_h: float

    def current(self) -> dict[str, Placement]:
        return {s.shard_id: _key(s.old_placement) for s in self.shards}

    def with_current(self, placements: Mapping[str, Sequence[str]]) -> FleetState:
        return replace(self, shards=tuple(replace(s, old_placement=tuple(placements.get(s.shard_id, s.old_placement)))
                                          for s in self.shards))


#: ``timeline_for(menus) -> CandidateTimeline`` for composed targets: replays the *stored* shared fault trajectory
#: (same toggles/seeds as the original solve) for exactly these per-shard menus (e.g. via mc_backend.run_joint_replay).
TimelineProvider = Callable[[Mapping[str, set[Placement]]], object]


def joint_timeline_provider(stored_job: Mapping, replay: Callable[[dict], dict] | None = None) -> TimelineProvider:
    """Timeline provider over a *stored* joint-replay job (``powder.mc_jobs.build_joint_job``): its hosts and events,
    i.e. the shared fault trajectory, are reused unchanged; only the per-shard candidate menus are replaced. Every
    machine in a menu must be a host of the stored job. ``replay`` defaults to ``mc_backend.run_joint_replay``.
    The Rust joint replay is the no-repair pilot model (see ``powder/faults/joint_trace.py``)."""
    from powder.mc_backend import joint_candidate_timeline, run_joint_replay

    replay = replay or run_joint_replay

    def timeline_for(menus: Mapping[str, set[Placement]]):
        job = json.loads(json.dumps(stored_job))
        unknown = {m for menu in menus.values() for p in menu for m in p} - set(job["hosts"])
        if unknown:
            raise ValueError(f"menus use machines outside the stored trajectory: {sorted(unknown)}")
        job["shards"] = {shard: [list(p) for p in sorted(menu)] for shard, menu in menus.items()}
        job["selected"] = {shard: 0 for shard in menus}
        return joint_candidate_timeline(replay(job))

    return timeline_for


def _solve(state: FleetState, targets: FleetTargets, menus: Mapping[str, set[Placement]],
           availability: Mapping[Placement, float], *, timeline_for: TimelineProvider | None, time_limit: float,
           max_moves: int | None = None):
    candidates = [PlacementCandidate("|".join(p), p, availability[p], 0.0)
                  for p in sorted({p for menu in menus.values() for p in menu})]
    problem = TransitionProblem(state.shards, state.locations, state.traffic_price, state.region_price,
                                state.horizon_h, max_moves)
    kwargs = dict(capacity=targets.capacity, budget=targets.budget, transition=problem, shard_menus=menus,
                  time_limit=time_limit)
    if targets.composed:
        if timeline_for is None:
            raise ValueError("composed fleet targets need a timeline provider over the stored fault trajectory")
        return solve_transition_gurobi(candidates, state.price, composed=timeline_for(menus),
                                       min_single_access=targets.min_single_access,
                                       min_full_access=targets.min_full_access, shard_weights=targets.shard_weights,
                                       minimize_cost=True, **kwargs)
    if targets.max_unavailability_ppm is not None:
        return solve_transition_gurobi(candidates, state.price, minimize_cost=True,
                                       max_unavailability_ppm=targets.max_unavailability_ppm, **kwargs)
    return solve_transition_gurobi(candidates, state.price, **kwargs)


@dataclass(frozen=True)
class FleetCheck:
    ok: bool
    status: str
    certified: dict[str, Certified]          # affected shards only
    availability: dict[Placement, float]      # value used for every current placement


def check_fleet(state: FleetState, targets: FleetTargets, affected: Iterable[str], certifier: Certifier,
                stored_availability: Mapping[Placement, float], *, timeline_for: TimelineProvider | None = None,
                time_limit: float = 60.0) -> FleetCheck:
    """Re-certify affected Regions; unaffected Regions keep ``stored_availability`` (their last certified values)."""
    current = state.current()
    affected = set(affected)
    if not affected <= set(current):
        raise ValueError("affected names an unknown shard")
    certified = {s: certifier.certify(current[s]) for s in sorted(affected)}
    availability = {}
    for shard, p in current.items():
        if shard in affected:
            availability[p] = certified[shard].availability
        elif p in stored_availability:
            availability.setdefault(p, stored_availability[p])
        else:
            raise ValueError(f"no stored availability for unaffected shard {shard!r}")
    menus = {shard: {p} for shard, p in current.items()}
    result = _solve(state, targets, menus, availability, timeline_for=timeline_for, time_limit=time_limit)
    return FleetCheck(bool(result.selected), result.status, certified, availability)


def single_moves(placement: Placement, eligible: Callable[[str, Placement], Iterable[str]]) -> list[Placement]:
    """Replace one machine m by each machine ``eligible(m, placement)`` returns (same failure domain as m)."""
    out = []
    for m in placement:
        for e in eligible(m, placement):
            if e in placement:
                raise ValueError("eligible() returned a machine already in the placement")
            out.append(_key([x for x in placement if x != m] + [e]))
    return list(dict.fromkeys(out))


def double_moves(placement: Placement, eligible: Callable[[str, Placement], Iterable[str]]) -> list[Placement]:
    out = []
    for a, b in combinations(placement, 2):
        rest = [x for x in placement if x not in (a, b)]
        for ea in eligible(a, placement):
            for eb in eligible(b, placement):
                if ea != eb:
                    out.append(_key(rest + [ea, eb]))
    return list(dict.fromkeys(out))


@dataclass
class SearchResult:
    alternatives: dict[str, list[Certified]] = field(default_factory=dict)
    evaluated: int = 0
    exhausted: bool = True       # False when the time budget stopped the search early
    seconds: float = 0.0


def local_search(state: FleetState, affected: Iterable[str], certifier: Certifier,
                 eligible: Callable[[str, Placement], Iterable[str]], *, budget_s: float = 120.0,
                 max_moves: int = 2, priority: Callable[[Placement], float] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> SearchResult:
    """Certify one-peer (then, if ``max_moves`` >= 2, two-peer) alternatives of each affected Region until
    ``budget_s`` elapses. ``priority`` (lower first, e.g. a gradient-table score) orders alternatives within a round."""
    if budget_s <= 0 or max_moves not in (1, 2):
        raise ValueError("budget_s must be positive and max_moves 1 or 2")
    current = state.current()
    started = clock()
    result = SearchResult()
    rounds = [single_moves] + ([double_moves] if max_moves == 2 else [])
    for generate in rounds:
        for shard in sorted(affected):
            alts = generate(current[shard], eligible)
            if priority is not None:
                alts.sort(key=priority)
            for alt in alts:
                if clock() - started >= budget_s:
                    result.exhausted = False
                    result.seconds = clock() - started
                    return result
                result.alternatives.setdefault(shard, []).append(certifier.certify(alt))
                result.evaluated += 1
    result.seconds = clock() - started
    return result


@dataclass(frozen=True)
class RepairDecision:
    status: Literal["ok", "local_fix", "escalate"]
    moves: dict[str, tuple[Placement, Placement]]   # shard -> (current, new)
    check: FleetCheck
    search: SearchResult | None = None
    ilp_status: str | None = None
    global_result: object | None = None


def repair_plan(state: FleetState, targets: FleetTargets, affected: Iterable[str], certifier: Certifier,
                stored_availability: Mapping[Placement, float], eligible: Callable[[str, Placement], Iterable[str]],
                *, local_search_budget_s: float = 120.0, max_moves: int = 2,
                priority: Callable[[Placement], float] | None = None, timeline_for: TimelineProvider | None = None,
                global_solve: Callable[[FleetState], object] | None = None, ilp_time_limit: float = 60.0,
                clock: Callable[[], float] = time.monotonic) -> RepairDecision:
    """Plan §4 steps 1-5. Returns ``ok`` (targets hold), ``local_fix`` (moves for affected Regions only) or
    ``escalate`` (restricted ILP infeasible; ``global_result`` is ``global_solve(state)`` when given)."""
    affected = set(affected)
    check = check_fleet(state, targets, affected, certifier, stored_availability, timeline_for=timeline_for,
                        time_limit=ilp_time_limit)
    if check.ok:
        return RepairDecision("ok", {}, check)
    search = local_search(state, affected, certifier, eligible, budget_s=local_search_budget_s,
                          max_moves=max_moves, priority=priority, clock=clock)
    availability = dict(check.availability)
    for certs in search.alternatives.values():
        for c in certs:
            availability.setdefault(c.placement, c.availability)
    alternatives = {s: [c.placement for c in certs] for s, certs in search.alternatives.items()}
    menus = local_repair_menus(state.shards, alternatives)
    # Fewest replica moves first: same-region moves cost nothing in the transition model, so without this the ILP
    # returns an arbitrary feasible set of free moves (seen live: 21 moves where one sufficed, then balance-region
    # moved them back). Each solve is tiny; stop at the first feasible move budget.
    result = None
    most = sum(len(state.current()[s]) for s in alternatives) if alternatives else 0
    for budget in range(1, most + 1):
        result = _solve(state, targets, menus, availability, timeline_for=timeline_for, time_limit=ilp_time_limit,
                        max_moves=budget)
        if result.selected:
            break
    if result is None:
        result = _solve(state, targets, menus, availability, timeline_for=timeline_for, time_limit=ilp_time_limit)
    if result.selected:
        current = state.current()
        chosen = {s: _key(p) for s, p in result.shard_placements}
        moves = {s: (current[s], p) for s, p in chosen.items() if p != current[s]}
        if set(moves) - affected:
            raise AssertionError("restricted ILP moved an unaffected Region")
        return RepairDecision("local_fix", moves, check, search, result.status)
    return RepairDecision("escalate", {}, check, search, result.status,
                          global_solve(state) if global_solve is not None else None)


def pd_move_commands(decision: RepairDecision, region_ids: Mapping[str, int], machine_to_store: Mapping[str, int],
                     locations: Mapping[str, tuple[str, str]], pd_url: str = "http://127.0.0.1:2379") -> list[str]:
    """``pd-ctl operator add transfer-peer`` commands for a local fix; a two-peer move becomes two commands, each
    pairing a leaving and a joining machine of the same region so every step keeps the Region's isolation.
    Not executed here: PD runs them as ordinary operators (learner, catch-up, promote, remove)."""
    commands = []
    for shard, (old, new) in sorted(decision.moves.items()):
        leaving = sorted(set(old) - set(new))
        joining = sorted(set(new) - set(old))
        for src in leaving:
            match = next((d for d in joining if locations[d][0] == locations[src][0]), None)
            if match is None:
                raise ValueError(f"no same-region destination for {src} in {shard}")
            joining.remove(match)
            commands.append(f"pd-ctl -u {pd_url} operator add transfer-peer {region_ids[shard]} "
                            f"{machine_to_store[src]} {machine_to_store[match]}")
    return commands
