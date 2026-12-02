"""Would PD (in Powder mode) accept a placement as is? (docs/plans/tidb-pd-gradient-live.md §1, §6)

Two rules, mirrored from the patched PD v8.5.8:

* **Majority rule** (Powder): no AWS region holds more than (RF-1)/2 of a Region's voters.
* **Balance** (PD's ``shouldBalance`` with region score v2, ``pkg/core/store.go`` ``regionScoreV2`` and
  ``pkg/schedule/schedulers/utils.go``): PD moves a Region between two stores that can exchange its peer when the
  source's score exceeds the target's by more than ``2 * tau``, tau = max(1, 0.005 x largest store Region count)
  average Region sizes. With ample free space the score is about the data on the store.

Stores exchange peers only inside a placement-rule group (user data vs system data); the band is checked per group.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

ADJUST_RATIO = 0.005          # utils.go adjustRatio
MIN_TOLERANT_SIZE_RATIO = 1.0  # utils.go minTolerantSizeRatio


def majority_ok(placement: Sequence[str], region_of: Mapping[str, str]) -> bool:
    n = len(placement)
    if n < 3:
        return True
    return max(Counter(region_of[m] for m in placement).values()) <= (n - 1) // 2


def tolerance(max_store_region_count: int, avg_region_size: float, tolerant_size_ratio: float = 0.0) -> float:
    """tau in the units of ``avg_region_size`` (PD default ``tolerant-size-ratio`` 0 = automatic)."""
    ratio = tolerant_size_ratio or max(MIN_TOLERANT_SIZE_RATIO, ADJUST_RATIO * max_store_region_count)
    return ratio * avg_region_size


def region_score_v2(region_size_gib: float, capacity_gib: float, available_gib: float, used_gib: float,
                    low_space_ratio: float = 0.8) -> float:
    """PD's ``regionScoreV2`` (delta = 0)."""
    K, M, B = 1.0, 256.0, 1e10
    F = max(50.0, capacity_gib * (1 - low_space_ratio))
    A, C, R = available_gib, capacity_gib, region_size_gib
    if A >= C or C < 1:
        return R
    if A > F:
        return (K + M * (math.log(C) - math.log(A - F + 1)) / (C - A + F - 1)) * R
    return (K + M * math.log(C) / C) * R + B * (F - A) / F


@dataclass
class AcceptanceReport:
    majority_violations: list[str] = field(default_factory=list)
    balance_violations: list[tuple[str, str, str, float]] = field(default_factory=list)  # group, high, low, gap
    tolerance: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.majority_violations and not self.balance_violations


def check(placements: Mapping[str, Sequence[str]], region_of: Mapping[str, str], *,
          sizes: Mapping[str, float] | None = None, group_of: Mapping[str, str] | None = None,
          stores: Iterable[str] | None = None, avg_region_size: float | None = None,
          regions_per_shard: Mapping[str, int] | None = None, score: Mapping[str, float] | None = None
          ) -> AcceptanceReport:
    """Check named placements (shard -> machines). ``sizes`` (shard -> data, default 1) and ``regions_per_shard``
    (TiKV Regions per shard, default 1) give each store's data and Region count; ``stores`` lists every deployed store
    (default: those used), since an empty deployed store is a balance target too. ``score`` overrides the per-store
    score (e.g. from :func:`region_score_v2` with real disk usage)."""
    report = AcceptanceReport()
    for shard, p in sorted(placements.items()):
        if not majority_ok(p, region_of):
            report.majority_violations.append(shard)
    sizes = sizes or {}
    rps = regions_per_shard or {}
    load: dict[str, float] = {m: 0.0 for m in (stores or ())}
    count: dict[str, int] = {m: 0 for m in (stores or ())}
    total_size = total_regions = 0.0
    for shard, p in placements.items():
        size, n = float(sizes.get(shard, 1.0)), int(rps.get(shard, 1))
        total_size += size * len(p)
        total_regions += n * len(p)
        for m in p:
            load[m] = load.get(m, 0.0) + size
            count[m] = count.get(m, 0) + n
    if score is not None:
        load = {m: score.get(m, load.get(m, 0.0)) for m in set(load) | set(score)}
    if not load:
        return report
    avg = avg_region_size if avg_region_size is not None else (total_size / total_regions if total_regions else 1.0)
    report.tolerance = tolerance(max(count.values()) if count else 0, avg)
    groups: dict[str, list[str]] = {}
    for m in load:
        groups.setdefault((group_of or {}).get(m, "user"), []).append(m)
    for g, members in sorted(groups.items()):
        hi = max(members, key=lambda m: (load[m], m))
        lo = min(members, key=lambda m: (load[m], m))
        gap = load[hi] - load[lo]
        if gap > 2 * report.tolerance:
            report.balance_violations.append((g, hi, lo, gap))
    return report
