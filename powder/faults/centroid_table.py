"""Lazily memoized MC availability of centroid placements (docs/plans/ilp-fleet-sampling.md step 6).

Key = (sorted cluster ids, replicas-per-region pattern). Each member is its cluster's medoid machine,
moved to a canonical region/AZ slot of the pattern, so region/AZ outages act as on a real placement of
that shape. Every entry uses the same seed (common random numbers): neighbouring entries see the same
fault luck and compare with much less noise than their absolute error. Only ranks placements; the ILP
sees exact MC of the real machines.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .mc_scoring import node_config_batch_sampler


class CentroidTable:
    def __init__(self, medoid_configs: Sequence, labels: dict[str, int], regions: Sequence[str],
                 region_of: dict[str, str], protocol, strategy, *, horizon_s: float, network=None,
                 runs: int = 10_000, seed: int = 12345, cache_path: Path | None = None):
        self.medoids = list(medoid_configs)
        self.labels = labels
        self.regions = list(regions)
        self.region_of = region_of
        self.protocol, self.strategy = protocol, strategy
        self.horizon_s, self.network = horizon_s, network
        self.runs, self.seed = runs, seed
        # A size-dependent (measured) election law must not reuse scores cached under another law:
        # keep its entries in a per-law subdirectory (load_cache's sibling glob is not recursive).
        tag = getattr(protocol, "cache_tag", "")
        if cache_path and tag:
            cache_path = Path(cache_path).parent / tag / Path(cache_path).name
        self.cache_path = cache_path
        self.memo: dict[str, float] = load_cache(cache_path) if cache_path else {}
        self.computed = 0
        self.touched: set[str] = set()   # keys this run used (cached or not): its cold-start table work

    @staticmethod
    def key(cluster_ids: Sequence[int], pattern: Sequence[int]) -> str:
        return f"{','.join(map(str, sorted(cluster_ids)))}|{','.join(map(str, pattern))}"

    def pattern_of(self, ids: Sequence[str]) -> tuple[int, ...]:
        return tuple(sorted(Counter(self.region_of[m] for m in ids).values(), reverse=True))

    def availability(self, cluster_ids: Sequence[int], pattern: Sequence[int]) -> float:
        k = self.key(cluster_ids, pattern)
        self.touched.add(k)
        if k not in self.memo:
            cids = sorted(cluster_ids)
            cfgs, i = [], 0
            for g, n in zip(self.regions, pattern):
                for z in range(n):
                    cfgs.append(replace(self.medoids[cids[i]], region=g, az=f"{g}:az{z + 1}"))
                    i += 1
            sampler = node_config_batch_sampler(cfgs, self.protocol, self.strategy,
                                                horizon_s=self.horizon_s, network=self.network)
            self.memo[k] = sampler(self.runs, self.seed).mean
            self.computed += 1
        return self.memo[k]

    def score(self, ids: Sequence[str]) -> float:
        """Estimated availability of a placement of real machines."""
        return self.availability([self.labels[m] for m in ids], self.pattern_of(ids))

    def save(self) -> None:
        if self.cache_path:
            save_cache(self.cache_path, self.memo)


def load_cache(path: Path) -> dict:
    """``path`` plus older variants ``<stem>-*.json`` next to it (e.g. per-price files of the same scale)."""
    memo: dict = {}
    for f in sorted(path.parent.glob(f"{path.stem}-*.json")) + [path]:
        if f.exists():
            memo.update(json.loads(f.read_text()))
    return memo


def save_cache(path: Path, memo: dict) -> None:
    """Merge into what is on disk and replace atomically (processes may share one cache file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update(memo)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(merged, sort_keys=True))
    os.replace(tmp, path)
