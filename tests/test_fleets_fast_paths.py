"""fleets.pack_pass and fleets.balanced_mix (2026-12-05 speedups) return exactly what the originals did."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

import pytest

from powder.faults import fleets as F
from powder.faults.fleets import MachineFeatures, _improve, region_patterns


def reference_pack_pass(fleet, r, count, capacity, u, rng, *, score=None, noise=0.0, near=0.0):
    """The pre-2026-12-05 implementation (recomputes free slots from scratch per placement)."""
    slots = {f.machine_id: capacity for f in fleet}
    by_az = defaultdict(list)
    region_of = {}
    for f in fleet:
        by_az[f.az].append(f)
        region_of[f.az] = f.region
    pats = region_patterns(r)
    out = []
    for _ in range(count):
        free_az = {az: sum(slots[f.machine_id] for f in ms) for az, ms in by_az.items()}
        free_region = Counter()
        for az, s in free_az.items():
            if s:
                free_region[region_of[az]] += 1
        order = sorted(free_region, key=lambda g: -(free_region[g] + noise * rng.random()))
        pat = pats[rng.randrange(len(pats))] if noise else pats[0]
        if len(order) < len(pat) or any(free_region[g] < n for g, n in zip(order, pat)):
            ok = [p for p in pats if len(order) >= len(p) and all(free_region[g] >= n for g, n in zip(order, p))]
            if not ok:
                break
            pat = ok[rng.randrange(len(ok))] if noise else ok[0]
        chosen = []
        for g, n in zip(order, pat):
            azs = sorted((az for az in by_az if region_of[az] == g and free_az[az]),
                         key=lambda az: -(free_az[az] * (1 + noise * rng.random())))
            for az in azs[:n]:
                ms = [f for f in by_az[az] if slots[f.machine_id]]
                lo = min(u[f.machine_id] for f in ms)
                pool = [f for f in ms if u[f.machine_id] <= lo * (1 + near) + 1e-30]
                chosen.append(pool[rng.randrange(len(pool))] if near else min(pool, key=lambda f: u[f.machine_id]))
        ids = tuple(sorted(f.machine_id for f in chosen))
        if score is not None:
            ids = _improve(ids, by_az, slots, {f.machine_id: f for f in fleet}, score)
        for mid in ids:
            slots[mid] -= 1
        out.append(ids)
    return out


def fleet(seed: int, n: int, ties: bool):
    rng = random.Random(seed)
    regions = ["us-east-1", "us-east-2", "us-west-1", "us-west-2"][: rng.choice([2, 3, 4, 4])]
    ms, u = [], {}
    for i in range(n):
        g = rng.choice(regions)
        mid = f"m{i}"
        ms.append(MachineFeatures(mid, g, f"{g}{rng.choice('abc')}", 1.0, 1e-4, 1e-5, 60.0))
        u[mid] = rng.choice([1e-5, 2e-5, 3e-5]) if ties else rng.uniform(1e-6, 1e-4)
    return ms, u


@pytest.mark.parametrize("seed", range(40))
def test_same_as_reference(seed):
    ms, u = fleet(seed, n=3 + seed % 25, ties=seed % 2 == 0)
    cap = 1 + seed % 6
    for r in (3, 5, 7):
        for noise, near in ((0.0, 0.0), (0.5, 0.1), (0.5, 0.0), (0.0, 0.3)):
            count = len(ms) * cap
            ra, rb = random.Random(seed), random.Random(seed)
            a = F.pack_pass(ms, r, count, cap, u, ra, noise=noise, near=near)
            b = reference_pack_pass(ms, r, count, cap, u, rb, noise=noise, near=near)
            assert a == b and ra.random() == rb.random()   # same output and the same draws consumed


def test_same_with_score():
    ms, u = fleet(7, n=20, ties=True)
    score = lambda ids: -sum(u[m] for m in ids) + 1e-9 * sum(int(m[1:]) for m in ids)  # noqa: E731
    for r in (3, 5):
        a = F.pack_pass(ms, r, 40, 3, u, random.Random(1), score=score, noise=0.5, near=0.1)
        b = reference_pack_pass(ms, r, 40, 3, u, random.Random(1), score=score, noise=0.5, near=0.1)
        assert a == b


@pytest.mark.parametrize("rfs", [(3,), (5,), (3, 5), (3, 7), (5, 7), (3, 5, 7)])
def test_balanced_mix_same_as_bruteforce(rfs):
    for n in range(0, 61):
        for slots in sorted({0, 1, *range(0, 7 * n + 3, max(1, n // 3)), 3 * n, 5 * n, 7 * n, 5 * n - 1}):
            try:
                want = F.balanced_mix_bruteforce(n, slots, rfs)
            except ValueError:
                with pytest.raises(ValueError):
                    F.balanced_mix(n, slots, rfs)
                continue
            assert F.balanced_mix(n, slots, rfs) == want, (n, slots)
