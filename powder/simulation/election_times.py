"""Leader-election duration selected by the size of the replicated state machine (RSM).

A measured election law depends on the number of voters (RF3, RF5 and RF7 behave differently),
so a protocol may carry one distribution per RSM size instead of a single distribution. The
Markov builder, the Python simulator and the Rust job serializer all select from it using the
RSM's configured size (``ClusterState.target_cluster_size`` / the number of node configs).

Sizes without their own law use the nearest measured size; a tie (e.g. RF4 between RF3 and RF5,
or RF6) goes to the smaller size, whose elections were slower in every measurement (conservative).
Pass ``strict=True`` to reject unmeasured sizes instead.
"""

from __future__ import annotations

from collections.abc import Mapping

from .distributions import Distribution


class ElectionTimesByRSMSize:
    """Immutable map from RSM size (voter count) to an election-duration distribution."""

    def __init__(self, by_size: Mapping[int, Distribution], *, fingerprint: str = "",
                 source: str = "", strict: bool = False) -> None:
        if not by_size:
            raise ValueError("at least one RSM size is required")
        for size, dist in by_size.items():
            if type(size) is not int or size < 1:
                raise ValueError(f"RSM size must be a positive integer, got {size!r}")
            if not isinstance(dist, Distribution):
                raise TypeError(f"size {size}: expected a Distribution, got {type(dist).__name__}")
        self._by_size = dict(sorted(by_size.items()))
        self.fingerprint = fingerprint
        self.source = source
        self.strict = strict

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(self._by_size)

    def size_for(self, n: int) -> int:
        """The measured size whose law is used for an RSM of ``n`` voters."""
        if type(n) is not int or n < 1:
            raise ValueError(f"RSM size must be a positive integer, got {n!r}")
        if n in self._by_size:
            return n
        if self.strict:
            raise KeyError(f"no election law for an RSM of size {n}; measured sizes are {self.sizes}")
        return min(self._by_size, key=lambda s: (abs(s - n), s))

    def for_size(self, n: int) -> Distribution:
        return self._by_size[self.size_for(n)]

    def __deepcopy__(self, memo):
        # Immutable and potentially large (thousands of mixture components): the simulator
        # deep-copies protocols per run, so share rather than copy.
        return self

    def __repr__(self) -> str:
        tag = f", fingerprint={self.fingerprint[:12]}" if self.fingerprint else ""
        return f"ElectionTimesByRSMSize(sizes={self.sizes}{tag})"
