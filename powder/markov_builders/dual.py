"""Forward-mode dual numbers for Markov transition rates.

A :class:`DualRate` carries a rate's value and its gradient with respect to a fixed set of parameters. Builders that
only add, multiply, divide and compare rates (all builders in this package) produce dual transition rates unchanged;
:func:`powder.markov_builders.common.build_model_bfs` then assembles Q from the values and one derivative matrix
dQ/dtheta_k per gradient component, in the same pass. Comparisons use the value only, so branches such as
``if rate > 0`` behave exactly as for floats.
"""

from __future__ import annotations

import numpy as np


class DualRate:
    __slots__ = ("value", "grad")

    def __init__(self, value: float, grad: np.ndarray):
        self.value = float(value)
        self.grad = np.asarray(grad, dtype=np.float64)

    @classmethod
    def seed(cls, value: float, index: int, size: int) -> DualRate:
        grad = np.zeros(size)
        grad[index] = 1.0
        return cls(value, grad)

    # -- arithmetic ---------------------------------------------------------
    def __add__(self, other):
        if isinstance(other, DualRate):
            return DualRate(self.value + other.value, self.grad + other.grad)
        return DualRate(self.value + other, self.grad)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, DualRate):
            return DualRate(self.value - other.value, self.grad - other.grad)
        return DualRate(self.value - other, self.grad)

    def __rsub__(self, other):
        return DualRate(other - self.value, -self.grad)

    def __mul__(self, other):
        if isinstance(other, DualRate):
            return DualRate(self.value * other.value, self.grad * other.value + other.grad * self.value)
        return DualRate(self.value * other, self.grad * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, DualRate):
            return DualRate(self.value / other.value,
                            (self.grad * other.value - other.grad * self.value) / other.value ** 2)
        return DualRate(self.value / other, self.grad / other)

    def __rtruediv__(self, other):
        return DualRate(other / self.value, -other * self.grad / self.value ** 2)

    def __neg__(self):
        return DualRate(-self.value, -self.grad)

    # -- comparisons and conversion use the value ---------------------------
    def _v(self, other):
        return other.value if isinstance(other, DualRate) else other

    def __lt__(self, other):
        return self.value < self._v(other)

    def __le__(self, other):
        return self.value <= self._v(other)

    def __gt__(self, other):
        return self.value > self._v(other)

    def __ge__(self, other):
        return self.value >= self._v(other)

    def __eq__(self, other):
        return self.value == self._v(other)

    def __ne__(self, other):
        return self.value != self._v(other)

    __hash__ = None

    def __float__(self):
        return self.value

    def __bool__(self):
        return self.value != 0.0

    def __repr__(self):
        return f"DualRate({self.value!r}, grad={self.grad!r})"
