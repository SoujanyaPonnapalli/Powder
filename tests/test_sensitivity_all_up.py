"""Bound arithmetic of scripts/figs/sensitivity_all_up.py (the product cap and the re-ILP tightening)."""

import importlib.util
import math
from pathlib import Path

import pytest

pytest.importorskip("gurobipy")
_p = Path(__file__).resolve().parents[1] / "scripts/figs/sensitivity_all_up.py"
_s = importlib.util.spec_from_file_location("sensitivity_all_up", _p)
S = importlib.util.module_from_spec(_s)
_s.loader.exec_module(S)


def test_product_cap_is_minus_log_target():
    t = 1 - 10 ** -4.4
    assert S.product_cap_ppm(t) == pytest.approx(-math.log(t) * 1e6)
    # 50 RSMs each at u: the product bound holds iff 50 u <= cap (to O(u^2))
    u = S.product_cap_ppm(t) / 1e6 / 50
    assert (1 - u) ** 50 == pytest.approx(t, rel=1e-9)


def test_reilp_cap_scales_by_product_over_joint_gap():
    t = 1 - 1e-4
    # deployment: product unavailability 1e-4 but all-up unavailability 2e-4 -> halve the cap (x margin)
    assert S.reilp_cap(t, 1e-4, 2e-4, 0.95) == pytest.approx(1e-4 * 1e6 * 0.5 * 0.95)
    # a joint result better than the product loosens it
    assert S.reilp_cap(t, 2e-4, 1e-4, 1.0) == pytest.approx(200.0)
