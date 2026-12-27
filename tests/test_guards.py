"""Hand-derived binary64 boundaries for proposal selection and diagnostics."""
import numpy as np
import pytest

from strategic_rc.risk import FiniteRisk
from strategic_rc.search import RidgePath


@pytest.mark.parametrize("subsets", [((0,), (1,)), ((1,), (0,))])
def test_rounded_sum_does_not_create_a_tie(subsets):
    path = RidgePath(np.eye(2), [1, 1])
    # 1 - (-2^-54) is strictly greater than 1, even though rounding the
    # difference and rounding the minimum plus the tolerance both give 1.
    result = path.select(subsets, [1], lambda b: 1.0 if b[0] else -2.0**-54,
                         tie_tol=1.0)
    assert result.subset == (1,)
    exact = path.select(subsets, [1], lambda b: 1.0 if b[0] else 0.0,
                        tie_tol=1.0)
    assert exact.subset == (0,)


def test_rounded_difference_does_not_hide_a_violated_guard(monkeypatch):
    path = RidgePath([[1]], [1])
    monkeypatch.setattr(path, "schur", lambda keep, penalty: np.zeros(1))
    with pytest.raises(ArithmeticError, match="guard"):
        path.select([(0,)], [1], lambda b: 1.0 if b[0] else -2.0**-54,
                    screen_tol=1.0)


@pytest.mark.parametrize("power", [400, -530])
def test_completed_square_scales_without_intermediate_range_loss(power):
    # epsilon=d², r=1/d, U=1+d². Hence u=0, v=1, and S=-1.
    # For the large input epsilon*U overflows. For the small one 1/epsilon
    # overflows. Both final coordinates are representable in each case.
    d = 2.0**power
    model = FiniteRisk([1], [0], d*d, [d], [d], [[0]])
    assert model.U == 1 + d*d
    u, v = model.coordinates([d], -1/d)
    assert u[0] == 0 and v[0] == 1
    assert model.score([d], -1/d) == -1
