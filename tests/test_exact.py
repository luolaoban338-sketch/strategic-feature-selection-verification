"""Exact hand-derived rational identities. No data files or sampling."""
from fractions import Fraction as F

import pytest

from strategic_rc.exact import ExactSegment, ScoreCurve, as_fraction


def _translation():
    return ExactSegment([2, 1], [1, 1], 1, [1, 0], [1, 0],
                        [[0, 0], [0, 0]], [[0, 0], [0, 4]])


def test_decimal_parsing_and_immutable_lock():
    assert as_fraction("-.125") == F(-1, 8)
    assert as_fraction("1.25e-4") == F(1, 8000)
    assert as_fraction(F(1, 3)) == F(1, 3)
    b, cost = ["0.1"], [[0]]
    locked = ExactSegment(b, [0], ".01", [0], [1], cost, cost)
    b[0], cost[0][0] = 2, 3
    assert locked.U == F(101, 100)
    assert locked.curve([1], 0) == ScoreCurve(F(-1, 101), 0, 0)
    assert locked.curve([1], -10).bounds() == (-1, -1)
    assert isinstance(locked.U, F)


@pytest.mark.parametrize("bad", [True, False, 0.0, 1.25, "1/2", "NaN", "inf", "", None])
def test_reject_inexact_or_invalid_values(bad):
    with pytest.raises(ValueError):
        as_fraction(bad)
    with pytest.raises(ValueError):
        ScoreCurve(0, bad, 1)
    with pytest.raises(ValueError):
        _translation().curve([1, 0], bad)


def test_interior_adverse_cost_and_closed_cells():
    model = _translation()
    # r=4t-1, d=1, so S=8(t-1/2)^2-1.
    assert model.U == 2
    curve = model.curve([1, 0], 2)
    assert curve == ScoreCurve(1, -8, 8)
    assert curve(0) == curve(1) == 1
    assert curve(F(1, 2)) == -1
    assert curve.bounds() == (-1, 1)
    assert curve.bounds(".25", ".25") == (F(-1, 2), F(-1, 2))
    assert model.cells([1, 0], 2, 2) == ((-1, 1), (-1, 1))
    cells = model.cells([1, 0], 2, 3)
    assert cells == ((F(-7, 9), 1), (-1, F(-7, 9)), (F(-7, 9), 1))
    assert all(isinstance(bound, F) for cell in cells for bound in cell)


def test_common_cost_retains_information_lost_by_rowwise_minimization():
    model = _translation()
    first, second = (model.curve([1, 0], y) for y in (1, 3))
    # Minima at t=1/4 and t=3/4 cannot occur jointly.
    assert first.bounds()[0] + second.bounds()[0] == -2
    joint = ScoreCurve(first.constant + second.constant,
                       first.linear + second.linear,
                       first.quadratic + second.quadratic)
    assert joint.bounds()[0] == joint(".5") == -1


def test_same_cost_enters_both_predictions_and_the_domain_scale():
    model = ExactSegment([2, -1], [1, 1], ".5", [-1, -2], [3, 1],
                         [[1, 0], [0, 0]], [[0, 0], [0, 2]])
    assert model.U == 300
    curve = model.curve([2, -1], 5)
    for t in (F(0), F(1, 3), F(1)):
        fc, fb = 9 - 2 * t, 2 + t
        assert -model.U * curve(t) == (fc - 5) ** 2 - F(3, 2) * (fb - 5) ** 2
    assert model.curve([3, -2], -18)(0) == -1


def test_concave_linear_constant_and_extreme_unbounded_label():
    assert ScoreCurve(0, 2, -2).bounds() == (0, F(1, 2))
    assert ScoreCurve(1, -2, 0).bounds(".25", 1) == (-1, F(1, 2))
    assert ScoreCurve(7, 0, 0).bounds() == (7, 7)
    cost = [[1, 1, 0], [1, 1, 0], [0, 0, 0]]
    model = ExactSegment([1, 1, 1], [1, 1, 1], ".25", [0]*3, [1]*3, cost, cost)
    assert model.U == 1
    expected = (10**200 - 4) ** 2 * F(1, 4)
    assert model.curve([0]*3, "1e200").bounds() == (expected, expected)


@pytest.mark.parametrize("matrix", [
    [[1, 2], [2, 1]],
    [[1, 1], [1, 1 - F(1, 10**100)]],
    [[0, 1], [1, 1]],
    [[1, 0], [1, 1]],
    [[1, 0], [0, 1.0]],
    [[1]],
])
def test_invalid_endpoint_costs(matrix):
    good = [[1, 0], [0, 1]]
    for a, b in ((good, matrix), (matrix, good)):
        with pytest.raises(ValueError):
            ExactSegment([1, 0], [0, 1], 1, [0, 0], [1, 1], a, b)


def test_reject_bad_domains_dimensions_and_partitions():
    model = _translation()
    for x in ([2, 0], [1], [True, 0], [1.0, 0], "10", {1, 0}):
        with pytest.raises(ValueError):
            model.curve(x, 1)
    for parts in (True, 0, -1, "1", 2.0):
        with pytest.raises(ValueError):
            model.cells([1, 0], 2, parts)
    curve = model.curve([1, 0], 2)
    for lo, hi in ((-1, 0), (0, 2), (1, 0), (0, 1.0)):
        with pytest.raises(ValueError):
            curve.bounds(lo, hi)
    for t in ("-1e-50", 2, True, 0.5):
        with pytest.raises(ValueError):
            curve(t)
    for eps, lo, hi in ((0, 0, 1), (-1, 0, 1), (1, 1, 0), (1.0, 0, 1)):
        with pytest.raises(ValueError):
            ExactSegment([1], [0], eps, [lo], [hi], [[0]], [[0]])
