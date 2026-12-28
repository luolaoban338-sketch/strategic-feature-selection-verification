"""Deterministic, row-local tests of the benchmark score enclosure."""

from fractions import Fraction as F

import numpy as np
import pytest

from strategic_rc.continuum import OffsetRectangle
from strategic_rc.cover import CoverAccount, verify_cover
from strategic_rc.exact import ExactSegment
from strategic_rc.history import Design
from strategic_rc.stream_batch import score_cover


ZERO = ((0, 0, 0),) * 3
HUGE = 2**60


def test_large_cancelling_coefficients_do_not_hide_historical_crossing():
    model = ExactSegment((HUGE, -HUGE, 1), (HUGE, -HUGE, 0), F(1, 100),
                         (-1,)*3, (1,)*3, ZERO, ZERO)
    plan = Design(10, 5, F(1, 20), F(1, 5), digits=16)
    truth = verify_cover(plan, model, [((1, 1, 1), 100)]*10, parts=1)
    assert truth.approved and truth.labels == 10 and truth.peaks == (32,)
    cells = score_cover(model, np.ones((10, 3)), np.full(10, 100.), 1)
    lo, hi = cells[0, :, 0]
    assert F(lo) <= F(-299, 101) <= F(hi)
    assert np.nextafter(lo, np.inf) == hi
    _, peaks = CoverAccount.replay(plan, cells, proxy_sd=.02)
    assert np.flatnonzero(peaks[2] >= 20).tolist() == [9]


@pytest.mark.parametrize("mode", ["segment", "rectangle", "points"])
def test_recovery_respects_geometry_and_cell_order(mode):
    args = ((HUGE, -HUGE, 1), (HUGE, -HUGE, 2), F(1, 100), (-1,)*3, (1,)*3)
    row, target, parts = (1, 1, 1), 3, 3
    points = None
    if mode == "rectangle":
        model = OffsetRectangle(*args, (0, 1), (0, 4))
        bounds = model.score_cells(row, target, parts)
    else:
        model = ExactSegment(*args, ZERO, (ZERO[0], ZERO[1], (0, 0, 1)))
        if mode == "points":
            points = [F(1), F(1, 5), F(0), F(1, 5)]
            bounds = [(model.raw_contrast(row, target, t),)*2 for t in points]
        else:
            bounds = model.contrast_cells(row, target, parts)
    cover = score_cover(model, [row], [target], parts,
                        points=iter(points) if points is not None else None)
    for (lo, hi), (a, b) in zip(cover[:, :, 0], bounds, strict=True):
        assert F(lo) <= a/model.U < F(np.nextafter(lo, np.inf))
        assert F(np.nextafter(hi, -np.inf)) < b/model.U <= F(hi)


def test_gamma_rounds_to_one():
    model = ExactSegment((0,), (0,), F(1, 2**60), (0,), (1,), ((0,),), ((0,),))
    cells = score_cover(model, [[0]], [2**34], 1)
    assert np.all(cells == -256.)


@pytest.mark.parametrize("coefficient", [2**520, F(1, 2**600)])
def test_unrepresentable_scale_can_have_representable_scores(coefficient):
    model = ExactSegment((coefficient,), (0,), 1, (0,), (1,), ((0,),), ((0,),))
    cells = score_cover(model, [[1]], [float(coefficient)], 1)
    assert np.all(cells == -1.)


def test_square_overflow_does_not_change_prefix():
    model = ExactSegment((2**100,), (0,), 1, (0,), (1,), ((0,),), ((0,),))
    prefix = score_cover(model, [[1]], [0.], 1)
    with np.errstate(all="raise"):
        cells = score_cover(model, [[1], [1]], [0., 1e180], 1)
    np.testing.assert_array_equal(cells[:, :, :1], prefix)
    target = model.raw_contrast((1,), F(1e180), 0) / model.U
    assert F(cells[0, 0, 1]) <= target <= F(cells[0, 1, 1])
    with pytest.raises(ArithmeticError, match="binary64"):
        score_cover(model, [[1]], [1e300], 1)
