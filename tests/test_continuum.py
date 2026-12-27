"""Algebraic fixtures for the continuous-cost certificate. No model fits."""

from fractions import Fraction as F
from math import isqrt

import pytest

from strategic_rc.continuum import (
    ContinuumVerifier,
    OffsetRectangle,
    _factor,
    verify_continuum,
)
from strategic_rc.exact import ExactSegment
from strategic_rc.history import Design
from strategic_rc.sequential import Account


X = (1, 0)
HALF = F(1, 2)


def _translation(length=6):
    # For this PSD segment the raw contrast is Z(t) = 2 - (length*t - y)^2.
    return ExactSegment([2, 1], [1, 1], 1, X, X, [[0, 0], [0, 0]], [[0, 0], [0, length]])


def test_two_endpoint_passes_with_a_failing_interior():
    model = _translation()
    plan = Design(4, 1, HALF, HALF)
    # Z(0) = Z(1) = -7 and Z(1/2) = 2. The true endpoint accounts
    # double on every active row. The center account always loses.
    curve = model.curve(X, 3)
    assert -model.U * curve(0) == -model.U * curve(1) == -7
    assert -model.U * curve(HALF) == 2
    for parts in (1, 2, 3, 8):
        result = verify_continuum(plan, model, [(X, 3)] * plan.n, parts=parts)
        assert result.done and not result.approved and result.pvalue == 1
        assert result.labels == plan.n
        if parts == 1:
            assert result.ceilings == (8,) and not result.margin_resolved
        if parts == 8:
            assert min(result.ceilings) == 1 and result.margin_resolved


def test_crossings_need_not_share_a_time_or_read_an_extra_label():
    # On [0,1/2] and [1/2,1] the worst multipliers are (1/2, 2),
    # followed by (2, 1/2) twice. The current minima never reach 2.
    def fresh():
        yield from ((X, y) for y in [0, 0, 6, 6])
        raise AssertionError("read past the joint crossing")

    plan = Design(9, 1, HALF, HALF)
    result = verify_continuum(plan, _translation(), fresh(), parts=2)
    assert result.approved and result.done and result.labels == 4
    assert result.peaks == (2, 2) and result.pvalue == HALF
    # A single coarse cell loses this certificate.
    coarse = verify_continuum(plan, _translation(), [(X, y) for y in [0, 0, 6, 6]], parts=1)
    assert not coarse.done and coarse.labels == 4 and coarse.pvalue == 1


@pytest.mark.parametrize("raw", [False, True])
def test_active_historical_stake_uses_the_entire_pilot(raw):
    plan = Design(8, 6, F(3, 4), F(3, 4))
    v = ContinuumVerifier(plan, _translation(), parts=1, raw=raw)
    for _ in range(plan.m):
        assert v.next_stakes == ((0, 0),)
        assert v.observe(X, 3).pvalue == 1
    # The pilot |Z| ranges from 0 to 7. The smallest exact stake
    # is sqrt(R/m)/7, the largest is c/U. Both are attained.
    ((lo, hi),) = v.next_stakes
    assert 0 < lo < hi == F(1, 4)
    assert plan.radius[0] - F(1, 10**30) < plan.m * (7 * lo) ** 2 <= plan.radius[0]
    # y=9 gives Z in [-79,-7]. The lower gain is attained at t=1.
    state = v.observe(X, 9)
    assert state.approved and state.labels == plan.m + 1
    assert 1 + 7 * lo - F(1, 10**30) < state.peaks[0] <= 1 + 7 * lo
    assert state.ceilings == ((1 + F(79, 4) if raw else 2),)
    assert v.next_stakes == ()
    with pytest.raises(RuntimeError):
        v.observe(X, 0)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("z", [(-10, -1), (-3, 0), (-9, 2), (0, 1), (1, 3)])
def test_multiplier_interval_contains_and_attains_all_corner_extrema(raw, z):
    stake = F(1, 8), F(1, 4)
    products = [left_edge * a for left_edge in stake for a in z]
    factors = [1 - (p if raw else max(p, -1)) for p in products]
    assert _factor(stake, z, raw) == (min(factors), max(factors))


def test_rectangle_has_both_interior_vertices_and_exact_shared_scale():
    offsets = [0, 2]
    box = OffsetRectangle([1, 0], [0, 1], 1, [-1, -1], [-1, -1], offsets, offsets)
    offsets[0] = 1
    assert box.U == 8
    assert box.score_cells([-1, -1], 0, 1) == ((-2, 1),)
    assert box.score_cells([-1, -1], -1, 2) == (
        (-2, 1),
        (-8, -1),
        (-1, 4),
        (-7, 2),
    )
    plan = Design(4, 1, HALF, HALF)
    rows = [([-1, -1], 0)] * plan.n
    result = verify_continuum(plan, box, rows, parts=3)
    assert result.done and not result.approved and len(result.peaks) == 9


def test_rectangle_with_one_fixed_offset_and_singleton():
    # At x=(1,0), u=0 and v in [0,2] the largest gap is 1.
    box = OffsetRectangle([1, 0], [0, 1], 1, X, X, [0, 0], [0, 2])
    assert box.U == 2
    assert box.score_cells(X, 0, 2) == ((-1, 1), (-7, -1))
    plan = Design(2, 1, HALF, HALF)
    assert len(ContinuumVerifier(plan, box, parts=2).state.peaks) == 2
    point = OffsetRectangle([1], [1], 1, [0], [0], [0, 0], [0, 0])
    assert point.U == 1
    rows = [([0], 2)] * plan.n
    result = verify_continuum(plan, point, rows, parts=7)
    assert result.peaks == result.ceilings == (2,)
    assert result.approved and result.margin_resolved
    raw = verify_continuum(plan, point, rows, parts=7, raw=True)
    assert raw.peaks == raw.ceilings == (3,)


@pytest.mark.parametrize("digits", [1, 40])
def test_rounding_preserves_matched_raw_success_at_a_nondyadic_boundary(digits):
    box = OffsetRectangle([0], [0], F(2, 3), [0], [0], [0, 0], [0, 0])
    plan = Design(3, 1, F(3, 8), HALF, digits=digits)
    # Stakes 1/2 give factors 4/3 and just above 2. The clipped path
    # hits 8/3 exactly. A raw lower bound rounded to a coarser grid
    # than the clipped one can miss this shared crossing.
    scale = 10 ** (2 * digits + 3)
    last = F(isqrt(3 * scale**2) + 1, scale)
    rows = [([0], y) for y in (0, 1, last)]
    clipped = verify_continuum(plan, box, rows, parts=1)
    raw = verify_continuum(plan, box, rows, parts=1, raw=True)
    assert clipped.approved and clipped.pvalue == F(3, 8)
    assert raw.approved and raw.pvalue <= clipped.pvalue


@pytest.mark.parametrize("raw", [False, True])
def test_cell_enclosures_against_persistent_point_accounts(raw):
    # Hold each physical cost fixed through all prefixes. Several large
    # labels force the historical stake below its cap during the path.
    plan = Design(12, 8, HALF, HALF, digits=4)
    model = _translation()
    cover = ContinuumVerifier(plan, model, parts=3, raw=raw)
    points = [
        (i, F(2 * i + j, 6), Account(plan, model.U, raw=raw, stop_on_hit=False))
        for i in range(3)
        for j in range(3)
    ]
    for y in [16, 11, 11, 18, 20, 14, 13, 13, 3, 6, 0, 4]:
        for i, _, account in points:
            lo, hi = cover.next_stakes[i]
            left_edge, right_edge = account.next_stake
            assert lo <= left_edge <= right_edge <= hi
        state = cover.observe(X, y)
        for i, t, account in points:
            z = 2 - (6 * t - y) ** 2
            low, high = account.observe(z).peak
            assert state.peaks[i] <= low <= high <= state.ceilings[i]
        if state.done:
            break


def test_invalid_row_closes_stream_and_unordered_input_fails():
    plan = Design(2, 1, HALF, HALF)
    v = ContinuumVerifier(plan, _translation(), parts=1)
    with pytest.raises(ValueError):
        v.observe([0, 0], 0)
    assert v.next_stakes == ()
    with pytest.raises(RuntimeError):
        v.observe(X, 3)
    with pytest.raises(RuntimeError):
        _ = v.state
    with pytest.raises(ValueError):
        verify_continuum(plan, _translation(), {(X, 2)}, parts=1)
    with pytest.raises(ValueError):
        verify_continuum(plan, _translation(), [{X, 2}], parts=1)


def test_reject_unsafe_specifications_before_reading_data():
    plan = Design(2, 1, HALF, HALF)
    model = _translation()
    for parts in (True, -1, 0, 1.0):
        with pytest.raises(ValueError):
            ContinuumVerifier(plan, model, parts=parts)
    for raw in (1, "false", None):
        with pytest.raises(ValueError):
            ContinuumVerifier(plan, model, parts=1, raw=raw)
    for lo, hi in ((1, 0), (-1, 0), (0, 1.0)):
        with pytest.raises(ValueError):
            OffsetRectangle([1], [0], 1, [0], [1], [lo, hi], [0, 0])
    with pytest.raises(ValueError):
        OffsetRectangle([1], [0], 1, [2], [1], [0, 1], [0, 0])
    with pytest.raises(ValueError):
        OffsetRectangle([1], [0], 0, [0], [1], [0, 1], [0, 0])
    with pytest.raises(ValueError):
        OffsetRectangle([1], [0], 1, [0], [1], [0, 1], [0, 0]).score_cells([2], 0, 1)
