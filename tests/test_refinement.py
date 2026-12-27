"""Rational identities for normalization, refinement and the stopping contract."""
from fractions import Fraction as F
from math import isqrt

import pytest

from strategic_rc.baselines import b9_proxy, direct_plan
from strategic_rc.evalues import Plan, Verifier, verify_segment
from strategic_rc.exact import ExactSegment, SegmentCover


def _varying():
    # d=x+2t, x in [-2,1], so D(t)=3/2+|2t-1/2|.
    return ExactSegment([1], [0], 1, [-2], [1], [[0]], [[2]])


def test_exact_charts_and_attained_endpoints():
    s = _varying()
    c = SegmentCover(s, 4)
    assert c.tight and c.breaks == (0, F(1, 4), 1)
    assert c.coordinates == 8 and s.U == 18
    assert c.normalizer(F(1, 4)) == F(9, 2)
    assert c.cost(0, F(1, 2)) == F(1, 7)
    curves = c.curves([1], -2)
    assert curves[0](1) == curves[1](0)
    for j, p in enumerate(curves):
        for u in (0, F(1, 3), F(3, 4), 1):
            t = c.cost(j, u)
            d = 1 + 2*t
            assert c.normalizer(t)*p(u) == 8 - (2+d)**2
            x = -2 if t <= F(1, 4) else 1
            assert c.curves([x], -(x+2*t))[j](u) == -1
    assert all(-1 <= lo <= hi for lo, hi in c.cells([1], -2))
    old = SegmentCover(s, 4, "common")
    assert old.cells([1], -2) == s.cells([1], -2, 4)
    assert old.normalizer(".25") == s.U and not old.tight


def test_zero_exposure_inside_and_at_endpoint():
    for x in (-1, 0):
        s = ExactSegment([1], [0], 1, [x], [x], [[0]], [[2]])
        assert not SegmentCover(s, 1).tight
        with pytest.raises(ValueError, match="vanishes"):
            SegmentCover(s, 1, "tight")
    zero = ExactSegment([1], [1], 1, [1], [1], [[0]], [[0]])
    assert SegmentCover(zero, 1).normalizer(".25") == 1
    assert SegmentCover(zero, 1).cells([1], 0) == ((1, 1),)


def test_cover_locks_and_errors():
    s = _varying()
    for bad in (False, "1", 0, -1, F(3)):
        with pytest.raises(ValueError):
            SegmentCover(s, bad)
    with pytest.raises(ValueError):
        SegmentCover(s, 4, "unchecked")
    c = SegmentCover(s, 2)
    for j, u in ((2, 0), (True, 1), (-1, 1), (0, 0.0), (0, -1)):
        with pytest.raises(ValueError):
            c.cost(j, u)
    with pytest.raises(ValueError):
        c.cells(memoryview(b"0"), 0)
    with pytest.raises(ValueError):
        c.exposure(2)


def test_resolution_for_all_monitoring_modes():
    for plan in (Plan(3840, mode="pair"), Plan(8), Plan(9, mode="fixed"),
                 Plan(2, F(1, 2**42), mode="open")):
        d = isqrt(16*plan.half)
        j = max(d + (d*d < 16*plan.half), plan.mesh)
        assert plan.resolution == j
        assert plan.cover(_varying()).coordinates == 2*j
    assert Plan(3840, mode="pair").resolution == 176


def test_single_cell_destroys_signal_refined_cover_has_positive_means():
    s = ExactSegment((2, 1), (1, 1), 1, (1, 0), (1, 0),
                     ((0, 0), (0, 0)), ((0, 0), (0, 4)))
    p = Plan(8, mode="open")
    c = p.cover(s)
    first, second = (c.cells([1, 0], y) for y in (0, 4))
    assert min((a[0]+b[0])/2 for a, b in zip(first, second)) > 0
    assert [s.cells([1, 0], y, 1)[0][0] for y in (0, 4)] == [-1, -1]
    v = Verifier(p, c.coordinates)
    for pair in (first, second):
        v.observe_bounds(pair)
    rows = [([1, 0], 0), ([1, 0], 4)]
    assert verify_segment(p, s, rows) == v.state
    assert v.state.evidence > verify_segment(p, s, rows, parts=1).evidence


def test_open_extension_is_self_financing_after_payment():
    p = Plan(2, mode="open")
    v = Verifier(p, 2)
    original = v.account_fractions
    for t in range(1, 8):
        old = v._books
        bets = v.account_fractions
        paid = tuple(b.pay(x, bets, p.cap) for b, x in zip(old, (-1, 20)))
        v.observe([-1, 20])
        assert tuple(b.wealth for b in paid) == v.wealths
        assert v.state.evidence == min(v.wealths)
        if t in (3, 4, 6):
            for b, r in zip(paid, v._books):
                assert b.accounts[6] == 2*r.accounts[6] == 2*r.accounts[-1]
                assert r.cash == b.cash
            assert v.account_fractions == bets+(F(1, {3:128, 4:256, 6:512}[t]),)
        else:
            assert v._books == paid and v.account_fractions == bets
    assert v.account_fractions[:len(original)] == original
    raw = Verifier(Plan(2, mode="open", static=".25"))
    for _ in range(5):
        raw.observe([0])
    assert raw.account_fractions == (F(1, 4),)


def test_new_finite_certificate_is_representable_exactly():
    # A rational four-atom construction. No labels are drawn or replayed.
    d = F(162, 1000)
    g = F(201, 4)
    b = direct_plan(3840, b9_proxy(d), mode="pair").static
    assert F(87, 100) <= b < F(19, 20)
    assert F(1, 4) <= g*g/10100 <= F(5001, 10000)**2
    model = ExactSegment((101, 1), (100, 1), ".01", (d, 101), (d, 102),
                         ((0, 0), (0, 25-d*g)), ((0, 0), (0, 25+d*g)))
    curves = [model.curve((d, 101), 126+d*y)
              for y in (F(213, 2), F(221, 2), F(-213, 2), F(-221, 2))]
    p = F(11, 20)
    l, h, nl, nh = [c(".5") for c in curves]
    assert l == nl and h == nh
    mu = (1-p)*l+p*h
    var = p*(1-p)*(h-l)**2
    assert F(17, 100) <= mu <= F(171, 1000)
    assert var < F(21, 10000)
    assert 1 < b9_proxy(d)**2/var < F(1002, 1000)
    assert all(c(0) == r(1) for c, r in zip(curves[:2], curves[2:]))
    assert (1+b*(mu+F(1, 4)))**2 + b*b*(var-1-mu) <= 1
    assert F(4, 25) <= mu <= F(9, 50) and var <= F(3, 1000)
