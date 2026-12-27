"""Independent checks of the original historical-square constraint."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product

import pytest

from strategic_rc.history import Design, StakeHistory, _outward, stake_bounds


@pytest.mark.parametrize("digits", [1, 9, 40, 80])
def test_radius(digits):
    with localcontext() as context:
        context.prec = 440
        for alpha, beta in [
            (F(1, 20), F(1, 10)),
            (F(23, 37), F(3, 4)),
            (1 - F(1, 10**100), F(7, 8)),
            (F(1, 10**450), F(1, 31)),
        ]:
            low, high = Design(35, 5, alpha, beta, digits=digits).radius
            q = 3 / (alpha * beta)
            value = F((Decimal(q.numerator) / q.denominator).ln() * Decimal(1).exp())
            assert 0 < low < value < high
            assert (high - low) / low < F(1, 10**digits)


def test_direct_squares():
    cap = F(2, 3)
    for r in (F(1, 4), F(1), F(5, 4), F(2), F(13, 4)):
        for row in product((-8, -3, 0, F(1, 2), 2), repeat=4):
            lo, hi = stake_bounds(row, cap, (r, r), 12)

            def score(x):
                return sum(min((x * z) ** 2, 1) for z in row)

            assert 0 < lo <= hi <= cap
            assert score(lo) <= r
            assert hi == cap or score(hi) >= r
            assert hi - lo < lo / 10**12
            if score(cap) <= r:
                assert lo == cap


def test_integer_jump_and_straddling_radius():
    tiny = F(1, 10**80)
    assert stake_bounds([10, 0], 1, (1, 1)) == (1, 1)
    assert stake_bounds([10, tiny], 1, (1, 1))[1] < F(11, 100)
    lo, hi = stake_bounds([10, 0], 1, (1 - tiny, 1 + tiny))
    assert lo <= F(1, 10) and hi == 1


def test_streaming_discards_equal_squares_and_updates_largest():
    r = (F(7, 2), F(7, 2))
    stream = StakeHistory(1, r, 12)
    history = []
    for z in [2, 2, 2, 0, -4, 10**120, F(1, 10**180), 80, 3, 90, 91, 92]:
        history.append(z)
        stream.add(z)
        lo, hi = stream.bounds()
        assert (lo, hi) == stake_bounds(reversed(history), 1, r, 12)
        assert sum(min((lo * t) ** 2, 1) for t in history) <= r[0]
        assert hi == 1 or sum(min((hi * t) ** 2, 1) for t in history) >= r[1]


def test_rounding_matches_enumerated_grid_on_both_sides_of_one():
    for bits in (1, 2, 3, 4):
        grid = sorted(
            {
                F(i, j) * scale
                for j in range(1, 2**bits + 1)
                for i in range(j, 2 * j + 1)
                for scale in (F(1, 2), 1, 2)
            }
        )
        for i in range(100, 800):
            x = F(i, 200)
            assert _outward(x, bits, False) == max(y for y in grid if y <= x)
            assert _outward(x, bits, True) == min(y for y in grid if y >= x)


@pytest.mark.parametrize(
    "change",
    [
        dict(n=2),
        dict(m=0),
        dict(m=True),
        dict(alpha=0),
        dict(c=1),
        dict(beta=1),
        dict(beta=0.1),
        dict(digits=False),
    ],
)
def test_lock_guards(change):
    args = dict(n=4, m=2, alpha="0.05", beta="0.2")
    with pytest.raises(ValueError):
        Design(**(args | change))


def test_precision_transfer_depends_on_horizon_and_cap():
    assert Design(10**9, 10**7, "0.05", "0.2").precision_sufficient
    assert not Design(10**9, 10**7, "0.05", "0.2", digits=1).precision_sufficient
    assert not Design(12, 3, "0.05", "0.2", c=1 - F(1, 10**90)).precision_sufficient
