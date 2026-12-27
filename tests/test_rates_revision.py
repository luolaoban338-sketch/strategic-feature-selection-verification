"""Regression witnesses and independent finite-law identities."""

import json
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import inf, log

import pytest

from strategic_rc.exact import NormalizedGain
from strategic_rc.oracle import WorkLimitExceeded
from strategic_rc.rates import (
    _cube_indices,
    check_raw,
    dynamic_terms,
    joint_expansion,
    policy_log_loss,
    raw_rate,
)

SIGN = [(-1, F(3, 4)), (1, F(1, 4))]
CAP = dict(U=1, c=F(1, 2))


@pytest.mark.parametrize("n", [10**20, 10**80, 10**200])
def test_single_cube_keeps_log_term_after_large_linear_and_root_terms(n):
    for alpha in (F(1, 2), F(1, 20)):
        a = joint_expansion(
            [((x,), p) for x, p in SIGN], n=n, alpha=alpha, closed=False
        )
        assert a.occupied == 1 and a.effective_gamma == a.local[0].gamma == -0.5
        assert a.relative_log_sum == -0.5 * log(n)


def test_equal_information_distinct_tilts_and_the_same_tilt_twice():
    # Each independent sign gets its own cell. Duplicating the first
    # column cannot create any more cells on this half-open grid.
    n = 10**32
    rows = [((x, y, x), p * q) for x, p in SIGN for y, q in SIGN]
    a = joint_expansion(rows, n=n, alpha=F(1, 20), closed=False)
    assert a.occupied == 2
    assert a.relative_log_sum == pytest.approx(-log(n) / 2 + log(2))
    assert a.effective_gamma == pytest.approx(-0.5 + log(2) / log(n))


def test_closed_cube_floor_uses_exact_boundary_on_binary_projection():
    m = 10**20
    # The square root rounds to m both just above and just below m squared.
    for sign in (-1, 1):
        x = float(sign)
        assert _cube_indices(x, m**2, True) == (sign * m - 1, sign * m)
    assert _cube_indices(1.0, m**2 - 1, True) == (m - 1,)
    assert _cube_indices(-1.0, m**2 + 1, True) == (-m - 1,)
    assert _cube_indices(0.0, m**2 - 1, True) == (-1, 0)


@pytest.mark.parametrize("k", [323, 324, 700])
def test_strictly_positive_bet_does_not_turn_into_literal_zero(k):
    law = [(F(z, 10), p) for z, p in SIGN]
    stake = F(1, 10**k)
    value = raw_rate(law, stake, **CAP)
    certified = check_raw(law, stake, **CAP)
    # The limiting tilted mass on each sign is 1/2, so the limiting KL
    # divergence is log(4/3)/2. This is independent of the numerical solver.
    expected = log(4 / 3) / 2
    assert value == pytest.approx(expected, abs=1e-14)
    assert F(14, 100) < certified.lower <= certified.upper < F(15, 100)
    assert raw_rate(law, 0, **CAP) == 0
    assert raw_rate(law, stake, n=2, alpha=F(1, 2), **CAP) == 0


def test_moving_stake_common_scale_preserves_the_barrier():
    n = 10**450
    stake = F(1, n)
    # Both the unscaled shift and the unscaled gains underflow binary64.
    q = (1 + log(5 / 4)) / 2
    expected = q * log(4 * q / 3) + (1 - q) * log(4 * (1 - q))
    args = dict(**CAP, n=n, alpha=F(4, 5))
    out = raw_rate(SIGN, stake, **args)
    bound = check_raw(SIGN, stake, **args)
    assert out == pytest.approx(expected, abs=1e-14)
    assert float(bound.lower) == pytest.approx(expected, abs=1e-14)
    assert float(bound.upper) == pytest.approx(expected, abs=1e-14)


def test_exact_zero_drift_and_input_orientation():
    law = [(-1, F(1, 2)), (F(1, 2), F(1, 2))]
    assert raw_rate(law, 1, U=F(1, 2), c=F(1, 2)) == 0
    with pytest.raises(ValueError, match="normalized"):
        dynamic_terms([(NormalizedGain(-1), F(3, 4)), (1, F(1, 4))])


def _lock(mode="feedback", alpha=0.5):
    return json.dumps(
        dict(
            mode=mode,
            U=1,
            design=dict(n=2, m=1, alpha=alpha, beta=0.25),
            settings={"pilot": 1} if mode == "feedback" else {},
        )
    )


def test_two_clocks_post_average_log_loss_has_an_independent_first_passage_answer():
    # This short pilot strategy holds cash. A clipped oracle can win on a
    # single eligible -10. An immediate raw oracle can win on either -10
    # even after a first loss. No policy can succeed with only +1 scores.
    law = [(-10, F(1, 3)), (1, F(2, 3))]
    r = policy_log_loss(_lock(), (iter(row) for row in law))
    assert (r.n, r.pilot, r.raw) == (2, 1, False)
    assert (r.miss, r.oracle_miss, r.immediate_raw_miss) == (1, F(2, 3), F(4, 9))
    assert r.information.ratio == r.clock_penalty.ratio == F(3, 2)
    assert r.total.ratio == r.information.ratio * r.clock_penalty.ratio == F(9, 4)
    with localcontext() as ctx:
        ctx.prec = 96
        value = F((Decimal(9) / 4).ln())
        assert r.total.lower <= value <= r.total.upper
        assert r.information.lower + r.clock_penalty.lower <= value
        assert value <= r.information.upper + r.clock_penalty.upper
    with pytest.raises(WorkLimitExceeded):
        policy_log_loss(_lock(), law, max_visits=1)


def test_zero_miss_cases_do_not_require_dividing_by_zero():
    # Waiting and immediate oracles both have zero miss, executed policy misses.
    r = policy_log_loss(_lock(), [(-100, 1)])
    assert r.information.lower == r.total.upper == inf
    assert r.clock_penalty.ratio is None
    # The clipped multiplier cannot cross a factor four in one action.
    s = policy_log_loss(_lock(alpha=0.25), [(-100, 1)])
    assert s.information.lower == s.information.upper == 0
    assert s.clock_penalty.ratio == s.total.ratio == inf
    # Shared perfect success gives no log ratio.
    u = policy_log_loss(_lock(mode="composite"), [(-100, 1)])
    assert u.miss == u.oracle_miss == u.immediate_raw_miss == 0
    assert u.information.lower is u.clock_penalty.ratio is u.total.upper is None
