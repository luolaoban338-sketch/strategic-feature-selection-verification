"""Checks on explicitly specified histories, exact null trees and analytical identities."""

import os
from fractions import Fraction as F
from itertools import product
from math import ceil, e, exp, log, pi, sqrt
from statistics import NormalDist

import pytest

os.environ.setdefault("MPMATH_NOGMPY", "1")
from mpmath import mp

from strategic_rc.adaptation import (
    _context,
    _shape,
    _integral_average,
    _KnownScale,
    _Feedback,
    _Edge,
    adaptive_account,
    block_lengths,
    pilot_tilt,
    verify_adaptive,
)
from strategic_rc.history import Design


def test_clock_exhaustion_mirrored_wings_and_corrected_middle_bound():
    for n in range(1, 170):
        for m in range(1, max(n // 4, 1) + 1):
            lengths = block_lengths(n, m)
            assert sum(lengths) == n and lengths == lengths[::-1]
            center = len(lengths) // 2
            assert lengths[:center] == tuple(m * 2**a for a in range(center))
            assert m * 2**center <= lengths[center] < 4 * m * 2**center
            left = n
            for size in lengths[:-1]:
                assert size < 8 * (left - size + 1)
                left -= size
    assert block_lengths(999, 100) == (100, 799, 100)
    assert 799 > 4 * 101


def test_pilot_estimators_against_unequal_binary_law():
    fit = pilot_tilt([-2, 1], 1)
    assert float(fit.t) == pytest.approx(log(2) / 3)
    assert float(fit.beta) == pytest.approx(1 / sqrt(2))
    assert float(fit.mu) == pytest.approx(1 / sqrt(2))
    assert fit.residual == 0 and fit.gamma == -F(1, 2)
    assert float(fit.xi) == pytest.approx(1 / (6 * sqrt(2)))
    assert float(fit.ell) == pytest.approx(
        1 / (6 * sqrt(2)) - 3 / (2 * sqrt(2) * log(2))
    )
    assert fit == pilot_tilt([-8, 4], 4)
    for sample in ([], [1], [0, 0], [-1, 1], [-1, -1]):
        assert pilot_tilt(sample, 1) is None


def test_three_atom_pilot_with_nonzero_residual():
    # Standardized tilted masses at +/-1 before rescaling are equal.
    fit = pilot_tilt([-1, -1, -1, -1, 0, 1], 1)
    assert float(fit.t) == pytest.approx(log(2))
    assert float(fit.beta) == pytest.approx(sqrt(5 / 4))
    assert float(fit.mu) == pytest.approx(0)
    assert float(fit.residual) == pytest.approx(1 / 4)
    assert float(fit.xi) == pytest.approx(-log(2) / sqrt(5 / 4) / 16)


@pytest.mark.parametrize("raw", [False, True])
def test_unknown_initial_stake_and_legacy_waiting_not_applied(raw):
    d = Design(16, 13, "0.5", "0.25", c="0.95")
    a = adaptive_account(d, 2, raw=raw)
    assert float(a.next_stake[0]) == pytest.approx(1 / (sqrt(2 * pi) * 4))
    a.observe(0)
    # New block, preceding square zero gives B, without resetting capital.
    assert float(a.next_stake[0]) == pytest.approx((1 + log(2)) / sqrt(2 * pi * 15))
    assert a.state.labels == 1


def test_independent_normal_and_cubic_update_inside_second_block():
    a = adaptive_account(Design(64, 3, "0.5", "0.1", c="0.95"), 1)
    p = 0.5
    for z in [1, -F(1, 4)]:
        p *= 1 - float(z * a.next_stake[0])
        a.observe(z)
    coord = NormalDist().inv_cdf(1 - p)
    T = 2 + 1 / 16
    b = 1 + (3 / 16) ** 3 / T**2
    f = exp(-coord * coord / 2) / sqrt(2 * pi)
    expected = (
        f * b / (sqrt(62) + coord**5) / p
    )  # shape correction is below machine precision
    assert float(a.next_stake[0]) == pytest.approx(expected, rel=1e-13)


def test_two_supplied_scalars_without_extra_knowledge():
    d = Design(25, 8, "0.4", "0.3", c="0.9")
    a = adaptive_account(d, 2, v_star=4, xi=F(1, 10))
    z = NormalDist().inv_cdf(0.6)
    expected = exp(-z * z / 2) / sqrt(2 * pi) * (1 + z / 50) / (0.4 * 5 * 2)
    assert float(a.next_stake[0]) == pytest.approx(expected, rel=1e-13)


def test_pilot_handover_uses_only_first_quarter_of_eligible_count():
    d = Design(24, 8, "0.75", "0.1", c="0.95")
    for tail in ([1] * 4, [-100] * 4):
        a = adaptive_account(d, 1, pilot=8)
        for z in [-1, -1, -1, 1, *tail]:
            assert a.next_stake == (0, 0)
            assert a.observe(z).wealth == (1, 1)
        expected = (1 / (4 * sqrt(2 * pi)) + 0.25 * 0.95 / 4) / 0.75
        assert float(a.next_stake[0]) == pytest.approx(expected)
    # No empirical tilt is defined, so only the auxiliary holding bets.
    a = adaptive_account(d, 1, pilot=8)
    for _ in range(8):
        a.observe(0)
    assert float(a.next_stake[0]) == pytest.approx(0.25 * 0.95 / (4 * 0.75))


def test_last_block_derivative_matches_numerical_difference():
    f = _Feedback(
        Design(50000, 3, "0.505", "0.2", c="0.9"), F(1), 10000, False, None, None, 40
    )
    # Isolate a last-block state with a valid saved estimate.
    f._begin((F(-4), F(1)) * 5000)
    f.j = 10000
    f.schedule = iter((10000,))
    f._start_block()
    assert f.last and f.S == 0 and f.T == 10000
    f.rate = f._action()
    assert 0 < f.rate <= f.c
    ctx = f.ctx
    p = f.virtual
    X = ctx.one / 3

    def potential(u):
        z = ctx.sqrt(2) * ctx.erfinv(1 - 2 * (p + f.unit * u * X))
        return ctx.sqrt(9999) * _shape(ctx, z, 9999, full=True)[2] + f.ell * z * z

    expected = -ctx.diff(potential, f.estimate)
    f._settle(X)
    assert abs(f.S - expected) < ctx.mpf("1e-35") and f.T == 10001


def test_early_and_late_known_scale_rules_have_operational_corrections():
    ctx = _context(40)
    for n in (64, 10**8):
        s = _KnownScale(ctx, n, ctx.one / 2, (), ctx.one)
        assert s.late_grid == (n > 64)
        # A deterministic all-zero prefix through k has mu=D=S=0.
        s.settle(n - s.k + 1, ctx.zero)
        assert (
            s.coefficient(n - s.k, ctx.zero, ctx.one / ctx.sqrt(n - s.k), ctx.one) == 1
        )


def test_integral_policy_through_handover_and_last_draw():
    a = adaptive_account(
        Design(18, 1, "0.75", "0.2", c="0.95"), 1, v_star=1, pilot=2, dps=28
    )
    for t in range(18):
        if 2 <= t < 17:
            # Zero prefix gives z=mu=D=0, integrating zero correction.
            expected = (1 / sqrt(2 * pi * (18 - t)) + 0.25 * 0.95 / 4) / 0.75
            assert float(a.next_stake[0]) == pytest.approx(expected)
        if t == 17:
            assert float(a.next_stake[0]) == pytest.approx(0.25 * 0.95 / (4 * 0.75))
        a.observe(0)
    assert a.state.done


def test_grid_correction_against_unreduced_companion_formula():
    # Nonzero time and moment corrections. The coordinate is small enough
    # that the shape derivatives beyond the linear term are negligible.
    ctx = _context(50)
    s = _KnownScale(ctx, 256, ctx.one / 2, (), ctx.one)
    for j in range(256, 192, -1):
        s.settle(j, ctx.mpf("1.5") if j % 2 else ctx.mpf("-1.4"))
    z = 0.5
    L, r = log(256), log(256) ** 0.25
    M = log(e + L)
    n = ceil((M - 1 / M) * L)
    mu = (1.5**3 - 1.4**3) / 2
    D = min(M, (1.5**4 + 1.4**4) / 2 - 1 - mu**2)
    weights, weighted = [], []
    for i in range(n + 1):
        t = 1 / M + (M - 1 / M) * i / n
        gamma = -0.5 + t * t * D / 8
        B = gamma + t * mu / 6
        coefficient = 1 + M**4 - B
        R = coefficient * z**4 / (r + z * z)
        derivative = coefficient * (4 * z**3 * r + 2 * z**5) / (r + z * z) ** 2
        potential = (
            t * (3.2 + sqrt(192) * z)
            + B * z * z
            + R
            + gamma * log(192 / 256)
            - (r * t) ** 2
        )
        weights.append(exp(potential))
        weighted.append(weights[-1] * ((mu / 6 - t * D / 4) * z - derivative / t))
    actual = s.coefficient(192, ctx.mpf(z), 1 / ctx.sqrt(192), ctx.one)
    assert float(actual) == pytest.approx(
        1 + sum(weighted) / sum(weights) / sqrt(192), abs=1e-12
    )


@pytest.mark.parametrize("raw", [False, True])
def test_stakes_recomputed_at_two_precisions(raw):
    for m, v, xi in [
        (0, None, None),
        (2, None, None),
        (0, 1, 0),
        (0, 1, None),
        (2, 1, None),
    ]:
        path = (0,) * m + (0, 1, -1, -3, 0, 1, 0, 0)
        d = Design(len(path), 1, "0.7", "0.3", c="0.95")
        a, b = [
            adaptive_account(d, 1, pilot=m, v_star=v, xi=xi, dps=k, raw=raw)
            for k in (30, 65)
        ]
        for z in path:
            assert abs(a.next_stake[0] - b.next_stake[0]) < F(1, 10**26)
            assert a.observe(z).done == b.observe(z).done
            if a.state.done:
                break


def test_sharply_concentrated_integral_and_shape_derivatives():
    c = _context(36)
    b = 10**18
    mean = _integral_average(
        c, c.zero, c.one, lambda t: -b * t, lambda t: -b, lambda t: t
    )
    assert abs(mean * b - 1) < c.mpf("1e-28")
    for x in ("-1", "0.5", "1", "2"):
        z = c.mpf(x)
        H, second, _ = _shape(c, z, 15, full=True)
        assert abs(c.diff(lambda t: _shape(c, t, 15, full=True)[2], z) - H) < c.mpf(
            "1e-36"
        )
        assert abs(c.diff(lambda t: _shape(c, t, 15), z) - second) < c.mpf("1e-36")


@pytest.mark.parametrize("raw", [False, True])
def test_edge_accounts_stay_within_cap_and_reserve_uses_past_only(raw):
    c = _context(45)
    cap = c.mpf(".8")
    for beta in (None, c.one):
        edge = _Edge(c, 4, c.mpf("-2"), c.mpf(".98"), cap, raw, beta)
        expected = (
            c.mpf(".04") * (1 if beta is not None else c.mpf(".5")) / c.mpf(".98")
        )
        assert abs(edge.action() - expected) < c.mpf("1e-38")
        for _ in range(4):
            b = edge.action()
            assert 0 <= b <= cap
            edge.settle(b, -c.one)
        edge = _Edge(c, 100, c.mpf("3"), c.mpf(".001"), cap, raw, beta)
        for z in (-1, 3, 50):
            b = edge.action()
            assert 0 <= b <= cap
            edge.settle(b, c.mpf(z))


@pytest.mark.parametrize("raw", [False, True])
def test_all_centered_paths_and_exact_wealth_at_every_prefix(raw):
    d = Design(4, 2, "0.5", "0.2", c="0.9")
    mass = F(0)
    for path in product((-3, 1), repeat=4):
        a = adaptive_account(d, 1, raw=raw)
        wealth = F(1)
        for z in path:
            b = a.next_stake[0]
            assert 0 <= b <= d.c
            wealth *= 1 - b * z if raw else min(2, 1 - b * z)
            s = a.observe(z)
            assert s.wealth[0] <= wealth <= s.wealth[1]
            if s.approved:
                assert d.alpha * wealth >= 1
                mass += F(3 ** path.count(1), 4**4)
                break
    assert 0 < mass <= d.alpha


def test_no_read_after_hit_and_exact_hit_guard_for_continuation():
    d = Design(9, 1, "0.5", "0.2")

    def stream():
        yield -100
        raise AssertionError("read after hit")

    assert verify_adaptive(d, 1, stream()).labels == 1
    a = adaptive_account(d, 1, stop_on_hit=False)
    assert a.observe(-100).approved and a.next_stake == (0, 0)
    assert a.observe(1).wealth == (2, 2)


@pytest.mark.parametrize("raw", [False, True])
def test_negative_band_refines_virtual_history_without_revising_executed_wealth(raw):
    ctx = mp.clone()
    ctx.dps = 390
    z = F(ctx.nstr(-ctx.sqrt(10 * ctx.pi) / 2 + ctx.mpf("1e-231"), 390))
    d = Design(5, 1, "0.5", "0.25", c="0.9", digits=300)
    account = adaptive_account(d, 1, v_star=1, xi=0, raw=raw)
    reference = adaptive_account(d, 1, v_star=1, xi=0, dps=320, raw=raw)
    first = account.next_stake[0]
    value = 1 - first * z
    assert value < 2 and first != reference.next_stake[0]
    actual = account.observe(z)
    assert not actual.approved and actual.wealth[0] <= value <= actual.wealth[1]
    assert not reference.observe(z).approved
    second = account.next_stake[0]
    assert F(58, 10**232) < second < F(59, 10**232)
    assert abs(second / reference.next_stake[0] - 1) < F(1, 10**48)
    actual = account.observe(1)
    assert actual.wealth[0] <= value * (1 - second) <= actual.wealth[1]


def test_virtual_endpoint_still_unresolved_invalidates_the_stream():
    ctx = mp.clone()
    ctx.dps = 450
    z = F(ctx.nstr(-ctx.sqrt(10 * ctx.pi) / 2 + ctx.mpf("1e-400"), 450))
    d = Design(5, 1, "0.5", "0.25", c="0.9", digits=300)
    account = adaptive_account(d, 1, v_star=1, xi=0)
    with pytest.raises(ArithmeticError, match="endpoint unresolved"):
        account.observe(z)
    with pytest.raises(RuntimeError):
        account.observe(0)


def test_precision_context_is_local_and_malformed_observations_invalidate():
    d = Design(16, 1, "0.5", "0.2")
    precision = mp.dps
    a = adaptive_account(d, 1, dps=45)
    assert mp.dps == precision
    with pytest.raises(ValueError):
        a.observe(2)
    with pytest.raises(RuntimeError):
        a.observe(-3)


@pytest.mark.parametrize(
    "args",
    [
        dict(pilot=True),
        dict(pilot=8),
        dict(pilot=-1),
        dict(v_star=0),
        dict(xi=1),
        dict(dps=12),
        dict(raw=1),
    ],
)
def test_invalid_locks(args):
    with pytest.raises((ValueError, TypeError)):
        adaptive_account(Design(8, 1, "0.5", "0.25"), 1, **args)
