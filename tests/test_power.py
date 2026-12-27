"""Deterministic formula checks for the deadline analysis. No sampled data."""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from math import ceil, e, exp, expm1, log, log1p, sqrt

import pytest

from strategic_rc.history import Design
from strategic_rc.power import (
    detection_bounds,
    necessary_budget,
    sufficient_budget,
    variance_threshold,
    _variance_root,
)


LAW = dict(alpha=F(1, 20), beta=F(1, 5), U=2, p=2, sigma=3)
DESIGN = dict(n=20000, m=5000, c=F(1, 2))


@pytest.mark.parametrize(
    "p,c,s,U",
    [
        (2, 0.5, 1, 2),
        (1.5, 0.125, 0.75, 10000),
        (1.25, 0.95, 0.5, 1),
        (2, 0.75, 0.125, 10),
    ],
)
def test_direct_manuscript_formulas(p, c, s, U):
    # Independently compute each displayed expression using ordinary math.
    n, m, rho = 20000, 5000, 0.25
    d = detection_bounds(**(DESIGN | LAW | dict(p=p, c=c, s=s, U=U)))
    L = -log(0.05 * (0.2 / 3))
    H = (e + 1) / (rho * (1 - exp(-1)))
    theta = (p - 1) / p
    x = L / n
    radius = max(3 * x**theta, U * L / (c * n))
    C = max(1 / (1 - c) + 1 / rho, H**theta / (1 - c) + H ** (-1 / p) / rho)
    B = ((1 - c) ** (-s) - 1 - s * c) / (s * c * c)
    K = max(1, B * c ** (1 - 2 * theta))
    w = (log(20) + log(15) / s) / ((n - m) * x)
    Cs = max(K + w, K * H**theta + w * H ** (-1 / p))
    refined = max(Cs * 3 * x**theta, K * 3 * x**theta + w * U * x / c)
    sep = (H**theta + H / (1 - c) + 1 / rho) * radius
    for field, expected in dict(
        rho=rho,
        L=L,
        R=e * L,
        H=H,
        x=x,
        C=C,
        radius=radius,
        standard_gap=C * radius,
        B_s=B,
        K_s=K,
        w_s=w,
        C_s=Cs,
        refined_gap=refined,
        separate_gap=sep,
    ).items():
        assert float(getattr(d, field)) == pytest.approx(expected, rel=1e-12)
    assert d.standard_gap < d.separate_gap


def test_operational_threshold_is_independent_of_analysis_and_split():
    d = detection_bounds(**DESIGN, **LAW)
    lock = Design(**DESIGN, alpha=LAW["alpha"], beta=LAW["beta"])
    assert lock.radius[0] < F(d.R) < lock.radius[1]
    for change in [
        dict(s=F(1, 9)),
        dict(p=F(3, 2), sigma=7),
        dict(rho=F(1, 9)),
        dict(m=19000),
        dict(n=50000),
        dict(c=F(9, 10)),
        dict(U=7),
    ]:
        other = detection_bounds(**(DESIGN | LAW | change))
        assert (other.R, other.L) == (d.R, d.L)
    assert d.K_s == 2
    assert float(d.w_s) == pytest.approx(4 / 3)
    assert d.refined_gap <= d.standard_gap


def test_same_binary_alternative_distinguishes_sufficiency_bounds():
    # Manuscript p. 15. L=160 and sqrt(L/n)=.04 up to input rounding.
    options = dict(
        n=100000, m=50000, alpha=15 * D(-160).exp(), beta=F(1, 5), c=F(1, 2), U=1, p=2, sigma=1
    )
    d = detection_bounds(**options, s=F(1, 10))
    assert d.K_s == 1
    assert d.refined_gap < F(1, 4) < d.standard_gap < 1 < d.separate_gap


@pytest.mark.parametrize("p,c,s", [(2, 0.5, 1), (1.5, 0.875, 0.5), (1.25, 0.25, 0.125)])
def test_inverse_moment_remainder_at_clipping_break_and_cap(p, c, s):
    d = detection_bounds(**(DESIGN | LAW | dict(p=p, c=c, s=s)))
    for y in [-1e9, -1.25, -1, -0.75, -0.25, 0.125, c]:
        lhs = expm1(-s * log1p(-max(y, -1))) / s - y
        rhs = float(d.K_s) * abs(y) * min(y * y, 1) ** ((p - 1) / p)
        assert lhs <= rhs * (1 + 1e-13)


def test_small_cap_small_power_and_ambient_decimal_context():
    with localcontext() as ctx:
        ctx.prec = 5
        d = detection_bounds(**(DESIGN | LAW | dict(c=D("1e-100"), s=F(1, 4))))
        assert d.B_s == D("0.625")
        assert d.K_s == 1
        d = detection_bounds(**(DESIGN | LAW | dict(c=D(".75"), s=D("1e-100"))))
        assert float(d.B_s) == pytest.approx((log(4) - 0.75) / 0.75**2)
        assert d.w_s > D("1e99")
        assert ctx.prec == 5


@pytest.mark.parametrize("variance,U", [(0, 2), (1, 2), (1, 10000)])
def test_variance_inversion_via_unsquared_inequalities(variance, U):
    options = DESIGN | dict(alpha=LAW["alpha"], beta=LAW["beta"], U=U)
    threshold = variance_threshold(**options, variance=variance)
    assert threshold.is_finite() and threshold > 0
    for sign in [-1, 1]:
        delta = threshold * (1 + sign * D("1e-14"))
        sigma = (variance + delta**2).sqrt()
        d = detection_bounds(**options, sigma=sigma, p=2)
        assert (delta >= d.refined_gap) == (sign > 0)


def test_empty_and_boundary_variance_certificates():
    assert variance_threshold(n=2, m=1, alpha=0.5, beta=0.5, U=1, c=0.5, variance=0).is_infinite()
    assert _variance_root(D(".25"), D(1), D(3), D(0)) == 4
    assert _variance_root(D(".25"), D(1), D(3), D(1)).is_infinite()


@pytest.mark.parametrize("U,p", [(2, 2), (100000, 2), (2, F(3, 2))])
def test_invert_sufficient_bound_with_integer_pilot(U, p):
    options = LAW | dict(U=U, p=p, c=F(1, 2), rho=F(1, 4))
    required = sufficient_budget(**options, delta=1)
    # Restrict deadlines to multiples of four for this exact pilot ratio.
    n = 4 * ceil(required / 4)
    assert detection_bounds(**options, n=n, m=n // 4).standard_gap <= 1
    assert detection_bounds(**options, n=n - 4, m=n // 4 - 1).standard_gap > 1


@pytest.mark.parametrize("alpha,beta", [(F(1, 20), F(1, 5)), (F(1, 5), F(1, 20))])
def test_converse_both_directed_divergences(alpha, beta):
    result = necessary_budget(**(LAW | dict(alpha=alpha, beta=beta)), delta=F(1, 2))
    a, b = float(alpha), float(beta)
    assert float(result.endpoint) == pytest.approx(log((1 - b) / a) / log1p(0.25))
    forward = (1 - b) * log((1 - b) / a) + b * log(b / (1 - a))
    reverse = a * log(a / (1 - b)) + (1 - a) * log((1 - a) / b)
    q = (sqrt(3) * 0.5 / 3) ** 2
    K = 1.5**2 / (0.5 * (1 - 2 * 0.25))
    assert float(result.moment) == pytest.approx(max(forward, reverse) / (K * q))


def test_converse_locality_and_close_targets():
    assert necessary_budget(**LAW, delta=1).moment is None  # q > q_star
    assert necessary_budget(**(LAW | dict(U=F(1, 10))), delta=F(1, 2)).moment is None
    assert necessary_budget(**LAW, delta=F(3, 4), q_star=F(3, 16)).moment is not None
    tiny = D("1e-50")
    options = LAW | dict(alpha=D(".5"), beta=F(1, 2) - F(tiny))
    result = necessary_budget(**options, delta=F(1, 2))
    assert float(result.moment / tiny**2) == pytest.approx(2 / (9 / 12))


def test_exact_probability_boundaries_before_decimal_conversion():
    # Repeating decimals can round strict equality into the admissible region.
    with pytest.raises(ValueError):
        necessary_budget(**LAW, delta=1, xi=3, q_star=F(1, 3))
    with pytest.raises(ValueError):
        necessary_budget(**(LAW | dict(alpha=F(1, 17), beta=F(16, 17))), delta=1)
    with pytest.raises(ValueError):
        detection_bounds(**DESIGN, **LAW, rho=F(1, 4) + F(1, 10**100))
    q = F(1, 12)
    assert necessary_budget(**LAW, delta=F(1, 2), q_star=q).moment is not None
    assert necessary_budget(**LAW, delta=F(1, 2), q_star=q - F(1, 10**100)).moment is None


@pytest.mark.parametrize(
    "change",
    [
        dict(n=True),
        dict(n=100.0),
        dict(m=0),
        dict(m=20000),
        dict(alpha=0),
        dict(beta=1),
        dict(c=1),
        dict(U=-2),
        dict(sigma=False),
        dict(sigma=float("inf")),
        dict(p=1),
        dict(p=2.1),
        dict(s=0),
        dict(s=1.1),
        dict(rho=0.3),
        dict(rho=0),
    ],
)
def test_invalid_detection_inputs(change):
    with pytest.raises((TypeError, ValueError)):
        detection_bounds(**(DESIGN | LAW | change))


def test_invalid_planning_inputs():
    for change in [
        dict(delta=4),
        dict(alpha=F(4, 5)),
        dict(q_star=0.5),
        dict(xi=1),
        dict(zeta=1),
        dict(delta=-1),
    ]:
        with pytest.raises(ValueError):
            necessary_budget(**(LAW | dict(delta=1) | change))
    with pytest.raises(ValueError):
        sufficient_budget(**LAW, delta=4, rho=0.25, c=0.5)
    with pytest.raises(ValueError):
        sufficient_budget(**LAW, delta=1, rho=0.6, c=0.5)
    with pytest.raises(ValueError):
        variance_threshold(**DESIGN, U=1, alpha=0.5, beta=0.5, variance=-1)
