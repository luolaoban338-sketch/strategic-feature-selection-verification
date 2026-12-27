"""Independent finite-law calculations for the asymptotic analysis."""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import log, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from strategic_rc.rates import (
    RateInterval,
    _exp_upper,
    _logs,
    dynamic_terms,
    historical_rate,
    joint_expansion,
    raw_rate,
    check_historical,
    check_raw,
    compare_intervals,
)

SIGN = [(-1, F(3, 4)), (1, F(1, 4))]
ATOM = [(-4, F(1, 10)), (-2, F(1, 5)), (0, F(2, 5)), (1, F(3, 10))]


def _kl(q, p):
    return q * log(q / p) + (1 - q) * log((1 - q) / (1 - p))


def test_dynamic_binary_saddlepoint_and_log_coefficient():
    d = dynamic_terms([(-3, "0.6"), (2, "0.4")])
    # Under the centered measure P(Z=-3) is 2/5.
    assert d.information == pytest.approx(_kl(0.4, 0.6))
    assert d.t == pytest.approx(log(9 / 4) / 5)
    assert d.variance == pytest.approx(6)
    assert d.gamma == -0.5 and d.residual == 0
    assert d.xi == pytest.approx(d.skew / 6)
    first, second, third = d.log_miss_terms(90, F(1, 20))
    assert first == pytest.approx(-90 * d.information)
    assert second == pytest.approx(
        sqrt(90) * d.t * sqrt(6) * NormalDist().inv_cdf(0.95)
    )
    assert third == pytest.approx(-0.5 * log(90))


def test_multilevel_known_tilt():
    # The centered tilted masses are (1/4, 1/2, 1/4) at tilt log 2.
    law = [(-1, F(4, 9)), (0, F(4, 9)), (1, F(1, 9))]
    d = dynamic_terms(law)
    assert d.information == pytest.approx(log(9 / 8))
    assert d.t == pytest.approx(log(2))
    assert d.variance == pytest.approx(0.5)
    assert d.skew == pytest.approx(0, abs=1e-14)
    assert d.residual == pytest.approx(1)
    assert d.gamma == pytest.approx(-0.5 + log(2) ** 2 / 16)
    assert d.xi == pytest.approx(-log(2) / sqrt(2) / 4)


def test_raw_fixed_and_moving_transforms_against_binary_divergence():
    for n in (None, 2, 80, 500):
        args = {} if n is None else dict(n=n, alpha=F(1, 4))
        target = 0 if n is None else log(4) / n
        # A log gain equalling target fixes the required tilted proportion.
        q = (target - log(0.8)) / (log(1.2) - log(0.8))
        expected = 0 if q >= 0.75 else _kl(q, 0.75)
        params = dict(U=1, c="0.5", **args)
        result = raw_rate(SIGN, "0.2", **params)
        interval = check_raw(SIGN, "0.2", **params)
        assert result == pytest.approx(expected, abs=1e-13)
        assert float(interval.lower) == pytest.approx(expected, abs=1e-13)
        assert float(interval.upper) == pytest.approx(expected, abs=1e-13)
    zero = check_raw(SIGN, 0, U=1, c="0.9")
    assert zero.lower == zero.upper == 0 and zero.kind == "raw_fixed"
    assert raw_rate(SIGN, 0, U=1, c="0.9") == 0


def test_raw_certified_interval_contains_high_precision_binary_result():
    with localcontext() as ctx:
        ctx.prec = 90
        a, b = Decimal("0.8").ln(), Decimal("1.2").ln()
        q = -a / (b - a)
        expected = q * (4 * q / 3).ln() + (1 - q) * (4 * (1 - q)).ln()
        out = check_raw(SIGN, "0.2", U=1, c="0.5")
        assert out.lower <= F(expected) <= out.upper
        assert out.upper - out.lower < F(1, 10**16)


def test_raw_zero_drift_and_tiny_bet():
    law = [(-1, F(1, 2)), (F(1, 2), F(1, 2))]
    # Product (1+1)*(1-1/2) = 1. The raw rate is zero exactly.
    out = check_raw(law, 1, U="0.5", c="0.5")
    assert out.lower == 0 and out.upper < F(1, 10**16)
    small = raw_rate(SIGN, F(1, 10**40), U=1, c="0.5")
    assert small == pytest.approx(dynamic_terms(SIGN).information)
    assert raw_rate(SIGN, F(1, 10**40), U=1, c="0.5", n=100, alpha="0.1") == 0


def _binary_integral(r):
    # Independent p. CCXIX formulation. Integrate the log MGF directly in
    # ordinary time, with no energy reparametrization, entropies or dual cells.
    x, w = np.polynomial.legendre.leggauss(100)
    y = 1 / np.sqrt(r + (x + 1) / 2)
    lo, hi = 0, 10
    for _ in range(65):
        t = (lo + hi) / 2
        a, b = 0.75 * np.exp(-t * y), 0.25 * np.exp(t * y)
        if w @ ((b - a) * y / (a + b)) > 0:
            hi = t
        else:
            lo = t
    return -w @ np.log(a + b) / 2


@pytest.mark.parametrize("ratio", [F(1, 10), F(1, 2), 1, 4])
def test_dual_and_primal_enclose_independent_binary_integral(ratio):
    out = historical_rate(SIGN, ratio)
    lo, hi = out.per_total
    exact = _binary_integral(float(ratio))
    assert lo < exact / (1 + ratio) < hi
    bounded = check_historical(SIGN, ratio, out)
    assert bounded.lower < F(float(exact)) < bounded.upper
    assert bounded.upper - bounded.lower < F(1, 5000)
    assert bounded.upper < dynamic_terms(SIGN).information


def test_zero_atom_unequal_squares_and_entropy_accounting():
    out = historical_rate(ATOM, 1)
    report = check_historical(ATOM, 1, out)
    assert 0 < report.lower < report.upper < dynamic_terms(ATOM).information
    assert report.upper - report.lower < F(1, 5000)
    # Use original score units and direct finite-list formulas.
    w = out.primal
    z, p = zip(*ATOM)

    def moment(row):
        return sum(t * x * x for t, x in zip(row, z))

    def entropy(row):
        return sum(t * log(t / mass) for t, mass in zip(row, p) if t)

    v = moment(w.pilot)
    cost = entropy(w.pilot)
    score = 0
    for d, row in zip(w.lengths, w.active):
        next_v = v + d * moment(row)
        score += 2 * d * sum(t * x for t, x in zip(row, z)) / (sqrt(v) + sqrt(next_v))
        cost += d * entropy(row)
        v = next_v
    assert score > 0
    assert cost == pytest.approx(out.upper)
    assert score == pytest.approx(out.primal.score, abs=1e-13)


def test_no_trust_in_supplied_results():
    out = historical_rate(SIGN, 1)
    altered = replace(
        out,
        lower=123.0,
        upper=456.0,
        dual=tuple(replace(cell, value=123.0) for cell in out.dual),
    )
    assert check_historical(SIGN, 1, altered) == check_historical(SIGN, 1, out)
    with pytest.raises(ValueError, match="cover"):
        check_historical(SIGN, 1, replace(out, dual=out.dual[1:]))
    bad = replace(out.primal, active=((1.0, 0.0),) * len(out.primal.active))
    with pytest.raises(ArithmeticError, match="strict"):
        check_historical(SIGN, 1, replace(out, primal=bad))


def test_rate_comparisons_on_both_clocks_do_not_break_ties():
    rate = historical_rate(SIGN, 1)
    hist = check_historical(SIGN, 1, rate)
    raw = check_raw(SIGN, "0.2", U=1, c="0.5")
    assert compare_intervals(hist, raw, pilot_ratio=1) == "historical"
    assert compare_intervals(hist, raw, pilot_ratio=1, immediate=True) == "raw"
    overlap = check_raw(SIGN, "0.0055", U=1, c="0.5")
    assert compare_intervals(hist, overlap, pilot_ratio=1) == "unresolved"
    assert rate.compare(overlap) == "unresolved"
    assert rate.compare(raw) == "historical"
    assert rate.compare(raw, immediate=True) == "raw"


def test_reject_mixed_deadline_transform_and_asymptotic_rate():
    result = historical_rate(SIGN, 1)
    hist = check_historical(SIGN, 1, result)
    fixed = check_raw(SIGN, "0.001", U=1, c="0.5")
    deadline = check_raw(SIGN, "0.001", U=1, c="0.5", n=2, alpha=F(1, 4))
    assert deadline.lower == deadline.upper == 0
    assert deadline.kind == "raw_deadline_transform"
    assert compare_intervals(hist, fixed, pilot_ratio=1) == "raw"
    for bad in (
        deadline,
        hist,
        RateInterval(0, 0),
        0.0,
        check_raw(SIGN, 0, U=1, c="0.5", n=2, alpha=F(1, 4)),
        check_raw(SIGN, "0.2", U=1, c="0.5", n=100, alpha=F(1, 4)),
    ):
        with pytest.raises(ValueError):
            compare_intervals(hist, bad, pilot_ratio=1)
        with pytest.raises(ValueError):
            result.compare(bad)


def test_law_and_clock_are_exact_and_merged_masses_are_compatible():
    result = historical_rate(SIGN, 1)
    hist = check_historical(SIGN, 1, result)
    dup = [(1, F(1, 4)), (-1, F(1, 4)), (-1, F(1, 2))]
    fixed = check_raw(dup, F(1, 5), U=1, c="0.5")
    assert compare_intervals(hist, fixed, pilot_ratio=1) == "historical"
    tiny = F(1, 10**100)
    wrong = [(-1, F(3, 4) + tiny), (1, F(1, 4) - tiny)]
    with pytest.raises(ValueError, match="score laws"):
        compare_intervals(hist, check_raw(wrong, F(1, 5), U=1, c="0.5"), pilot_ratio=1)
    with pytest.raises(ValueError, match="pilot ratio"):
        compare_intervals(hist, fixed, pilot_ratio=1 + tiny)
    with pytest.raises(ValueError, match="pilot ratio"):
        check_historical(SIGN, 1 + tiny, result)
    with pytest.raises(ValueError, match="score law"):
        check_historical(wrong, 1, result)
    with pytest.raises(ValueError):
        compare_intervals(fixed, hist, pilot_ratio=1)


def test_joint_grid_uses_common_observation_law_and_removes_duplicate_tilts():
    rows = [((-1, -2, -1), F(3, 4)), ((1, 2, 1), F(1, 4))]
    report = joint_expansion(rows, n=100, alpha=F(1, 2))
    assert report.occupied == 1
    assert len(report.coordinates[0]) == 1
    assert report.effective_gamma == pytest.approx(-0.5)
    # Same marginal laws, now two independent signs on the common atoms.
    coupled = [((x, y), p * q) for x, p in SIGN for y, q in SIGN]
    a = joint_expansion(coupled, n=100, alpha=F(1, 2), closed=False)
    assert len(a.coordinates[0]) == 2
    assert a.occupied == 2
    assert a.log_sum == pytest.approx(report.log_sum + log(2))
    b = joint_expansion(coupled, n=100, alpha=F(1, 2))
    assert b.occupied == 4
    assert b.log_sum == pytest.approx(a.log_sum + log(2))


def test_exact_log_and_exp_enclosures():
    with localcontext() as ctx:
        ctx.prec = 115
        for x in (
            F(1, 10**80),
            F(1, 17),
            F(1, 2),
            F(1),
            F(5, 4),
            F(2),
            F(100),
            F(10**80),
        ):
            y = Decimal(x.numerator) / x.denominator
            lo, hi = _logs(x)
            assert lo <= F(y.ln()) <= hi
            assert hi - lo < F(1, 10**21)
        for x in (F(-1000), F(-1), F(0), F(1, 100), F(3, 7), F(100), F(1024)):
            y = Decimal(x.numerator) / x.denominator
            assert F(y.exp()) <= _exp_upper(x)


@pytest.mark.parametrize(
    "law",
    [
        [],
        [(0, 1)],
        [(1, 1)],
        [(-1, 1)],
        [(1, "0.5"), (-1, "0.5")],
        [(-1, "0.5"), (2, "0.1")],
        [(-1, 2), (1, -1)],
    ],
)
def test_domain_guards(law):
    with pytest.raises(ValueError):
        dynamic_terms(law)


def test_bad_comparison_inputs():
    with pytest.raises(ValueError):
        historical_rate(SIGN, 0)
    with pytest.raises(ValueError):
        raw_rate(SIGN, 1, U=1, c="0.9")
    with pytest.raises(ValueError):
        check_raw(SIGN, 1, U=1, c="0.9")
    with pytest.raises(ValueError):
        joint_expansion([((-1, 1), "0.75"), ((2,), "0.25")], n=2, alpha="0.05")
    with pytest.raises(ValueError):
        joint_expansion([((-1,), "0.75"), ((2,), "0.25")], n=1, alpha="0.05")
