"""Exact design-constant identities and inequalities. No observations."""
from fractions import Fraction as F

import pytest

from strategic_rc.baselines import _log_bounds, _sqrt_bounds, b9_proxy, direct_plan


def test_certified_logarithm_bracket():
    # Independent decimal enclosures of ln(2) and ln(3), truncated at 60 places.
    ln2 = F(".693147180559945309417232121458176568075500134360255254120680")
    ln3 = F("1.098612288668109691395245236922525704647490557822749451734694")
    assert _log_bounds(F(1)) == (0, 0)
    for x, lo, count in ((2, ln2, 1), (3, ln3, 1), (2**800, 800*ln2, 800)):
        lower, upper = _log_bounds(F(x))
        assert 0 < lower <= upper
        assert lower <= lo + F(count, 10**60) and upper >= lo
        assert (upper - lower)*2**150 <= lower


def test_dyadic_sqrt_and_rounding_direction():
    for x in (F(2), F(1, 7), F(1, 10**800), F(10**800)):
        lo, hi = _sqrt_bounds(x)
        assert 0 < lo <= hi and lo**2 <= x <= hi**2
        assert (hi - lo)*2**100 <= lo
    assert _sqrt_bounds(F(9, 64)) == (F(3, 8), F(3, 8))


def test_alpha_near_one_keeps_nonzero_bet():
    # 1/(m+1) <= log(1+1/m) <= 1/m. Binary64 rounds alpha to one.
    m = 10**80
    plan = direct_plan(4, 1, alpha=F(m, m+1), mode="pair")
    assert plan.mode == "pair" and plan.alpha == F(m, m+1)
    assert 0 < plan.static < F(19, 20)
    assert (1 - F(1, 2**98))**2 / (m+1) <= 2*plan.static**2 <= F(1, m)


@pytest.mark.parametrize("delta", [F(1, 10**400), F(1, 10), F(10**400)])
def test_proxy_encloses_sd_with_no_underflow_or_overflow(delta):
    var = (4*delta**2*F(".35")**2 + 2*F(".01")**2*F(".35")**4) / (101*delta**2)**2
    proxy = b9_proxy(delta)
    assert proxy == b9_proxy(-delta)
    assert var <= proxy**2 <= var*(1 + F(1, 2**100))**2
    bet = direct_plan(3840, proxy).static
    ln_lo, ln_hi = _log_bounds(F(20))
    cap2 = F(19, 20)**2
    assert 0 < bet**2 <= min(cap2, 2*ln_hi/(3840*var))
    assert bet**2 >= (1 - F(1, 2**98))**2 * min(cap2, 2*ln_lo/(3840*var))


def test_design_inputs_reject_invalid_or_inexact_values():
    for value in (0, True, "NaN", 1.0, None):
        with pytest.raises(ValueError):
            b9_proxy(value)
        with pytest.raises(ValueError):
            direct_plan(4, value)
    with pytest.raises(ValueError):
        direct_plan(4, -1)
    for alpha in (0, 1, 0.05):
        with pytest.raises(ValueError):
            direct_plan(4, 1, alpha=alpha)
