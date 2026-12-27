"""Exact bounds for displayed proof constants. No sampled observations."""
from fractions import Fraction as F

from strategic_rc.baselines import _log_bounds, _sqrt_bounds


def _exp_lower(x, terms=96):
    """For x>=0 every omitted Taylor term is nonnegative."""
    assert x >= 0
    value = term = F(1)
    for i in range(1, terms+1):
        term *= F(x)/i
        value += term
    return value


def test_radius_margins_and_nonvacuity_threshold():
    ln2 = _log_bounds(F(2))[1]
    assert _log_bounds(F(11, 4))[0] > 1  # e - 1 - 11/4 < -1
    assert F(".75")*F("2.75")-6*(1-1/_exp_lower(F(".75"))) < -1
    assert 4*ln2-2 < F(".78") and (2*ln2)**2 < F("1.93")
    assert _sqrt_bounds(12*F("1.93"))[1]+4*ln2/3 < F("5.74")
    assert F(".78")*6 + F("5.74") + 1 + ln2/6 < 12
    assert 31**2*11 == 10571 > 1919


def test_checkpoint_selector_tail_inequalities():
    m = 1919
    assert F(".003")/F(".16")**2 < F(".12")
    assert m*F(".70")*F("1.25")**2/64 > F("30.25")
    assert 2*m*F(".18")**2 > 20 and 1/_exp_lower(20) < F(".000003")
    high = (_sqrt_bounds(F(".0354"))[1]
            + F("1.1")*_sqrt_bounds(F("1.18"))[1]+F(".3025"))
    assert m*high**2/256 < F("21.3")
    assert 1 + F("1.1")/_sqrt_bounds(F("1.16"))[0] < F("2.03")
    assert m*(F("2.03")/8)**2*F(".003") < F(".371")
    x = F("8.95")
    assert 1/_exp_lower(x*x/(2*(F(".371")+x/3))) < F(".000007")


def test_checkpoint_suffix_and_both_static_witnesses():
    a = F(1, 16)
    assert (6-8*a+3*a*a)/(1-a)**3 < 7
    assert 6*a*F(".02")+28*a*a*(F(".01")+F(".3025")*F(".02")) < F(".00926")
    assert 3*a-7*a*a*(4+6*F(".18")+F(".3025")) > F(".0403")
    assert F(".259")**2 > F(1, 15)
    log_bound = (-F(".030")+7*F(".0354")/256+F(".00926")**2/(4*F(".0403"))
                 +3*F(".259")*F(".55")/176)
    assert log_bound < -F(".026")
    assert F(".00001")+352*1280**3/_exp_lower(1300*F(".026")) < F(".003")
    assert F(".86")+F(".87")*(F(".43")**2+F(".003")-F("1.18")) < 0
    assert F(".18")+F(".003")/(4*F(".16")) < F(".185")
    assert F("1.185")**2/20 < F(".071")
    assert 621*F(".997")-193 > 420
