"""Analytic checks of population bounds. No data, training or simulation."""
from fractions import Fraction as F

import pytest

from strategic_rc.power import betting_power_ceiling, covered_cost_error


@pytest.mark.parametrize("n,pilot", [(0,0),(10,0),(10,5),(11,11),(10**6,0)])
@pytest.mark.parametrize("gap",[F(1,3), F(1,10**100), F(0)])
def test_ceiling_rounded_up(n,pilot,gap):
    result = betting_power_ceiling(n=n,pilot=pilot,alpha=F(1,20),U=2,c=F(1,2),delta=gap)
    k = n-pilot
    if k <= 11:
        expected = min(F(1),F(1,20)*(1+gap/4)**k)
        assert expected <= F(result) < expected+F(1,10**66)
    elif gap==F(1,3):
        assert result==1
    else:
        assert F(1,20) <= F(result) < F(1,20)+F(1,10**60)


def test_coverage_and_invalid_contracts():
    assert covered_cost_error(alpha=F(1,20),eta=F(1,10))==F(29,200)
    assert covered_cost_error(alpha=F(1,20),eta=0)==F(1,20)
    assert covered_cost_error(alpha=F(1,20),eta=1)==1
    with pytest.raises(ValueError):
        covered_cost_error(alpha=1,eta=0)
    with pytest.raises(ValueError):
        betting_power_ceiling(n=1,pilot=2,alpha=.05,U=1,c=.5,delta=1)
    with pytest.raises(ValueError):
        betting_power_ceiling(n=1,alpha=.05,U=1,c=1,delta=1)
