"""Exact fixtures for approval, rejection, and recovery after underflow."""
from fractions import Fraction as F

import numpy as np
import pytest

from strategic_rc.cover import CoverAccount
from strategic_rc.history import Design
from strategic_rc.exact import ExactSegment
from strategic_rc.stream_batch import score_cover


def test_from_locked_model_through_approval():
    model = ExactSegment((0,),(0,),F(19,100),(0,),(1,),((0,),),((0,),))
    z = score_cover(model,[[0],[0]],[20,0],4)
    assert (z[:,:,0]==-76.).all()
    assert CoverAccount.replay(design(2),z)[1][0,0]==20.
    near = F(-76)+F(1,2**60)
    with pytest.raises(TypeError):
        CoverAccount.replay(design(2),[[[near,0],[near,0]]])


def cells(scores):
    return np.array([[scores,scores]], dtype=float)


def design(n, cap=F(1,2)):
    return Design(n,n//2,F(1,20),F(1,5),digits=16,c=cap)


@pytest.mark.parametrize("last", [-.5, -.500000000000001, -.49999999999999994])
def test_historical_near_exact_hit(last):
    z = [0.]*5+[-2.]*4+[last]
    p = design(len(z))
    current, peak = CoverAccount.replay(p,cells(z),proxy_sd=.02)
    for row,mode in ((2,"historical"),(3,"matched_raw")):
        acc = CoverAccount(p,1,1,mode=mode)
        for i,x in enumerate(z):
            ref = acc.observe([(F(x),F(x))])
            assert F(float(current[row,i])) <= ref.peaks[0]
            assert (peak[row,i]>=20)==ref.approved
        assert ref.approved == (last<=-.5)


@pytest.mark.parametrize("index,matched", [(0,0),(1,1),(5,2)])
@pytest.mark.parametrize("cap,score", [(.5,-38.),(.95,-20.)])
@pytest.mark.parametrize("direction", [-1,0,1])
def test_one_ulp_either_side_of_approval(index,matched,cap,score,direction):
    x = np.nextafter(score, score+direction)
    z = cells([x,1.])
    curr,peak = CoverAccount.replay(design(2,F(str(cap))),z,proxy_sd=.02)
    paired = CoverAccount.matched_replay(z,cap=cap,proxy_sd=.02)
    assert (peak[index,0]>=20) == (direction<=0)
    assert (paired[matched,0]>=20) == (direction<=0)
    assert F(float(curr[index,0])) <= 1-F(str(cap))*F(float(x))


@pytest.mark.parametrize("direction", [-1,0,1])
def test_no_proxy_ons_preserves_half_cap_start(direction):
    x = np.nextafter(-76., -76.+direction)
    curr,peak = CoverAccount.replay(design(2),cells([x,1.]))
    assert F(float(curr[0,0])) <= 1-F(float(x))/4
    assert (peak[0,0]>=20) == (direction<=0)


def test_static_recovers_after_subnormal_drawdown():
    z = [1.]*250+[-1e120]*3
    p = design(len(z),F(19,20))
    current,peak = CoverAccount.replay(p,cells(z),proxy_sd=.02)
    paired = CoverAccount.matched_replay(cells(z),cap=.95,proxy_sd=.02)
    exact = F(1)
    for i,x in enumerate(z):
        exact *= 1-F(19,20)*F(x)
        assert F(float(current[5,i])) <= exact
        assert (peak[5,i]>=20)==(paired[2,i]>=20)==(exact>=20)
    assert peak[5,-1]>=20 and peak[5,-2]<20


@pytest.mark.parametrize("cap", [F(1,2),F(19,20)])
def test_same_cap_accounts_and_cell_minima(cap):
    z = [0.,-.04,-.5,-2.,.7,-3.,-4.]*8
    p = design(len(z),cap)
    x = np.stack([cells(z)[0],cells(z[::-1])[0]])
    cur,peak = CoverAccount.replay(p,x,proxy_sd=.02,static_cap=cap)
    np.testing.assert_array_equal(peak[[0,1,5]],
        CoverAccount.matched_replay(x,cap=float(cap),proxy_sd=.02))
    for row,mode in ((2,"historical"),(3,"matched_raw"),(4,"composite")):
        acc = CoverAccount(p,1,2,mode=mode)
        for t,vec in enumerate(x.transpose(2,0,1)):
            ref = acc.observe([tuple(F(float(a)) for a in pair) for pair in vec])
            assert (peak[row,t]>=20) == ref.approved
            assert peak[row,t] == pytest.approx(float(min(ref.peaks)),rel=1e-10)
            if ref.done:
                break


def test_certain_past_is_independent_of_future_rescue():
    z = [0.]*5+[-2.]*4+[-.5,1.,1.]
    a,b = [CoverAccount.replay(design(len(z)),cells(seq),proxy_sd=.02)
           for seq in [z, z[:-2]+[-1e160,-1e160]]]
    for u,v in zip(a,b):
        np.testing.assert_array_equal(u[:,:-2],v[:,:-2])
