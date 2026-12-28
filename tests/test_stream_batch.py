from fractions import Fraction as F
from math import log, sqrt

import numpy as np
import pytest

from strategic_rc.cover import CoverAccount
from strategic_rc.evalues import PredictableUpdate
from strategic_rc.exact import ExactSegment
from strategic_rc.continuum import OffsetRectangle
from strategic_rc.sequential import Account
from strategic_rc.history import Design, StakeHistory
from strategic_rc.stream_batch import score_cover, MODES, _stake, _update, resolve_family_value


@pytest.mark.parametrize("rectangle",[True,False])
def test_exact_cost_extrema_covered(rectangle):
    fields = ((F(-3,7),2),(F(3,4),1),F(1,100),(-1,-2),(2,3))
    if rectangle:
        model = OffsetRectangle(*fields,(0,3),(0,1))
    else:
        model = ExactSegment(*fields,((0,0),(0,0)),((2,1),(1,1)))
    x = np.array([[-1.,-2.],[.5,.7],[1.2,3.]])
    y = np.array([0.,-1.7,1.e6])
    intervals = score_cover(model,x,y,4)
    exact = model.score_cells if rectangle else model.contrast_cells
    for k,(row,v) in enumerate(zip(x,y)):
        for z,(lo,hi) in zip(intervals[:,:,k],exact(tuple(map(F,row)),F(v),4),strict=True):
            assert F(z[0])*model.U<=lo<=hi<=F(z[1])*model.U
    with pytest.raises(ValueError):
        score_cover(model,x+4,y,4)


@pytest.mark.parametrize("mode,index",[("historical",2),("matched_raw",3),("composite",4)])
def test_cover_replay_against_exact(mode,index):
    plan = Design(80,40,F(1,20),F(1,5))
    ref = CoverAccount(plan,1,2,mode=mode)
    vals = np.random.default_rng(112).uniform(-.9,.7,(2,80))
    vals[:,0:28:2] = -11.
    vals[:,45:57] = -4.
    rows = np.stack([vals-.01,vals],axis=1)
    _,peaks = CoverAccount.replay(plan,rows,proxy_sd=1)
    for i,row in enumerate(rows.transpose(2,0,1)):
        state = ref.observe([tuple(map(F,z)) for z in row])
        assert peaks[index,i]==pytest.approx(float(min(state.peaks)),rel=1e-9)
        assert state.approved == (peaks[index,i]>=20)
        if state.done:
            break


@pytest.mark.parametrize("mode,index", [("historical", 2), ("matched_raw", 3)])
def test_large_pilot_score_preserves_crossing(mode, index):
    plan = Design(80, 40, F(1, 20), F(1, 5), digits=16)
    z = [-1e10] + [.1]*39 + [-1.]*40
    _, peaks = CoverAccount.replay(plan, np.array([[z, z]]), proxy_sd=.02)
    ref = CoverAccount(plan, 1, 1, mode=mode)
    for i, value in enumerate(z):
        state = ref.observe([(F(value), F(value))])
        assert peaks[index, i] == pytest.approx(float(state.peaks[0]), rel=1e-12)
        if state.done:
            break
    assert state.approved and state.labels == 48
    assert np.flatnonzero(peaks[index] >= 20)[0] + 1 == state.labels


@pytest.mark.parametrize("radius", [2., 2.5, 4.25])
@pytest.mark.parametrize("reverse", [False, True])
def test_directed_tail_and_stake_bounds(radius, reverse):
    # More values than slots, ties at the cutoff, zero, and extreme scales.
    values = [0., 1e10, 1e-200, .1, 3., 3., 3., 5., 1e20, 1., 1e10, 1e-8]
    k = int(radius) + 1
    lo, hi = np.zeros(k), np.zeros(k)
    small = large = 0.
    ref = StakeHistory(F(1, 2), (F(radius), F(radius)))
    squares = []
    for z in reversed(values) if reverse else values:
        ref.add(F(z))
        squares.append(F(z)**2)
        exact_tail = sum(sorted(squares, reverse=True)[k:])
        small = _update(small, lo, z, False)
        large = _update(large, hi, z, True)
        assert F(small) <= exact_tail <= F(large)
        lower = _stake(large, hi, radius, False)
        upper = _stake(small, lo, radius, True)
        a, b = ref.bounds()
        assert F(lower) <= a <= b <= F(upper)
        assert lower == pytest.approx(upper, rel=1e-12, abs=0)


@pytest.mark.parametrize("rule,index",[("ons_raw",0),("empirical_bernstein",1)])
def test_running_stakes_and_causality(rule,index):
    plan = Design(60,30,F(1,20),F(1,5),digits=20)
    ref = Account(plan,1,raw=True,
                  policy=PredictableUpdate(rule,pilot=0,proxy_sd=F(.8)),stop_on_hit=False)
    x = np.array([-.5,.4,.75,-6.,-.1]*12)
    cells = np.array([[x,x]])
    current,peak = CoverAccount.replay(plan,cells,proxy_sd=.8)
    assert current.shape==(len(MODES),len(x))
    for i,z in enumerate(x):
        state = ref.observe(F(z))
        assert current[index,i]==pytest.approx(float(state.wealth[0]),rel=1e-10)
    cells[:,:,38:] = .6
    again = CoverAccount.replay(plan,cells,proxy_sd=.8)
    for a,b in zip((current,peak),again):
        np.testing.assert_array_equal(a[:,:38],b[:,:38])
    cells[0,1,-1] = 1.01
    with pytest.raises(ValueError):
        CoverAccount.replay(plan,cells)


@pytest.mark.parametrize("cap", [F(1,2), F(19,20)])
@pytest.mark.parametrize("sd", [.02, 2., 1.e-12])
def test_locked_first_action_curvature_and_residuals(cap,sd):
    plan = Design(12,6,F(1,20),F(1,5),c=cap,digits=16)
    x = [1.e-13 if sd < 1.e-9 else .01,-2.] + [0.]*10
    cells = np.array([[x,x]])
    records = []
    full = CoverAccount.replay(plan,cells,proxy_sd=sd,enclosures=True,trace=records.append)
    single = CoverAccount.replay(plan,cells,proxy_sd=sd,enclosures=True,ons_only=True)
    for a,b in zip(full,single,strict=True):
        np.testing.assert_array_equal(a[:1],b)
    r = records[0]
    expected = min(float(cap),sqrt(2*log(20)/plan.n)/sd)
    a = r["ons"][0]
    assert a == r["eb"][0] == pytest.approx(expected,rel=1.e-14)
    assert F(a) <= r["initial_rate"] == r["static"] < F(np.nextafter(a,np.inf))
    assert np.all(r["lower"][[0,1],0] == r["lower"][5,0])
    g = -x[0]/(1-a*x[0])
    prior = max(16*sd**2/(1-a)**2,1.e-12)
    assert r["ons"][1] == pytest.approx(max(0,a+g/(prior+g*g)),abs=1.e-14)
    v = sd**2 + x[0]**2 + (x[1]-x[0])**2
    eb = min(float(cap),sqrt(2*log(20)*3/(plan.n*v)))
    assert r["eb"][2] == pytest.approx(eb,rel=1.e-14)


@pytest.mark.parametrize("row,name", [(0,"ons"),(1,"eb")])
@pytest.mark.parametrize("peaks", [True,False])
def test_family_recheck_uses_locked_prior_and_same_full_horizon(row,name,peaks):
    plan = Design(6,3,F(1,20),F(1,5),c=F(19,20),digits=16)
    x = np.array([-.25,.5,-1.,.2,0.,1.])
    cells = np.array([[x,x],[x-.5,x-.125]])
    records = []
    CoverAccount.replay(plan,cells,proxy_sd=2.,trace=records.append)
    for t in range(plan.n):
        values = []
        for record in records:
            w = best = F(1)
            for i in range(t+1):
                a = F(record[name][i]) if i else record["initial_rate"]
                w *= 1-a*F(record["scores"][1,i])
                best = max(best,w)
            values.append(best if peaks else w)
        found = resolve_family_value(plan,cells[:,:,:t+1],row,t,peaks=peaks,proxy_sd=2.)
        assert found == min(values)


@pytest.mark.parametrize("sd", [0.,-1.,np.inf,np.nan,True])
def test_invalid_locked_sd_rejected_before_replay(sd):
    plan = Design(2,1,F(1,20),F(1,5))
    cells = np.zeros((1,2,2))
    with pytest.raises((TypeError,ValueError)):
        CoverAccount.replay(plan,cells,proxy_sd=sd)
    with pytest.raises((TypeError,ValueError)):
        resolve_family_value(plan,cells,0,0,peaks=True,proxy_sd=sd)


def test_mismatched_static_cap_rejected():
    plan = Design(2,1,F(1,20),F(1,5),c=F(1,2))
    with pytest.raises(ValueError,match="match"):
        CoverAccount.replay(plan,np.zeros((1,2,2)),proxy_sd=.02,static_cap=F(19,20))
