from fractions import Fraction as F

import numpy as np
import pytest

from strategic_rc.cover import CoverAccount
from strategic_rc.evalues import PredictableUpdate
from strategic_rc.exact import ExactSegment
from strategic_rc.continuum import OffsetRectangle
from strategic_rc.sequential import Account
from strategic_rc.history import Design, StakeHistory
from strategic_rc.stream_batch import score_cover, MODES, _stake, _update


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
    ref = Account(plan,1,raw=True,policy=PredictableUpdate(rule,pilot=0),stop_on_hit=False)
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
