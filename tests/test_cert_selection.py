"""Algebraic fixtures for the training lock and validation budget ranking."""

from dataclasses import FrozenInstanceError
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from strategic_rc.power import sufficient_budget
from strategic_rc.preprocessing import LockedClip
from strategic_rc.search import RidgePath
from strategic_rc.selection import (
    _box_lower_bound, certifiable_candidates, rank_for_budget, select_certifiable_segment,
)


def test_training_lock_is_immutable_and_applies_before_the_strategic_shift():
    x = np.array([[-4, 1], [-2, 1], [0, 1], [2, 1], [4, 1]], float)
    lock = LockedClip.fit(x, q=(.25, .75), expansion=.25)
    x[:] = np.nan
    assert lock.lower == (-3, 1) and lock.upper == (3, 1)
    with pytest.raises(FrozenInstanceError):
        lock.lower = (-100, 1)
    raw = [[1e200, -9], [-1e200, 7], [.1, 1]]
    np.testing.assert_equal(lock.transform(raw), [[3, 1], [-3, 1], [.1, 1]])
    assert lock.row(raw[2]) == (F.from_float(.1), 1)
    assert raw[1][0] == -1e200
    choice = select_certifiable_segment(
        lock.transform([[1, 1]]), [1], lock.transform([[8, 0]]), [4],
        subsets=[(0,)], penalties=[0], tau=4, baseline=[0, 0], epsilon=1,
        lower=lock.lower, upper=lock.upper, start=[[0, 0], [0, 0]], end=[[1, 0], [0, 0]],
    )
    # The mapped input is 3. The strategic prediction is 3 + 1 = 4.
    assert choice.model.raw_contrast(lock.row(raw[0]), 4, 1) == -32
    assert choice.D == 4 and choice.U == 32


def test_physical_box_snapshot_and_invalid_clip_inputs():
    left = [-.1]
    clip = LockedClip(left, [1])
    left[0] = -9
    assert clip.row([-1]) == clip.lower == (F.from_float(-.1),)
    for x in ([], [1, 2], [np.inf], [np.nan], [[1]]):
        with pytest.raises(ValueError):
            clip.row(x)
    for lo, hi in (([2], [1]), ([0], [1, 2]), ([], []), ([0], [np.inf])):
        with pytest.raises(ValueError):
            LockedClip(lo, hi)
    for kw in (dict(expansion=-1), dict(q=(.1, .1)), dict(q=(0, 2)), dict(q=[.9])):
        with pytest.raises(ValueError):
            LockedClip.fit([[1]], **kw)


def test_radius_is_exact_and_paired_validation_has_an_interior_worst_cost():
    kw = dict(
        train_x=[[1, 0]], train_y=[1], validation_x=[[1, 0], [1, 0]], validation_y=[3, -1],
        subsets=[(0,)], penalties=[0], baseline=[0, 1], epsilon=1, lower=[0, -1], upper=[1, 1],
        start=[[0, 0], [0, 0]], end=[[1, 0], [0, 4]],
    )
    choice = select_certifiable_segment(tau=4, **kw)
    # Extremize x0 - x1 - 3t independently over box vertices and endpoints.
    assert choice.D == max(abs(x-y-3*t) for x, y, t in product([0, 1], [-1, 1], [0, 1]))
    assert choice.U == choice.model.U == 32
    assert not certifiable_candidates(taus=[4-F(1, 2**100)], **kw)
    assert choice.proposal.score == 5 and choice.gap == 3
    assert choice.paired_gap == pytest.approx(6-64/31)
    assert (choice.score_std, choice.score_rms) == pytest.approx((20, 29), rel=1e-14)


def test_rms_extremum_inside_segment_and_zero_centered_variance():
    entry = select_certifiable_segment(
        [[1]], [1], [[.5]], [1], subsets=[(0,)], penalties=[0], baseline=[0],
        epsilon=1, lower=[0], upper=[1], start=[[0]], end=[[1]], tau=2,
    )
    # Z(t) = (t - 1/2)^2 - 2. RMS peaks at 1/2 despite its constant sample.
    assert entry.score_std == 0
    assert entry.score_rms == pytest.approx(2)
    assert entry.paired_gap == entry.gap == 1.75
    expected = sufficient_budget(alpha=.05, beta=.2, c=.5, rho=.5, U=8,
                                 p=2, sigma=2, delta=1.75)
    assert entry.n_req == float(expected)


def simple(**options):
    return dict(dict(train_x=[[1]], train_y=[1], validation_x=[[1]], validation_y=[1],
                     subsets=[(0,)], penalties=[0, 1], baseline=[0], epsilon=1,
                     lower=[0], upper=[100], start=[[0]], end=[[0]]), **options)


def test_budget_ranking_and_duplicate_thresholds_use_direct_constrained_fits(monkeypatch):
    calls = []
    direct = RidgePath.direct

    def count(self, cols, penalty):
        calls.append((cols, penalty))
        return direct(self, cols, penalty)

    monkeypatch.setattr(RidgePath, "direct", count)
    selected = certifiable_candidates(taus=iter([100, 101, 60, 60, 1]),
                                      **simple(subsets=iter([(0,)]), penalties=iter([0, 1])))
    assert len(calls) == len(set(calls)) == 2
    low, high = selected
    assert (low.tau, high.tau) == (60, 100)
    assert low.proposal.score > high.proposal.score
    assert low.n_req < high.n_req and low.U < high.U
    assert low.proposal.penalty == 1 and high.proposal.penalty == 0


def test_empty_queue_is_explicit_and_zero_span_retains_operational_scale():
    assert not certifiable_candidates(taus=[100], **simple(validation_y=[0]))
    with pytest.raises(ValueError, match="positive-gap"):
        select_certifiable_segment(tau=0, **simple())
    zero = select_certifiable_segment(tau=0, **simple(subsets=[()]))
    assert zero.D == zero.U == 0 and zero.model.U == 1


def test_box_boundary_matches_the_exact_stream_input():
    # The stored 0.1 lies strictly above the rational 1/10.
    with pytest.raises(ValueError, match="locked feature map"):
        certifiable_candidates(taus=[100], **simple(
            train_x=[[.1]], validation_x=[[.1]], upper=["0.1"]))


@pytest.mark.parametrize("tau", [np.inf, np.nan, -1, -0.01])
def test_reject_invalid_radius(tau):
    with pytest.raises(ValueError):
        certifiable_candidates(taus=[tau], **simple())


@pytest.mark.parametrize("change", [
    {"epsilon": 0}, {"end": [[-1]]}, {"lower": [2]}, {"validation_y": []},
    {"subsets": [[1]]}, {"train_x": [[-1]]}, {"validation_x": [[101]]},
    {"penalties": []}, {"validation_y": [np.nan]}, {"penalties": [-1]},
    {"alpha": 0}, {"beta": 1}, {"rho": .6}, {"c": 1},
])
def test_reject_invalid_search_without_silent_abstention(change):
    with pytest.raises(ValueError):
        certifiable_candidates(taus=[1], **simple(**change))


def test_budget_switches_risk_order_with_locked_winners():
    opts = simple(taus=[60, 100], c=F(19, 20))
    low, high = certifiable_candidates(**opts)
    assert high.proposal.score < low.proposal.score
    for w in (low, high):
        proxy = np.log(100.) * max(float(w.model.U) / (.95*w.gap), 2*(w.score_rms/w.gap)**2)
        assert w.n_eff == pytest.approx(proxy)
        assert w.n_eff < w.n_req
    threshold = int(np.ceil(high.n_eff / .85))
    for budget, want in [(1, low), (threshold-1, low), (threshold, high)]:
        assert certifiable_candidates(budget=budget, **opts)[0] == want
        assert rank_for_budget([high, low], np.int64(budget))[0] == want


@pytest.mark.parametrize("budget", [0, -2, True, .5, "100", np.nan])
def test_budget_validation_even_on_empty_queue(budget):
    with pytest.raises(ValueError, match="budget"):
        certifiable_candidates(taus=[0], budget=budget, **simple())


def test_shared_grid_rechecks_exact_radius_after_inclusive_screen():
    opts = simple()
    train = RidgePath(opts["train_x"], opts["train_y"])
    pool = train.grid(opts["subsets"], opts["penalties"])
    scores = (pool[:, 0]-1)**2
    for tau in (F(100) - F(1, 2**100), F(100)):
        choices = certifiable_candidates(taus=[tau], _grid=(pool, scores), **opts)
        assert choices[0].D <= tau
        assert choices[0].proposal.penalty == (0 if tau == 100 else 1)


def test_box_screen_is_conservative_against_all_vertices():
    lo = tuple(map(F, (1., -.1, -3., .4)))
    hi = tuple(map(F, (1., .7, -.8, .9)))
    b0 = tuple(map(F, (.78, .05, -.34, .08)))
    vertices = list(product(*zip(lo, hi)))
    grid = np.array(list(product([-.7, -.1, 0., .08, .7], repeat=4)))
    lower = _box_lower_bound(grid, b0, lo, hi)
    for row, bound in zip(grid, lower):
        diff = [F(b)-v for b, v in zip(row, b0)]
        maximum = max(abs(sum(v*x for v,x in zip(diff, corner))) for corner in vertices)
        assert F(bound) <= maximum
        assert float(bound) == pytest.approx(float(maximum), abs=1e-14)
