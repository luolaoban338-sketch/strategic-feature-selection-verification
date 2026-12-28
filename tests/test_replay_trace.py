"""Deterministic audit of the optional per-cell replay records."""

from fractions import Fraction as F

import numpy as np
import pytest

from strategic_rc.cover import CoverAccount
from strategic_rc.exact import ExactSegment
from strategic_rc.history import Design
from strategic_rc.stream_batch import MODES, score_cover


PLAN = Design(10, 5, F(1, 20), F(1, 5), digits=16)


def _cells():
    boundary = [0.]*5 + [-2.]*4 + [-.5]
    second = [-4., 0., .25, .5, -1., .5, -2., -.25, 1., -3.]
    return np.array([[boundary, boundary], [np.subtract(second, .25), second]])


def test_trace_reproduces_crossing_and_all_four_reductions():
    records = []
    cells = _cells()
    expected = CoverAccount.replay(PLAN, cells, proxy_sd=.02, enclosures=True)
    values = CoverAccount.replay(PLAN, cells, proxy_sd=.02, enclosures=True, trace=records.append)
    assert [r["cell"] for r in records] == [0, 1]
    for j, r in enumerate(records):
        assert r["modes"] == MODES
        np.testing.assert_array_equal(r["scores"], cells[j])
        assert r["refined"].dtype == bool
        assert np.all(r["lower_before"] <= r["lower"])
        assert np.all(r["lower"] <= r["upper"])
        mask = ~r["refined"]
        np.testing.assert_array_equal(r["lower_before"][mask], r["lower"][mask])
    keys = ("lower", "peak_lower", "upper", "peak_upper")
    for actual, reference, key in zip(values, expected, keys, strict=True):
        np.testing.assert_array_equal(actual, reference)
        np.testing.assert_array_equal(actual, np.minimum.reduce([r[key] for r in records]))
    first = records[0]
    assert first["refined"][2, -1]
    assert first["lower_before"][2, -1] < 20 == first["lower"][2, -1]
    assert first["peak_lower"][2, -1] == 20
    assert first["ons"][0] == .25 and first["eb"][0] == .5
    assert first["static"] == F(19, 20)
    assert first["composite_dyadic"].shape == (4, 2, PLAN.n)
    for name in ("historical", "composite_history"):
        assert np.all(first[name][:, :PLAN.m] == 0.)
        assert np.all(first[name][:, PLAN.m] == .5)
    assert np.all(records[1]["factors"]["historical"] <= 2.)
    assert records[1]["factors"]["matched_raw"][1, -1] > 2.


@pytest.mark.parametrize("cap", [.5, .95])
def test_actions_are_predictable_and_intervals_cover_corner_factors(cap):
    records = []
    cells = _cells()[1:]
    changed = cells.copy()
    changed[:, :, 6:] = -6.
    for source in (cells, changed):
        peaks = CoverAccount.matched_replay(source, cap=cap, proxy_sd=.02, trace=records.append)
        np.testing.assert_array_equal(peaks, records[-1]["peak_lower"][[0, 1, 5]])
    r, other = records
    assert r["static"] == other["static"] == F(str(cap))
    for key in ("ons", "eb", "historical", "composite_history",
                "composite_constant", "composite_dyadic"):
        np.testing.assert_array_equal(r[key][..., :7], other[key][..., :7])
    for name, factors in r["factors"].items():
        bets = r["historical" if name == "matched_raw" else name]
        assert bets.shape == factors.shape
        for pair, limits in zip(bets.reshape(-1, 2, PLAN.n),
                                factors.reshape(-1, 2, PLAN.n), strict=True):
            for t in range(PLAN.n):
                assert pair[0, t] <= pair[1, t]
                for x in r["scores"][:, t]:
                    for b in pair[:, t]:
                        factor = 1 - F(b)*F(x)
                        if name == "historical":
                            factor = min(factor, 2)
                        assert F(limits[0, t]) <= factor <= F(limits[1, t])


def test_callback_has_no_aliases_to_replay_state_or_inputs():
    cells = _cells()
    saved = cells.copy()
    expected = CoverAccount.replay(PLAN, cells, enclosures=True)

    def mutate(record):
        assert record["modes"] == MODES[:1]
        assert not {"eb", "static", "historical", "factors"}.intersection(record)
        for value in record.values():
            if isinstance(value, np.ndarray):
                value.fill(0)

    actual = CoverAccount.replay(PLAN, cells, enclosures=True, trace=mutate)
    np.testing.assert_array_equal(cells, saved)
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(TypeError, match="trace"):
        CoverAccount.replay(PLAN, cells, trace=True)


def test_constant_segment_rejects_nonfinite_outward_rounding():
    epsilon = 2**1024 - 2**971 + 1
    model = ExactSegment((0,), (0,), epsilon, (0,), (1,), ((0,),), ((0,),))
    with np.errstate(all="raise"), pytest.raises(ArithmeticError, match="invalid cost enclosure"):
        score_cover(model, [[0]], [1], 2)
