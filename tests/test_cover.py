from itertools import product

import pytest

from strategic_rc.composite import CompositeRaw
from strategic_rc.continuum import OffsetRectangle, verify_continuum
from strategic_rc.cover import CoverAccount, verify_cover
from strategic_rc.exact import ExactSegment
from strategic_rc.history import Design
from strategic_rc.sequential import Account

X = (1, 0)
SEG = ExactSegment([2, 1], [1, 1], 1, X, X, [[0, 0], [0, 0]], [[0, 0], [0, 6]])
BOX = OffsetRectangle([2, 1], [1, 1], 1, X, X, (0, 4), (1, 1))


@pytest.mark.parametrize("model,parts,raw", product([SEG, BOX], [1, 3], [True, False]))
def test_history_and_matching_across_all_cells(model, parts, raw):
    d = Design(9, 2, "0.2", "0.5")
    rows = [(X, y) for y in (0, 1, 6, -9, 2, 4, -4, -1, 8)]
    r = verify_continuum(d, model, rows, parts=parts, raw=raw)
    s = verify_cover(
        d, model, rows, parts=parts, mode="matched_raw" if raw else "historical"
    )
    assert all(
        getattr(s, k) == getattr(r, k)
        for k in ("labels", "peaks", "ceilings", "approved", "done", "pvalue")
    )


@pytest.mark.parametrize("mode", ["historical", "matched_raw", "composite"])
def test_singletons(mode):
    d = Design(20, 10, "0.00001", "0.8")
    r = CoverAccount(d, 1, 1, mode=mode)
    a = (
        CompositeRaw(d, 1)
        if mode == "composite"
        else Account(d, 1, raw=mode == "matched_raw")
    )
    for z in [1, -40, 0, 1, -6, 1, 0, -1, 1, 1] * 2:
        expected = a.observe(z)
        state = r.observe([(z, z)])
        assert (state.peaks[0], state.ceilings[0]) == expected.peak
        assert state.done == expected.done
        if state.done:
            break


def test_composite_all_paths_inside_boxes():
    d = Design(4, 2, "0.0001", "0.4")
    r = CoverAccount(d, 1, 1, mode="composite", depth=2)
    actions = []
    for _ in range(d.n):
        actions.append(r.observe([(-5, 1)]))
    for path in product((-5, 0, 1), repeat=d.n):
        a = CompositeRaw(d, 1, depth=2)
        for z, s in zip(path, actions):
            lo, hi = a.observe(z).peak
            assert s.peaks[0] <= lo <= hi <= s.ceilings[0]


def test_composite_segment_interior_fails_and_early_stop():
    d = Design(4, 1, "0.5", "0.5")
    assert not verify_cover(d, SEG, [(X, 3)] * 4, parts=4, mode="composite").approved

    def pairs():
        yield X, -100
        raise AssertionError("read after joint decision")

    assert verify_cover(d, SEG, pairs(), parts=8, mode="composite").labels == 1


def test_bad_cover_is_terminal():
    d = Design(3, 1, "0.1", "0.1")
    with pytest.raises(ValueError):
        CoverAccount(d, 1, 2, depth=1)
    for row in ([(0, 1)], [(0, 1), (0, 2)], [(0, 1), (1, 0)]):
        a = CoverAccount(d, 1, 2)
        with pytest.raises(ValueError):
            a.observe(row)
        with pytest.raises(RuntimeError):
            a.observe([(-9, -9)] * 2)
