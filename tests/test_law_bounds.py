from fractions import Fraction as F
from itertools import product

import pytest
from strategic_rc.finite_law import compare_deadline
from strategic_rc.history import Design
from strategic_rc.law_bounds import cells_from_cdf, deadline_bounds
from strategic_rc.oracle import WorkLimitExceeded, optimal_deadline

D = Design(3, 1, "0.25", "0.2")
LAW = ((-8, F(1, 3)), (1, F(2, 3)))


def test_singletons_vs_full_tree():
    known = compare_deadline(D, 1, LAW)
    r = deadline_bounds([(z, z, p) for z, p in LAW], design=D, U=1, fixed="0.5")
    assert r.historical == known.clipped
    assert r.matched_raw == known.matched_raw
    assert r.fixed_raw == known.matched_raw
    assert r.best_clipped == (known.optimal_clipped_power,) * 2
    assert r.best_raw == (known.optimal_raw_power,) * 2
    assert r.ranking == "fixed_raw" and r.unassigned_path_mass == 0


@pytest.mark.parametrize("immediate", [True, False])
def test_all_joint_extremes_and_interior(immediate):
    cells = ((-10, -3, F(1, 3)), (-1, 1, F(2, 3)))
    r = deadline_bounds(cells, design=D, U=1, fixed="0.3", immediate=immediate)
    for z, w in product((-10, -6, -3), (-1, 0, 1)):
        law = [(z, F(1, 3)), (w, F(2, 3))]
        exact = compare_deadline(D, 1, law)
        for a, b in ((r.historical, exact.clipped), (r.matched_raw, exact.matched_raw)):
            assert a.power[0] <= b.power[0] <= b.power[1] <= a.power[1]
            assert (
                a.mean_labels[0]
                <= b.mean_labels[0]
                <= b.mean_labels[1]
                <= a.mean_labels[1]
            )
        for mode, bounds in (("raw", r.best_raw), ("clipped", r.best_clipped)):
            truth = optimal_deadline(
                law,
                n=3,
                m=0 if immediate else 1,
                alpha=D.alpha,
                c=D.c,
                U=1,
                multiplier=mode,
            )
            assert bounds[0] <= truth.power <= bounds[1]


def test_tail_omission_does_not_renormalize_away_missed_paths():
    z = deadline_bounds([(1, 1, "0.9")], design=D, U=1, fixed="0.2")
    assert z.historical.power == (0, F(271, 1000))
    assert z.best_raw == (0, F(19, 100))
    assert z.ranking == "unresolved"
    assert deadline_bounds([], design=D, U=1, fixed=0).historical.power == (0, 1)


def test_interval_interest_at_nonconstant_stakes():
    d = Design(10, 8, "0.85", "0.9")
    envelope = deadline_bounds([(-3, -1, 1)], design=d, U=1, fixed="0.3")
    assert envelope.historical.power[0] <= envelope.historical.power[1]
    for a in (-3, -2, -1):
        actual = compare_deadline(d, 1, [(a, 1)])
        assert (
            envelope.historical.power[0]
            <= actual.clipped.power[0]
            <= envelope.historical.power[1]
        )


def test_continuous_uniform_and_mass_at_first_cut():
    def exact(x):
        p = (x + 6) / 7
        return p, p

    cells = cells_from_cdf([-6, -3, -1, 1], exact)
    assert [p for _, _, p in cells] == [F(3, 7), F(2, 7), F(2, 7)]
    r = deadline_bounds(cells, design=D, U=1, fixed=0)
    assert r.ranking == "historical" and r.historical.power[0] >= F(9, 49)
    cells = cells_from_cdf([-8, 1], lambda x: (F(1, 3),) * 2 if x < 1 else (1, 1))
    assert cells == ((-8, 1, F(2, 3)),)


def test_tie_and_work_guard():
    assert deadline_bounds([(1, 1, 1)], design=D, U=1, fixed=0).ranking == "tie"
    with pytest.raises(ValueError):
        cells_from_cdf([0, 1], lambda x: (1 - x, 1 - x))
    with pytest.raises(ValueError):
        deadline_bounds([(0, 1, 1), (-3, -2, 1)], design=D, U=1, fixed=0)
    with pytest.raises(WorkLimitExceeded):
        deadline_bounds([(1, 1, 1)], design=D, U=1, fixed=0, max_visits=1)
