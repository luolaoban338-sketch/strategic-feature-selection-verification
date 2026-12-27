"""Analytic checks of the finite-law comparison."""

from fractions import Fraction as F

import pytest

from strategic_rc.finite_law import compare_deadline
from strategic_rc.history import Design
from strategic_rc.oracle import WorkLimitExceeded


def test_passage_vs_terminal_power_with_paid_pilot():
    d = Design(3, 1, "0.25", "0.1")
    # A single -8 clears the raw threshold. Two -8s are needed when clipped.
    # A +1 before -8 leaves raw wealth at 5/2, short of the target.
    r = compare_deadline(d, 1, [(-8, F(1, 3)), (1, F(2, 3))])
    assert r.clipped.power == (F(1, 9),) * 2
    assert r.clipped.mean_labels == (3, 3)
    assert r.matched_raw.power == (F(1, 3),) * 2
    assert r.matched_raw.miss == (F(2, 3),) * 2
    assert r.matched_raw.mean_labels == (F(8, 3),) * 2
    assert r.optimal_clipped_power == F(1, 9)
    assert r.matched_raw.power[0] <= r.optimal_raw_power <= r.immediate_raw_power


def test_accounting_for_unresolved_ties():
    alpha = F(10001, 20000)
    d = Design(3, 1, alpha, "0.2", digits=1)
    r = compare_deadline(d, 1, [(2 * (1 - 1 / alpha), 1)])
    assert r.clipped.mean_labels == (2, 3)
    assert r.clipped.power == (1, 1)
    d = Design(2, 1, alpha, "0.2", digits=1)
    r = compare_deadline(d, 1, [(2 * (1 - 1 / alpha), 1)])
    assert r.clipped.power == (0, 1) and r.optimal_clipped_power == 1


def test_interruption_is_explicit():
    d = Design(10, 1, "0.5", "0.1")
    with pytest.raises(WorkLimitExceeded):
        compare_deadline(d, 1, [(-1, "0.5"), (1, "0.5")], max_visits=1000)
    with pytest.raises(ValueError):
        compare_deadline(d, 1, [(2, 1)])
