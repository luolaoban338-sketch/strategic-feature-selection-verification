"""Algebraic interfaces across the proposal lock, exact scores and family rule."""
from fractions import Fraction as F

import numpy as np
import pytest

from strategic_rc.evalues import Plan, verify_segment
from strategic_rc.exact import ExactSegment
from strategic_rc.multiple_test import fixed_sequence
from strategic_rc.risk import worst_segment_risk
from strategic_rc.search import RidgePath


def test_known_diagonal_solution_through_common_cost_approval():
    # For X=I and lambda=1/2, each retained entry is y_j/2.
    path = RidgePath(np.eye(2), [4, 2])
    lo, hi = [[0, 0], [0, 0]], [[0, 0], [0, 4]]
    def held_out(b):
        return worst_segment_risk([[1, 0]], [4], b, lo, hi)

    proposal = path.select([(0, 1), (1,)], [.5], held_out)
    # Common-shift endpoints: (2,6) give max risk 4; (0,4) give 16.
    assert proposal.score == pytest.approx(4)
    assert proposal.subset == (0, 1)
    # Lock a deployed integer representation here, not inside the verifier.
    deployed = tuple(round(v) for v in proposal.coefficients)
    assert deployed == (2, 1)
    lock = ExactSegment(deployed, (1, 1), 1, [1, 0], [1, 0], lo, hi)
    plan = Plan(6, F(1, 4))
    assert lock.curve([1, 0], 2).bounds() == (-1, 1)
    # Static identities, not estimates. No test observations enter any step.
    low = verify_segment(plan, lock, [([1, 0], 2)] * 6, parts=2)
    high = verify_segment(plan, lock, [([1, 0], 50)] * 6, parts=2)
    assert low.labels == 6 and not low.approved
    assert high.labels == 2 and high.approved
    assert fixed_sequence([low.pvalue, high.pvalue], plan.alpha) == ()


def test_exact_design_never_consumes_future_rows_at_a_stop():
    lock = ExactSegment([2], [1], 1, [1], [1], [[0]], [[0]])
    def short_stream():
        yield [1], 30
        yield [1], 30
        raise AssertionError("consumed a postdecision label")
    assert verify_segment(Plan(6, F(1, 4)), lock, short_stream()).approved
