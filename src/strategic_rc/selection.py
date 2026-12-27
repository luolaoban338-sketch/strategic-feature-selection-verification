"""Select on held-out strategic loss and lock the deployed coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .exact import ExactSegment, _psd, _vector
from .risk import worst_segment_risk
from .search import Proposal, RidgePath


@dataclass(frozen=True)
class Selection:
    proposal: Proposal
    model: ExactSegment


def select_segment(
    train_x,
    train_y,
    validation_x,
    validation_y,
    *,
    subsets,
    penalties,
    baseline,
    epsilon,
    lower,
    upper,
    start,
    end,
):
    """Choose a proposal without access to verification pairs.

    The deployed coefficients here are the exact values of the stored
    binary64 coefficients, without decimal truncation. The validation
    objective uses binary64. Verification uses rational arithmetic.
    """
    b0 = _vector(baseline)
    start, end = (_psd(matrix, len(b0)) for matrix in (start, end))
    matrices = tuple([[float(q) for q in row] for row in matrix] for matrix in (start, end))

    def objective(b):
        return worst_segment_risk(validation_x, validation_y, b, *matrices)

    path = RidgePath(train_x, train_y)
    proposal = path.select(subsets, penalties, objective)
    b = tuple(Fraction.from_float(float(value)) for value in proposal.coefficients)
    model = ExactSegment(b, b0, epsilon, lower, upper, start, end)
    return Selection(proposal, model)
