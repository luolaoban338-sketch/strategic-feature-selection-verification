"""Select on held-out strategic loss and lock the deployed coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from math import isfinite

from .exact import ExactSegment, _psd, _vector
from .history import ordered
from .risk import worst_segment_risk
from .search import Proposal, RidgePath


@dataclass(frozen=True)
class Selection:
    proposal: Proposal
    model: ExactSegment


def pareto_proposals(proposals):
    """Lock the validation-loss versus feature-count Pareto front.

    Minimize both coordinates. Keep distinct equal optima and sort by
    loss, feature count, subset, penalty and coefficients, in that order.
    Feed only training/validation proposals, before any verification row.
    """
    pool = tuple(ordered(proposals))
    if not pool or any(not isinstance(p, Proposal) for p in pool):
        raise ValueError("expected a nonempty proposal sequence")
    d = len(pool[0].coefficients)
    for p in pool:
        if (
            len(p.coefficients) != d
            or not d
            or len(set(p.subset)) != len(p.subset)
            or any(type(i) is not int or not 0 <= i < d for i in p.subset)
            or p.penalty < 0
            or not all(map(isfinite, (p.score, p.penalty, *p.coefficients)))
        ):
            raise ValueError("incompatible validation proposals")

    def size(p):
        return len(p.subset)

    keep = []
    best = float("inf")
    for _, group in groupby(sorted(pool, key=size), size):
        items = tuple(group)
        score = min(p.score for p in items)
        if score < best:
            keep.extend(p for p in items if p.score == score)
            best = score
    return tuple(
        sorted(
            dict.fromkeys(keep),
            key=lambda p: (p.score, size(p), p.subset, p.penalty, p.coefficients),
        )
    )


def deployed_candidates(proposals):
    """Freeze the stored binary coefficients in the Pareto order for either family."""
    return tuple(
        tuple(Fraction.from_float(float(v)) for v in proposal.coefficients)
        for proposal in pareto_proposals(proposals)
    )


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
    matrices = tuple(
        [[float(q) for q in row] for row in matrix] for matrix in (start, end)
    )

    def objective(b):
        return worst_segment_risk(validation_x, validation_y, b, *matrices)

    path = RidgePath(train_x, train_y)
    proposal = path.select(subsets, penalties, objective)
    b = tuple(Fraction.from_float(float(value)) for value in proposal.coefficients)
    model = ExactSegment(b, b0, epsilon, lower, upper, start, end)
    return Selection(proposal, model)
