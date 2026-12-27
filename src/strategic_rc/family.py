"""One locked family of predictors, one fresh stream, shared PSD costs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F

from .exact import ExactSegment, SegmentCover, _psd, _vector, as_fraction
from .history import Design, ordered
from .multiple_test import fixed_sequence, holm
from .sequential import Account


@dataclass(frozen=True)
class FamilyState:
    labels: int
    pvalues: tuple[F, ...]
    approved: tuple[int, ...]
    done: bool
    # One row per candidate, one column per cost.
    local_pvalues: tuple[tuple[F, ...], ...]
    pvalue_lower: tuple[F, ...]
    unresolved: tuple[int, ...]


def _common_bound(group):
    # A zero-exposure singleton has the fallback U=1. Delay that fallback
    # until the exposure vanishes across the entire candidate's cost set.
    exposure = max(SegmentCover(model, 1, "common").exposure(0) for model in group)
    eps = group[0].epsilon
    return (1 + eps) * exposure**2 / eps if exposure else F(1)


class FamilyVerifier:
    """Prepare all local accounts before receiving any verification pairs.

    design.alpha is the family error level. For Holm use alpha/J as the
    local *design* level. Always apply the chosen family rule at alpha.
    Allocate design.beta across all candidate-cost pairs for joint planning.
    A fixed order tests predecessors first but monitors every score from
    the outset. This permits reuse of one paid row without retroactive bets.
    """

    def __init__(
        self,
        design: Design,
        *,
        baseline,
        candidates,
        epsilon,
        lower,
        upper,
        costs,
        procedure="holm",
        raw=False,
        policy=None,
    ):
        if not isinstance(design, Design):
            raise TypeError("expected a Design")
        if procedure not in ("holm", "fixed_sequence"):
            raise ValueError("unknown family procedure")
        self._rule = holm if procedure == "holm" else fixed_sequence
        b0 = _vector(baseline)
        d = len(b0)
        self._candidates = tuple(_vector(b, d) for b in ordered(candidates))
        matrices = tuple(_psd(g, d) for g in ordered(costs))
        j, g = len(self._candidates), len(matrices)
        if not j or not g:
            raise ValueError("expected a nonempty family and nonempty cost set")
        lo, hi = _vector(lower, d), _vector(upper, d)
        self._models = tuple(
            tuple(ExactSegment(b, b0, epsilon, lo, hi, G, G) for G in matrices)
            for b in self._candidates
        )
        self._design = design
        self._local = replace(
            design,
            alpha=design.alpha / (j if procedure == "holm" else 1),
            beta=design.beta / (j * g),
        )
        self._bounds = tuple(_common_bound(group) for group in self._models)
        self._accounts = tuple(
            tuple(
                Account(self._local, U, raw=raw, policy=policy, stop_on_hit=False) for _ in matrices
            )
            for U in self._bounds
        )
        ones = (F(1),) * j
        self._state = FamilyState(0, ones, (), False, ((F(1),) * g,) * j, ones, ())
        self._invalid = False

    @property
    def local_design(self):
        return self._local

    @property
    def bounds(self):
        """Simultaneous upper bound U per candidate."""
        return self._bounds

    @property
    def state(self):
        if self._invalid:
            raise RuntimeError("verification invalidated")
        return self._state

    @property
    def next_stakes(self):
        if self.state.done:
            return ()
        return tuple(tuple(a.next_stake for a in group) for group in self._accounts)

    def observe(self, x, y):
        previous = self.state
        if previous.done:
            raise RuntimeError("family already stopped")
        self._invalid = True
        x = _vector(x, len(self._candidates[0]))
        y = as_fraction(y)
        # ExactSegment.curve stores -Z/U for the specific singleton cost.
        # Recover Z before applying the common cap of the candidate.
        scores = tuple(
            tuple(-model.U * model.curve(x, y).constant for model in group)
            for group in self._models
        )
        local = tuple(
            tuple(a.observe(z).pvalue for a, z in zip(group, row))
            for group, row in zip(self._accounts, scores)
        )
        pvalues = tuple(max(row) for row in local)
        approvals = self._rule(pvalues, self._design.alpha)
        t = previous.labels + 1
        done = t == self._design.n or len(approvals) == len(pvalues)
        lower = tuple(max(1 / a.state.peak[1] for a in group) for group in self._accounts)
        possible = self._rule(lower, self._design.alpha)
        unresolved = tuple(i for i in possible if i not in approvals)
        self._state = FamilyState(t, pvalues, approvals, done, local, lower, unresolved)
        self._invalid = False
        return self._state


def verify_family(design, rows, **lock) -> FamilyState:
    """Stop when all candidates have passed, at the deadline or on exhaustion."""
    verifier = FamilyVerifier(design, **lock)
    for row in ordered(rows):
        x, y = ordered(row)
        if verifier.observe(x, y).done:
            break
    return verifier.state
