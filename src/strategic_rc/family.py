"""One locked family of predictors, one fresh stream, shared PSD costs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import partial

from .continuum import ContinuumVerifier
from .exact import ExactSegment, SegmentCover, _psd, _vector, as_fraction
from .history import Design, ordered
from .multiple_test import e_holm, fallback, fixed_sequence, holm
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
    current_e: tuple[tuple[F, F], ...]


def _family_rule(procedure, count, weights, transfers):
    if procedure == "fallback":
        if weights is None or transfers is None:
            raise ValueError("fallback requires precommitted weights and transfers")
        budgets = _vector(weights, count)
        graph = tuple(_vector(row, count) for row in ordered(transfers))
        rule = partial(fallback, weights=budgets, transfers=graph)
        rule((F(1),) * count, F(1, 2))  # Validate the graph before reading rows.
        return rule
    if weights is not None or transfers is not None:
        raise ValueError("only fallback takes weights and transfers")
    if procedure not in ("fixed_sequence", "holm", "e_holm"):
        raise ValueError("unknown family procedure")
    return {"fixed_sequence": fixed_sequence, "holm": holm, "e_holm": e_holm}[procedure]


def _decision(rule, design, previous, local, lower, current):
    pvalues = tuple(max(row) for row in local)
    if rule is e_holm:
        # Use current simultaneous evidence. Remember the union of decisions,
        # never the average of separately maximized wealths.
        fresh = rule((v[0] for v in current), design.alpha)
        approvals = tuple(sorted(set(previous.approved).union(fresh)))
        possible = set(previous.unresolved).union(
            rule((v[1] for v in current), design.alpha)
        )
    else:
        approvals = rule(pvalues, design.alpha)
        possible = rule(lower, design.alpha)
    unresolved = tuple(sorted(set(possible).difference(approvals)))
    t = previous.labels + 1
    done = t == design.n or len(approvals) == len(pvalues)
    return FamilyState(t, pvalues, approvals, done, local, lower, unresolved, current)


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
        weights=None,
        transfers=None,
        raw=False,
        policy=None,
    ):
        if not isinstance(design, Design):
            raise TypeError("expected a Design")
        b0 = _vector(baseline)
        d = len(b0)
        self._candidates = tuple(_vector(b, d) for b in ordered(candidates))
        matrices = tuple(_psd(g, d) for g in ordered(costs))
        j, g = len(self._candidates), len(matrices)
        if not j or not g:
            raise ValueError("expected a nonempty family and nonempty cost set")
        self._rule = _family_rule(procedure, j, weights, transfers)
        lo, hi = _vector(lower, d), _vector(upper, d)
        self._models = tuple(
            tuple(ExactSegment(b, b0, epsilon, lo, hi, G, G) for G in matrices)
            for b in self._candidates
        )
        self._design = design
        self._local = replace(
            design,
            alpha=design.alpha / (1 if procedure == "fixed_sequence" else j),
            beta=design.beta / (j * g),
        )
        self._bounds = tuple(_common_bound(group) for group in self._models)
        self._accounts = tuple(
            tuple(
                Account(self._local, U, raw=raw, policy=policy, stop_on_hit=False)
                for _ in matrices
            )
            for U in self._bounds
        )
        ones = (F(1),) * j
        self._state = FamilyState(
            0, ones, (), False, ((F(1),) * g,) * j, ones, (), ((F(1), F(1)),) * j
        )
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
        # Recover Z before applying the common cap of the candidate.
        scores = tuple(
            tuple(model.raw_contrast(x, y, 0) for model in group)
            for group in self._models
        )
        local = tuple(
            tuple(a.observe(z).pvalue for a, z in zip(group, row))
            for group, row in zip(self._accounts, scores)
        )
        lower = tuple(
            max(1 / a.state.peak[1] for a in group) for group in self._accounts
        )
        current = tuple(
            (
                min(a.state.wealth[0] for a in group),
                min(a.state.wealth[1] for a in group),
            )
            for group in self._accounts
        )
        self._state = _decision(
            self._rule, self._design, previous, local, lower, current
        )
        self._invalid = False
        return self._state


class SegmentFamilyVerifier:
    """Monitor every locked candidate over the same continuous PSD segment."""

    def __init__(
        self,
        design,
        *,
        baseline,
        candidates,
        epsilon,
        lower,
        upper,
        start,
        end,
        parts,
        procedure="holm",
        weights=None,
        transfers=None,
        raw=False,
    ):
        if not isinstance(design, Design):
            raise TypeError("expected a Design")
        b0 = _vector(baseline)
        d = len(b0)
        lo, hi = _vector(lower, d), _vector(upper, d)
        start, end = _psd(start, d), _psd(end, d)
        models = tuple(
            ExactSegment(b, b0, epsilon, lo, hi, start, end)
            for b in ordered(candidates)
        )
        j = len(models)
        if not j:
            raise ValueError("empty candidate family")
        self._rule = _family_rule(procedure, j, weights, transfers)
        self._design, self._d = design, d
        self._local = replace(
            design,
            alpha=design.alpha / (1 if procedure == "fixed_sequence" else j),
            beta=design.beta / j,
        )
        self._bounds = tuple(model.U for model in models)
        self._accounts = tuple(
            ContinuumVerifier(
                self._local, model, parts=parts, raw=raw, stop_on_hit=False
            )
            for model in models
        )
        ones = (F(1),) * j
        self._state = FamilyState(
            0, ones, (), False, ((F(1),),) * j, ones, (), ((F(1), F(1)),) * j
        )
        self._invalid = False

    @property
    def local_design(self):
        return self._local

    @property
    def bounds(self):
        return self._bounds

    @property
    def next_stakes(self):
        return () if self.state.done else tuple(a.next_stakes for a in self._accounts)

    @property
    def state(self):
        if self._invalid:
            raise RuntimeError("verification invalidated")
        return self._state

    def observe(self, x, y):
        previous = self.state
        if previous.done:
            raise RuntimeError("family already stopped")
        self._invalid = True
        x, y = _vector(x, self._d), as_fraction(y)
        states = tuple(a.observe(x, y) for a in self._accounts)
        local = tuple((s.pvalue,) for s in states)
        lower = tuple(s.pvalue_lower for s in states)
        current = tuple(s.current for s in states)
        self._state = _decision(
            self._rule, self._design, previous, local, lower, current
        )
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
