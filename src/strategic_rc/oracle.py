"""Exact finite-budget benchmark for the known-law problem on page XXXVII.

Scores are iid with a supplied finite rational law. The Bellman recursion
maximizes first-passage probability over the full closed interval [0,c/U].
It uses the real law as input. This is an analysis tool, separate from
estimation, sequential certification and the asymptotic expansion.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from fractions import Fraction as F

from .exact import _items, as_fraction


class WorkLimitExceeded(RuntimeError):
    """The conservative bound on candidate-by-outcome evaluations was exceeded."""


@dataclass(frozen=True)
class Action:
    """Optimal conditional miss probability and one attaining stake."""

    miss: F
    stake: F


@dataclass(frozen=True)
class _Frontier:
    # Each power holds through the corresponding target, including equality.
    # Targets increase strictly, powers decrease strictly and then drop to zero.
    targets: tuple[F, ...]
    powers: tuple[F, ...]
    stakes: tuple[F, ...]

    def power(self, target):
        i = bisect_left(self.targets, target)
        return self.powers[i] if i < len(self.targets) else F(0)


_TERMINAL = _Frontier((F(1),), (F(1),), (F(0),))


def _factor(z, stake, clipped):
    raw = 1 - stake * z
    return min(raw, F(2)) if clipped else raw


def _candidates(targets, support, cap, clipped):
    """Yield sufficient (target, stake) pairs for a whole Bellman step.

    For old targets r, write the old step function as a sum of nonnegative
    jumps times indicators of v <= r. At outcome z those events become
    v <= r F_z(stake). Fix all events attained at some target and action.
    Their largest common target is the maximum of a lower envelope of
    affine functions. Clipping adds the horizontal lines at 2r.

    An endpoint attains that maximum, or its leftmost maximizer joins a
    rising line to a flat or falling line. This includes clipped kinks.
    Thus one of the pairs below preserves all those events at a weakly
    larger target. Optimizing over these pairs recovers every step.
    """
    rising, other = [], []
    for r in targets:
        yield r, F(0)
        for z in support:
            yield r * _factor(z, cap, clipped), cap
            line = (r, -r * z)
            (rising if z < 0 else other).append(line)
        if clipped:
            other.append((2 * r, F(0)))
    for a, b in rising:
        for d, e in other:
            if d > a:
                stake = (d - a) / (b - e)
                if stake < cap:
                    yield a + b * stake, stake


def _advance(old, law, cap, clipped, remaining_work):
    support = tuple(z for z, _ in law)
    k, h = len(support), len(old.targets)
    positive_slopes = sum(z < 0 for z in support)
    candidates = h * (k + 1) + h * h * positive_slopes * (k - positive_slopes + int(clipped))
    cost = k * candidates
    if cost > remaining_work:
        raise WorkLimitExceeded("exact frontier exceeds max_work at the next step")

    best = {F(1): (F(1), F(0))}
    for target, stake in _candidates(old.targets, support, cap, clipped):
        if target <= 1:
            continue
        power = sum(p * old.power(target / _factor(z, stake, clipped)) for z, p in law)
        if target not in best or power > best[target][0]:
            best[target] = (power, stake)

    # A policy attaining power at a higher target also works at a lower one.
    frontier = []
    highest = F(0)
    for target in sorted(best, reverse=True):
        power, stake = best[target]
        if power > highest:
            frontier.append((target, power, stake))
            highest = power
    return _Frontier(*zip(*reversed(frontier))), remaining_work - cost


@dataclass(frozen=True)
class Oracle:
    """Exact policy for a fixed score law and total budget."""

    n: int
    m: int
    alpha: F
    U: F
    c: F
    multiplier: str
    law: tuple[tuple[F, F], ...]
    _frontiers: tuple[_Frontier, ...] = field(repr=False)

    def feedback(self, remaining: int, wealth=1) -> Action:
        """Use before a draw, assuming no earlier passage.

        remaining includes any unpaid pilot draws and the current draw.
        Stop on first passage. At or above the target success is immediate.
        """
        if type(remaining) is not int or not 0 <= remaining <= self.n:
            raise ValueError("remaining must be an integer in [0,n]")
        wealth = as_fraction(wealth)
        if wealth < 0:
            raise ValueError("wealth must be nonnegative")
        if self.alpha * wealth >= 1:
            return Action(F(0), F(0))
        if not wealth or not remaining:
            return Action(F(1), F(0))
        eligible = min(remaining, self.n - self.m)
        table = self._frontiers[eligible]
        i = bisect_left(table.targets, 1 / (self.alpha * wealth))
        if i == len(table.targets):
            return Action(F(1), F(0))
        stake = F(0) if remaining > eligible else table.stakes[i]
        return Action(1 - table.powers[i], stake)

    @property
    def miss(self) -> F:
        return self.feedback(self.n).miss

    @property
    def power(self) -> F:
        return 1 - self.miss

    @property
    def first_stake(self) -> F:
        return self.feedback(self.n).stake

    @property
    def first_eligible_stake(self) -> F:
        return self.feedback(self.n - self.m).stake


def optimal_deadline(law, *, n, alpha, U, c, multiplier="raw", m=0, max_work=500_000) -> Oracle:
    """Solve the finite-law benchmark exactly, with n paid draws including m pilot.

    law contains (Z, probability) pairs in unnormalized score units. Use
    'raw' for 1-lambda*Z or 'clipped' for min(2,1-lambda*Z). A known iid
    law makes a paid pilot independent randomization, so only n-m actions
    are eligible. Randomization cannot improve a conditional maximum.

    Frontier sizes can grow rapidly. max_work bounds the summed upper
    estimate of candidate-by-outcome evaluations, excluding input parsing,
    sorting and rational bit complexity. The solver raises WorkLimitExceeded
    before an over-budget step. It never returns an approximate optimum.
    """
    if type(n) is not int or type(m) is not int or not 0 <= m <= n:
        raise ValueError("expected integer budgets 0 <= m <= n")
    if type(max_work) is not int or max_work <= 0:
        raise ValueError("max_work must be a positive integer")
    if multiplier not in ("raw", "clipped"):
        raise ValueError("expected 'raw' or 'clipped'")
    alpha, U, c = map(as_fraction, (alpha, U, c))
    if not 0 < alpha < 1 or U <= 0 or not 0 < c < 1:
        raise ValueError("require alpha and c in (0,1) and U > 0")
    masses = {}
    for pair in _items(law):
        z, p = map(as_fraction, _items(pair))
        if z > U or not 0 <= p <= 1:
            raise ValueError("require scores <= U and probabilities in [0,1]")
        if p:
            masses[z] = masses.get(z, F(0)) + p
    if sum(masses.values()) != 1:
        raise ValueError("probabilities must sum to one")
    atoms = tuple(sorted(masses.items()))
    tables = [_TERMINAL]
    work = max_work
    for _ in range(n - m):
        table, work = _advance(tables[-1], atoms, c / U, multiplier == "clipped", work)
        tables.append(table)
    return Oracle(n, m, alpha, U, c, multiplier, atoms, tuple(tables))
