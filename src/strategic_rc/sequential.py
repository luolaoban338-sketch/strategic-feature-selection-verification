"""Anytime verification and raw controls on one locked score stream.

A paid pilot is part of the historical rule. A custom policy instead sees
the empty prefix at initialization and can bet immediately. Never combine
the successes of several accounts without a family procedure.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

from .exact import as_fraction
from .evalues import PredictableUpdate
from .history import Bounds, Design, ONE, ZERO, StakeHistory, multiply_bounds, ordered


@dataclass(frozen=True)
class Past:
    design: Design
    U: F
    scores: tuple[F, ...]

    @property
    def cap(self):
        return self.design.c / self.U


@dataclass(frozen=True)
class Bet:
    """A Theorem I action. None uses the reciprocal clip when betting."""

    stake: F
    clip: F | None = None


@dataclass(frozen=True)
class State:
    labels: int
    wealth: Bounds
    peak: Bounds
    first_hit: int | None
    possible_hit: int | None
    done: bool

    @property
    def pvalue(self):
        """Upper enclosure of the anytime p-value, including initial wealth."""
        return 1 / self.peak[0]

    @property
    def approved(self):
        return self.first_hit is not None

    @property
    def unresolved(self):
        return not self.approved and self.possible_hit is not None


def _factor(stakes, z, raw, clip):
    a, b = stakes
    if clip is not None:
        z = max(z, -clip)
    left, right = (b, a) if z >= 0 else (a, b)
    lo, hi = 1 - left * z, 1 - right * z
    if raw or clip is not None:
        return lo, hi
    return min(lo, F(2)), min(hi, F(2))


class Account:
    """Prepare each action before requesting the next pair.

    The default decision stops on a certified hit. With stop_on_hit=False
    continue the same mathematical wealth process through the deadline.
    On invalid input the stream is unusable. Silently deleting rows could
    make subsequent observations depend on their scores.
    """

    def __init__(self, design: Design, U, *, raw=False, policy=None, stop_on_hit=True):
        if not isinstance(design, Design):
            raise TypeError("expected a locked Design")
        if type(raw) is not bool or type(stop_on_hit) is not bool:
            raise TypeError("raw and stop_on_hit must be booleans")
        if (
            policy is not None
            and not callable(policy)
            and not isinstance(policy, PredictableUpdate)
        ):
            raise TypeError("expected a predictable policy")
        self._design = design
        self._U = as_fraction(U)
        if self._U <= 0:
            raise ValueError("need U > 0")
        self._cap = design.c / self._U
        self._raw = raw
        self._policy = policy
        self._update = (
            policy.bind(design, self._U, raw)
            if isinstance(policy, PredictableUpdate)
            else None
        )
        self._stop = stop_on_hit
        self._book = StakeHistory(self._cap, design.radius, design.digits)
        self._past = []
        self._state = State(0, ONE, ONE, None, None, False)
        self._failed = False
        self._prepare()

    def _prepare(self):
        self._clip = None
        if self._policy is None:
            self._next = (
                ZERO if self._state.labels < self._design.m else self._book.bounds()
            )
            return
        action = (
            self._update.stake()
            if self._update is not None
            else self._policy(Past(self._design, self._U, tuple(self._past)))
        )
        if isinstance(action, Bet):
            if action.clip is not None:
                self._clip = as_fraction(action.clip)
                if self._clip <= 0 or self._raw:
                    raise ValueError("only a clipped account takes a positive clip")
            action = action.stake
        value = as_fraction(action)
        if not 0 <= value <= self._cap:
            raise ValueError("policy stake outside [0,c/U]")
        self._next = (value, value)

    @property
    def state(self):
        if self._failed:
            raise RuntimeError("stream invalidated by a failed update")
        return self._state

    @property
    def next_stake(self) -> Bounds:
        if self.state.done:
            raise RuntimeError("stream already stopped")
        return self._next

    def observe(self, score) -> State:
        previous = self.state
        if previous.done:
            raise RuntimeError("stream already stopped")
        self._failed = True
        z = as_fraction(score)
        if z > self._U:
            raise ValueError("score exceeds the precommitted U")
        multiplier = _factor(self._next, z, self._raw, self._clip)
        wealth = multiply_bounds(previous.wealth, multiplier, self._design.digits)
        peak = tuple(map(max, previous.peak, wealth))
        t = previous.labels + 1
        first, possible = previous.first_hit, previous.possible_hit
        if possible is None and self._design.alpha * peak[1] >= 1:
            possible = t
        if first is None and self._design.alpha * peak[0] >= 1:
            first = t
        done = t == self._design.n or (self._stop and first is not None)
        self._state = State(t, wealth, peak, first, possible, done)
        if not done:
            if self._policy is None:
                self._book.add(z)
            elif self._update is not None:
                self._update.add(z)
            else:
                self._past.append(z)
            self._prepare()
        self._failed = False
        return self._state


def verify_scores(design, U, scores, *, raw=False, policy=None) -> State:
    """Stop at the first certified passage or the budget without lookahead."""
    account = Account(design, U, raw=raw, policy=policy)
    for z in ordered(scores):
        if account.observe(z).done:
            break
    return account.state
