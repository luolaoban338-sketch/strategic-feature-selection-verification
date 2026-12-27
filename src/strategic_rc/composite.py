"""Composite raw benchmark from pp. CCLXXVIII–CCLXXIX of the companion."""

from dataclasses import replace
from fractions import Fraction as F

from .exact import as_fraction
from .history import Design, ONE, _precision, _root, multiply_bounds, ordered
from .sequential import Account, State


def _sum(balances):
    return tuple(sum(endpoint) for endpoint in zip(*balances))


def _product(a, b):
    return a[0] * b[0], a[1] * b[1]


def _funding(design, U, weights, depth):
    if not isinstance(design, Design):
        raise TypeError("expected a Design")
    U = as_fraction(U)
    wa, wb, wc = (as_fraction(t) for t in ordered(weights))
    if U <= 0 or min(wa, wb, wc) <= 0 or wa + wb + wc != 1:
        raise ValueError("positive U and three positive masses summing to one required")
    if depth is None:
        depth = design.n.bit_length()
    if type(depth) is not int or depth < 1:
        raise ValueError("depth must be a positive integer")
    cap = design.c / U
    b = _root(cap**2 / design.n, _precision(design.digits))
    grid = [F(1, 1 << j) for j in range(1, depth + 1)]
    rates = (b, *((v * cap,) * 2 for v in grid), (F(0),) * 2)
    values = tuple((v, v) for v in (wb, *(wc * x for x in grid), wc * grid[-1]))
    return replace(design, alpha=design.alpha * wa), wa, rates, values


class CompositeRaw:
    """A single precommitted raw process, funded by three holdings.

    The historical account has design level alpha*weight_A. The other
    holdings bet immediately. Every component settles the same score once.
    """

    def __init__(self, design, U, *, weights=(F(1, 3),) * 3, depth=None):
        local, self._wa, self._rates, self._values = _funding(design, U, weights, depth)
        self._design = design
        self._U = as_fraction(U)
        self._cap = design.c / self._U
        self._historical = Account(local, self._U, raw=True, stop_on_hit=False)
        self._invalid = False
        self._state = State(0, ONE, ONE, None, None, False)

    @property
    def state(self):
        if self._invalid:
            raise RuntimeError("invalidated stream")
        return self._state

    @property
    def holdings(self):
        """Wealth bounds for A, B, all dyadic components and the cash reserve."""
        if self._invalid:
            raise RuntimeError("invalidated stream")
        return (_product((self._wa,) * 2, self._historical.state.wealth), *self._values)

    @property
    def next_stake(self):
        """An enclosure of the exact predictable capital-weighted stake."""
        if self.state.done:
            raise RuntimeError("stream already stopped")
        bets = (self._historical.next_stake, *self._rates)
        low, high = _sum(_product(w, a) for w, a in zip(self.holdings, bets))
        x, y = self.state.wealth
        return low / y, min(high / x, self._cap)

    def observe(self, z):
        past = self.state
        if past.done:
            raise RuntimeError("stream already stopped")
        self._invalid = True
        z = as_fraction(z)
        first = self._historical.observe(z)

        def settle(wealth, rate):
            a, b = rate if z >= 0 else reversed(rate)
            return multiply_bounds(wealth, (1 - b * z, 1 - a * z), self._design.digits)

        self._values = tuple(settle(w, a) for w, a in zip(self._values, self._rates))
        wealth = _sum((_product((self._wa,) * 2, first.wealth), *self._values))
        peak = tuple(map(max, past.peak, wealth))
        t = first.labels
        crossed = self._design.alpha * peak[0] >= 1
        possible = past.possible_hit
        if possible is None and self._design.alpha * peak[1] >= 1:
            possible = t
        self._state = State(
            t,
            wealth,
            peak,
            t if crossed else None,
            possible,
            crossed or t == self._design.n,
        )
        self._invalid = False
        return self.state


def verify_composite(design, U, scores, **options):
    account = CompositeRaw(design, U, **options)
    for z in ordered(scores):
        if account.observe(z).done:
            break
    return account.state
