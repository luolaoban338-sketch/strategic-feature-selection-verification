"""Theorem II, p. IX. Enclose the original real-valued historical action.

All public score inputs are *unnormalized* paired differences Z, bounded
above by U. Arithmetic uses rational inequalities, including the threshold
e log(3/(alpha beta)). No moment, tuning sample or current feature enters it.
"""

from __future__ import annotations

from bisect import insort
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from fractions import Fraction as F
from math import floor, isqrt

from .exact import as_fraction

Bounds = tuple[F, F]
ONE = (F(1), F(1))
ZERO = (F(0), F(0))


def ordered(values):
    """Do not materialize a stream or silently choose the order of a set."""
    if isinstance(values, (Mapping, Set, str, bytes, bytearray, memoryview)):
        raise ValueError("expected an ordered stream")
    return iter(values)


def _precision(digits):
    if type(digits) is not int or digits < 1:
        raise ValueError("digits must be a positive integer")
    return 4 * digits + 4


def _log2_floor(x):
    power = x.numerator.bit_length() - x.denominator.bit_length()
    return power - int(x < F(2) ** power)


def _log_interval(x, bits):
    """log x for 1 <= x <= 2 via 2 atanh((x-1)/(x+1)).

    Every series term is positive. Bound the tail by a geometric series,
    rounding the running powers outwards on a finer dyadic grid. This also
    bounds the work for a ratio with a very large denominator.
    """
    t = (x - 1) / (x + 1)
    scale = 1 << (bits + 16)
    a = (scale * t.numerator) // t.denominator
    b = a + int(a * t.denominator != scale * t.numerator)
    low_power, high_power = a, b
    low = high = 0
    # Each successive power is at most 1/9 of the previous one.
    for j in range(1, 2 * (bits // 3 + 3), 2):
        low += low_power // j
        high += -(-high_power // j)
        low_power = low_power * a * a // (scale * scale)
        high_power = -((-high_power * b * b) // (scale * scale))
    return F(2 * low, scale), F(2 * high, scale) + F(9 * high_power, 4 * (j + 2) * scale)


def _radius(alpha, beta, digits):
    bits = _precision(digits)
    ratio = 3 / (alpha * beta)
    exponent = _log2_floor(ratio)
    lo, hi = _log_interval(ratio / (1 << exponent), bits)
    ln2_lo, ln2_hi = _log_interval(F(2), bits)
    # e = sum 1/j!. After j>=1 the tail is bounded by 1/(j! j).
    j, fac, partial = 1, 1, 2
    while fac < 1 << bits:
        j += 1
        fac *= j
        partial = j * partial + 1
    e_lo = F(partial, fac)
    e_hi = e_lo + F(1, j * fac)
    return e_lo * (lo + exponent * ln2_lo), e_hi * (hi + exponent * ln2_hi)


@dataclass(frozen=True)
class Design:
    """Lock the deadline, paid pilot, local design levels and closed cap.

    Use a smaller working c for a declared open endpoint. The fractions in
    the manuscript lie in [0,c/U]. digits controls numerical resolution.
    """

    n: int
    m: int
    alpha: F
    beta: F
    c: F = F(1, 2)
    digits: int = 40
    radius: Bounds = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.n) is not int or type(self.m) is not int or not 0 < self.m < self.n:
            raise ValueError("need integer 0 < m < n")
        for name in ("alpha", "beta", "c"):
            q = as_fraction(getattr(self, name))
            if not 0 < q < 1:
                raise ValueError(f"{name} must be strictly between zero and one")
            object.__setattr__(self, name, q)
        object.__setattr__(self, "radius", _radius(self.alpha, self.beta, self.digits))

    @property
    def rho(self):
        return F(min(self.m, self.n - self.m), self.n)

    @property
    def precision_sufficient(self):
        """Sufficient for transferring the local detection bound to rounded wealth.

        This only checks rounding at *a single cost* under the default
        history rule and the original theorem assumptions. See THEORY.md.
        """
        lo, hi = self.radius
        j = floor(hi)
        if j >= lo:
            return False
        error = F(1, 1 << _precision(self.digits))
        ratio = (1 + (hi - lo) / (2 * (lo - j))) * (1 + error) / (1 - error)
        factor = 1 + max(1, self.c / (1 - self.c)) * (ratio - 1)
        loss = (self.n - self.m) * (factor / (1 - error) - 1)
        return loss * (3 - 2 * self.alpha) <= 2 * (1 - self.alpha)


def _root(x, bits):
    """A perfect rational square is returned exactly, even at a tie."""
    i, j = isqrt(x.numerator), isqrt(x.denominator)
    if i * i == x.numerator and j * j == x.denominator:
        return F(i, j), F(i, j)
    unit = F(2) ** (_log2_floor(x) // 2 - bits)
    m = isqrt(floor(x / (unit * unit)))
    return m * unit, (m + 1) * unit


class StakeHistory:
    """Exact squared norm and the largest floor(R_upper) individual squares.

    At a given count i of saturated observations, discarding the largest
    i squares minimizes the remaining norm. Hence no smaller squares need
    individual storage. A zero remaining norm permits the cap even when
    i equals the radius. See the companion, p. CCXCVIII.
    """

    def __init__(self, cap, radius, digits=40):
        self._cap = as_fraction(cap)
        self._bits = _precision(digits)
        lo, hi = (as_fraction(x) for x in ordered(radius))
        if self._cap <= 0 or not 0 < lo <= hi:
            raise ValueError("positive cap and ordered positive radius bounds required")
        self._radius = (lo, hi)
        self._limit = floor(hi)
        self._largest = []  # Negated squares in ascending order.
        self._norm = F(0)
        self._nonzero = 0

    def add(self, z):
        z = as_fraction(z)
        if not z:
            return
        square = z * z
        self._norm += square
        self._nonzero += 1
        if self._limit and (len(self._largest) < self._limit or -square < self._largest[-1]):
            insort(self._largest, -square)
            if len(self._largest) > self._limit:
                self._largest.pop()

    def _maximum_squared(self, r):
        cap2 = self._cap * self._cap
        if self._nonzero <= r or cap2 * self._norm <= r:
            return cap2
        residual = self._norm
        best = r / residual
        for i, negative in enumerate(self._largest, start=1):
            if i >= r:
                break
            # With i < r < number of nonzeros, the denominator stays positive.
            residual += negative
            candidate = (r - i) / residual
            if candidate >= cap2:
                return cap2
            if candidate <= best:
                break  # Next discards are smaller and cannot raise the ratio.
            best = candidate
        return best

    def bounds(self) -> Bounds:
        lo, hi = self._radius
        left = self._maximum_squared(lo)
        if left == self._cap * self._cap:
            return self._cap, self._cap
        right = self._maximum_squared(hi) if lo != hi else left
        return _root(left, self._bits)[0], min(self._cap, _root(right, self._bits)[1])


def stake_bounds(history, cap, radius, digits=40) -> Bounds:
    """Reference query for an already observed prefix, including pilot scores."""
    book = StakeHistory(cap, radius, digits)
    for score in ordered(history):
        book.add(score)
    return book.bounds()


def _outward(x, bits, upper):
    """Monotone directed rounding, also across powers of two.

    In each octave round to the nearest rational on the specified side
    with normalized denominator at most D. This grid contains every j/D
    in [1,2]. Neighboring continued-fraction bounds have determinant of
    absolute value one and denominator sum > D, so no grid point lies
    between them. A raw path cannot lose a crossing merely because its
    numerator grew past a precision cutoff.
    """
    scale = F(2) ** _log2_floor(x)
    y = x / scale
    limit = 1 << bits
    n, d = y.numerator, y.denominator
    if d <= limit:
        return x
    p, q, r, s = 0, 1, 1, 0
    while True:
        a = n // d
        if q + a * s > limit:
            break
        p, q, r, s = r, s, p + a * r, q + a * s
        n, d = d, n - a * d
    k = (limit - q) // s
    bounds = F(p + k * r, q + k * s), F(r, s)
    return scale * (max(bounds) if upper else min(bounds))


def multiply_bounds(wealth, factor, digits=40) -> Bounds:
    """Bound a positive product with relative rounding below 2**(-bits)."""
    bits = _precision(digits)
    a, b = wealth
    c, d = factor
    if not (0 < a <= b and 0 < c <= d):
        raise ValueError("expected positive ordered bounds")
    return _outward(a * c, bits, False), _outward(b * d, bits, True)
