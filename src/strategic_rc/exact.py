"""Exact paired scores on a predeclared rational feature box and PSD segment.

G(t) = (1-t) start + t end, 0 <= t <= 1. The same t determines both
predictions and applies across all rows. Integer or decimal inputs specify
their mathematical values. Binary floating-point inputs are rejected.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Set
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from numbers import Integral


_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


class NormalizedGain(Fraction):
    """Legacy S = -Z/U. Keep the unit on direct scalar reads and cell endpoints."""

    __slots__ = ()


class RawContrast(Fraction):
    """Unscaled loss difference Z in squared response units."""

    __slots__ = ()


def as_gain(value):
    """Read a legacy gain. Plain rational inputs retain the legacy convention."""
    if isinstance(value, RawContrast):
        raise ValueError("expected normalized gain -Z/U, received raw contrast")
    if isinstance(value, NormalizedGain):
        return Fraction(int(value.numerator), int(value.denominator))
    return as_fraction(value)


def as_fraction(value):
    """Parse an integer, Fraction or finite decimal string without rounding."""
    if isinstance(value, NormalizedGain):
        raise ValueError("normalized gain -Z/U is not raw Z, use model.raw_contrast(x, y, t)")
    if isinstance(value, Fraction):
        # Use Python integers even if a Fraction wraps fixed-width integers.
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, Integral) and not isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, str) and _DECIMAL.fullmatch(value):
        return Fraction(Decimal(value))
    raise ValueError("expected an integer, Fraction or decimal string")


def _items(values):
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, Set)):
        raise ValueError("expected an ordered sequence of rational values")
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError("expected a sequence") from exc


def _vector(values, size=None):
    v = tuple(as_fraction(x) for x in _items(values))
    if not v or (size is not None and len(v) != size):
        raise ValueError("incompatible vector dimension")
    return v


def _psd(matrix, size):
    """Validate a rational symmetric PSD matrix by exact Schur complements."""
    rows = tuple(_vector(row, size) for row in _items(matrix))
    if len(rows) != size or rows != tuple(zip(*rows)):
        raise ValueError("cost must be square and symmetric")
    work = [list(row) for row in rows]
    for k in range(size):
        pivot = work[k][k]
        active = [i for i in range(k + 1, size) if work[i][k]]
        # If a diagonal is zero, PSD requires its remaining column to vanish
        # by the 2-by-2 principal minors. A singular PSD matrix is legal.
        if pivot < 0 or (not pivot and active):
            raise ValueError("cost must be positive semidefinite")
        for i in active:
            factor = work[i][k] / pivot
            for j in active:
                work[i][j] -= factor * work[k][j]
    return rows


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y)), Fraction(0))


def _shift(b, cost):
    return _dot(b, (_dot(row, b) for row in cost))


@dataclass(frozen=True)
class ScoreCurve:
    """The normalized score c0 + c1*t + c2*t^2 on the closed unit interval."""

    constant: Fraction
    linear: Fraction
    quadratic: Fraction

    def __post_init__(self):
        for name in ("constant", "linear", "quadratic"):
            object.__setattr__(self, name, NormalizedGain(as_gain(getattr(self, name))))

    def __call__(self, t):
        t = as_fraction(t)
        if not 0 <= t <= 1:
            raise ValueError("cost coordinate outside [0,1]")
        return NormalizedGain(self.constant + t * (self.linear + t * self.quadratic))

    def bounds(self, lo=0, hi=1):
        """Return the attained minimum and maximum on [lo,hi]."""
        lo, hi = as_fraction(lo), as_fraction(hi)
        if not 0 <= lo <= hi <= 1:
            raise ValueError("expected 0 <= lo <= hi <= 1")
        values = [self(lo), self(hi)]
        if self.quadratic:
            vertex = -self.linear / (2 * self.quadratic)
            if lo < vertex < hi:
                values.append(self(vertex))
        return min(values), max(values)


@dataclass(frozen=True)
class ExactSegment:
    """Immutable rational score model with one scale for the entire domain.

    Both costs must be symmetric PSD. Convexity of the PSD cone covers the
    segment, including the singleton case start == end. The signed difference
    d(x,t) is affine in x and t, so its range is obtained from the feature box
    and the two endpoint differences of shifts. Set U=(1+epsilon) max|d|² /
    epsilon, using U=1 only when d vanishes everywhere.
    """

    candidate: tuple
    baseline: tuple
    epsilon: Fraction
    lower: tuple
    upper: tuple
    start: tuple
    end: tuple
    U: Fraction = field(init=False)
    _diff: tuple = field(init=False, repr=False)
    _r0: Fraction = field(init=False, repr=False)
    _d0: Fraction = field(init=False, repr=False)
    _dr: Fraction = field(init=False, repr=False)
    _dd: Fraction = field(init=False, repr=False)

    def __post_init__(self):
        b = _vector(self.candidate)
        size = len(b)
        b0 = _vector(self.baseline, size)
        lo, hi = _vector(self.lower, size), _vector(self.upper, size)
        if any(low > high for low, high in zip(lo, hi)):
            raise ValueError("empty feature domain")
        eps = as_fraction(self.epsilon)
        if eps <= 0:
            raise ValueError("epsilon must be strictly positive")
        start, end = _psd(self.start, size), _psd(self.end, size)
        r0, r1 = _shift(b0, start), _shift(b0, end)
        d0, d1 = _shift(b, start) - r0, _shift(b, end) - r1
        diff = tuple(a - a0 for a, a0 in zip(b, b0))
        left, right = min(d0, d1), max(d0, d1)
        for low, high, coefficient in zip(lo, hi, diff):
            left += min(low * coefficient, high * coefficient)
            right += max(low * coefficient, high * coefficient)
        exposure = max(abs(left), abs(right))
        scale = (1 + eps) * exposure**2 / eps if exposure else Fraction(1)
        for name, value in (
            ("candidate", b), ("baseline", b0), ("epsilon", eps), ("lower", lo),
            ("upper", hi), ("start", start), ("end", end), ("U", scale),
            ("_diff", diff), ("_r0", r0), ("_d0", d0),
            ("_dr", r1 - r0), ("_dd", d1 - d0),
        ):
            object.__setattr__(self, name, value)

    def curve(self, x, y):
        """Return S(t) = (epsilon*r(t)^2 - 2*d(t)*r(t) - d(t)^2) / U."""
        x = _vector(x, len(self.candidate))
        if any(not low <= z <= high for low, z, high in zip(self.lower, x, self.upper)):
            raise ValueError("feature outside locked domain")
        r = _dot(x, self.baseline) + self._r0 - as_fraction(y)
        d = _dot(x, self._diff) + self._d0
        dr, dd, eps = self._dr, self._dd, self.epsilon
        return ScoreCurve(
            (eps * r**2 - 2 * d * r - d**2) / self.U,
            2 * ((eps * r - d) * dr - (r + d) * dd) / self.U,
            (eps * dr**2 - 2 * dd * dr - dd**2) / self.U,
        )

    def normalized_gain(self, x, y, t):
        """Legacy portfolio input S. The cost coordinate is always explicit."""
        return self.curve(x, y)(t)

    def raw_contrast(self, x, y, t):
        """Paired Z for verify_scores, independent of any shared family scale."""
        return RawContrast(-self.U * self.normalized_gain(x, y, t))

    def contrast_cells(self, x, y, parts):
        """Raw Z intervals. Negative rescaling reverses the endpoints."""
        return tuple((RawContrast(-self.U * hi), RawContrast(-self.U * lo))
                     for lo, hi in self.cells(x, y, parts))

    def cells(self, x, y, parts):
        """Return exact (min,max) pairs on each closed cell in increasing order.

        Keep the partition locked across rows. A cell minimum is a bound
        for every common t in that cell, even when the minimizer changes
        between rows. It can be conservative for the accumulated wealth.
        """
        if isinstance(parts, bool) or not isinstance(parts, Integral) or parts <= 0:
            raise ValueError("parts must be a positive integer")
        parts = int(parts)
        curve = self.curve(x, y)
        return tuple(curve.bounds(Fraction(i, parts), Fraction(i + 1, parts))
                     for i in range(parts))


@dataclass(frozen=True)
class SegmentCover:
    """Lock the scale and the same exact partition for every paid row.

    'tight' requires positive maximal exposure at EVERY t. 'auto' uses tight
    when available and otherwise a global bound. 'common' reproduces the
    uniform cells of ExactSegment.cells. `parts` counts cells per chart.
    """
    segment: ExactSegment
    parts: int
    scale: str = "auto"
    tight: bool = field(init=False)
    breaks: tuple = field(init=False)
    _center: Fraction = field(init=False, repr=False)
    _radius: Fraction = field(init=False, repr=False)

    def __post_init__(self):
        s = self.segment
        if not isinstance(s, ExactSegment):
            raise ValueError("expected an ExactSegment")
        if type(self.parts) is not int or self.parts < 1:
            raise ValueError("parts must be a positive integer")
        if self.scale not in ("auto", "common", "tight"):
            raise ValueError("expected scale auto, common or tight")
        center = s._d0 + sum((hi+lo)*b for hi, lo, b in zip(s.upper, s.lower, s._diff))/2
        radius = sum((hi-lo)*abs(b) for hi, lo, b in zip(s.upper, s.lower, s._diff))/2
        object.__setattr__(self, "_center", center)
        object.__setattr__(self, "_radius", radius)
        knots = [Fraction(0), Fraction(1)]
        if s._dd and 0 < -center/s._dd < 1:
            knots.insert(1, -center/s._dd)
        available = all(self.exposure(t) > 0 for t in knots)
        if not available and self.scale == "tight":
            raise ValueError("tight normalization vanishes at a legal cost")
        tight = available and self.scale != "common"
        object.__setattr__(self, "tight", tight)
        object.__setattr__(self, "breaks", tuple(knots) if tight else (knots[0], knots[-1]))

    @property
    def coordinates(self):
        return self.parts*(len(self.breaks)-1)

    def exposure(self, t):
        """Exact max over the legal feature box of the absolute prediction gap."""
        t = as_fraction(t)
        if not 0 <= t <= 1:
            raise ValueError("cost coordinate outside [0,1]")
        return self._radius + abs(self._center + self.segment._dd*t)

    def normalizer(self, t):
        d = self.exposure(t)
        eps = self.segment.epsilon
        return (1+eps)*d**2/eps if self.tight else self.segment.U

    def cost(self, chart, u):
        """Transform the local coordinate u in [0,1] back to the physical t."""
        u = as_fraction(u)
        if (type(chart) is not int or not 0 <= chart < len(self.breaks)-1
                or not 0 <= u <= 1):
            raise ValueError("invalid chart or local coordinate")
        if not self.tight:
            return u
        lo, hi = self.breaks[chart:chart+2]
        left, right = (1-u)*self.exposure(hi), u*self.exposure(lo)
        return (left*lo+right*hi)/(left+right)

    def curves(self, x, y):
        """Return exactly quadratic scores in the local coordinate of each chart."""
        raw = self.segment.curve(x, y)
        if not self.tight or not self.segment._dd:
            return (raw,)

        def score(t):
            return raw(t)*self.segment.U/self.normalizer(t)

        curves = []
        for i in range(len(self.breaks)-1):
            left, right = self.breaks[i:i+2]
            v0, v1 = score(left), score(right)
            mid = score(self.cost(i, Fraction(1, 2)))
            quad = 2*(v0+v1-2*mid)
            curves.append(ScoreCurve(v0, v1-v0-quad, quad))
        return tuple(curves)

    def cells(self, x, y):
        """Attained extrema in increasing cost order. Adjacent cells share endpoints."""
        j = self.parts
        return tuple(curve.bounds(Fraction(i, j), Fraction(i+1, j))
                     for curve in self.curves(x, y) for i in range(j))
