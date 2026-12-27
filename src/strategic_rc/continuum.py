"""Enclose the original history rule over whole, persistent cost cells.

All costs share the same observations, cap, U and pilot. Each cost keeps
its own historical stakes. Cells can cross at different times. A coarse
partition can fail to certify a true crossing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as F

from .exact import ExactSegment, RawContrast, _dot, _vector, as_fraction
from .history import Design, StakeHistory, multiply_bounds, ordered


def _squares(left, right):
    squares = left**2, right**2
    return (F(0) if left <= 0 <= right else min(squares), max(squares))


def _partition(offsets, parts):
    left, right = offsets
    if left == right:
        return ((left, right),)
    width = (right - left) / parts
    return tuple((left + i * width, left + (i + 1) * width) for i in range(parts))


def _check_parts(parts):
    if type(parts) is not int or parts < 1:
        raise ValueError("parts must be a positive integer")


@dataclass(frozen=True)
class OffsetRectangle:
    """Closed box in (b'Gb, b0'Gb0) coordinates.

    Lock intervals that contain the joint image of all admissible costs.
    Both offsets stay constant across observations. Enlarging the image to
    its box may lose power. The user supplies the inclusion guarantee.
    """

    candidate: tuple
    baseline: tuple
    epsilon: F
    lower: tuple
    upper: tuple
    candidate_offsets: tuple
    baseline_offsets: tuple
    U: F = field(init=False)

    def __post_init__(self):
        b = _vector(self.candidate)
        b0 = _vector(self.baseline, len(b))
        lo, hi = _vector(self.lower, len(b)), _vector(self.upper, len(b))
        eps = as_fraction(self.epsilon)
        u, v = _vector(self.candidate_offsets, 2), _vector(self.baseline_offsets, 2)
        if eps <= 0 or any(
            left_edge > right_edge for left_edge, right_edge in zip(lo, hi)
        ):
            raise ValueError("expected positive epsilon and a nonempty feature box")
        if not (0 <= u[0] <= u[1] and 0 <= v[0] <= v[1]):
            raise ValueError("expected ordered nonnegative offset bounds")
        left, right = u[0] - v[1], u[1] - v[0]
        for left_edge, right_edge, a, a0 in zip(lo, hi, b, b0):
            d = a - a0
            left += min(left_edge * d, right_edge * d)
            right += max(left_edge * d, right_edge * d)
        exposure = max(abs(left), abs(right))
        scale = (1 + eps) * exposure**2 / eps if exposure else F(1)
        for name, value in (
            ("candidate", b),
            ("baseline", b0),
            ("epsilon", eps),
            ("lower", lo),
            ("upper", hi),
            ("candidate_offsets", u),
            ("baseline_offsets", v),
            ("U", scale),
        ):
            object.__setattr__(self, name, value)

    def score_cells(self, x, y, parts):
        """Exact raw Z intervals, candidate axis first, baseline axis fastest."""
        _check_parts(parts)
        x = _vector(x, len(self.candidate))
        if any(
            not left_edge <= xi <= right_edge
            for left_edge, xi, right_edge in zip(self.lower, x, self.upper)
        ):
            raise ValueError("feature outside locked domain")
        y = as_fraction(y)
        a, b = _dot(x, self.candidate) - y, _dot(x, self.baseline) - y
        first = tuple(
            _squares(a + left_edge, a + right_edge)
            for left_edge, right_edge in _partition(self.candidate_offsets, parts)
        )
        second = tuple(
            _squares(b + left_edge, b + right_edge)
            for left_edge, right_edge in _partition(self.baseline_offsets, parts)
        )
        gamma = 1 + self.epsilon
        return tuple(
            (RawContrast(lo - gamma * high), RawContrast(hi - gamma * low))
            for lo, hi in first
            for low, high in second
        )


@dataclass(frozen=True)
class ContinuumState:
    """Cellwise enclosures of peak wealth up through the current look.

    On the full declared image, min(peaks) <= inf_G max_s M_s(G) <=
    min(ceilings). For an outer rectangle the lower bound still applies
    on any subset. The p-value uses only this lower bound. margin_resolved
    checks the realized ratio of the bounds against 3/beta, the detection
    margin from the joint radius proof. It is a precision diagnostic.
    """

    labels: int
    pvalue: F
    approved: bool
    done: bool
    peaks: tuple[F, ...]
    ceilings: tuple[F, ...]
    margin_resolved: bool | None
    scope: str
    current: tuple[F, F]

    @property
    def pvalue_lower(self):
        """For an unknown nonempty subset, every cost has peak <= max ceilings."""
        bound = max if self.scope == "outer_rectangle" else min
        return 1 / bound(self.ceilings)


class _Cell:
    def __init__(self, cap, radius, digits):
        self.small = StakeHistory(cap, radius, digits)
        self.large = StakeHistory(cap, radius, digits)
        self.wealth = F(1), F(1)

    def add(self, lo, hi):
        # The largest feasible stake is nonincreasing in every past |Z|.
        # An interval crossing zero permits exact zero in the lower history.
        self.small.add(F(0) if lo <= 0 <= hi else min(abs(lo), abs(hi)))
        self.large.add(max(abs(lo), abs(hi)))

    def stake(self):
        return self.large.bounds()[0], self.small.bounds()[1]


def _factor(stake, score, raw):
    low, high = stake
    lo, hi = score
    # Stakes are nonnegative. Multiplication reverses endpoint choices
    # below zero. The multiplier is decreasing in the product.
    least = (high if lo < 0 else low) * lo
    greatest = (high if hi > 0 else low) * hi
    if raw:
        return 1 - greatest, 1 - least
    return 1 - max(greatest, F(-1)), 1 - max(least, F(-1))


class ContinuumVerifier:
    """Precommit the interval cover, design and multiplier before the stream.

    parts counts subdivisions per nonconstant axis, or along a segment.
    raw=True removes lower clipping while keeping identical stakes and pilot.
    next_stakes gives enclosures for the next observation before either
    component of the pair is revealed. A stop leaves next_stakes empty.
    An invalid observation permanently closes the stream.
    """

    def __init__(
        self,
        design: Design,
        model: ExactSegment | OffsetRectangle,
        *,
        parts: int,
        raw: bool = False,
        full_rectangle: bool = False,
        stop_on_hit: bool = True,
    ):
        if not isinstance(design, Design) or type(raw) is not bool:
            raise ValueError("expected a Design and a boolean raw flag")
        if type(full_rectangle) is not bool or type(stop_on_hit) is not bool:
            raise ValueError("scope and stopping switches must be booleans")
        self._stop = stop_on_hit
        _check_parts(parts)
        if isinstance(model, ExactSegment):
            if full_rectangle:
                raise ValueError("full_rectangle applies only to offset rectangles")
            self._scope = "segment"
            count = parts
        elif isinstance(model, OffsetRectangle):
            dim = sum(
                left_edge < right_edge
                for left_edge, right_edge in (
                    model.candidate_offsets,
                    model.baseline_offsets,
                )
            )
            count = parts**dim
            self._scope = (
                "full_rectangle" if full_rectangle or not dim else "outer_rectangle"
            )
        else:
            raise ValueError("expected an ExactSegment or OffsetRectangle")
        self._parts, self._model, self._design, self._raw = parts, model, design, raw
        cap, radius = design.c / model.U, design.radius
        self._cells = tuple(_Cell(cap, radius, design.digits) for _ in range(count))
        self._stakes = ((F(0), F(0)),) * count
        ones = (F(1),) * count
        self._state = ContinuumState(
            0,
            F(1),
            False,
            False,
            ones,
            ones,
            None if self._scope == "outer_rectangle" else True,
            self._scope,
            (F(1), F(1)),
        )
        self._invalid = False

    @property
    def state(self):
        if self._invalid:
            raise RuntimeError("verification invalidated")
        return self._state

    @property
    def next_stakes(self):
        return () if self._invalid else self._stakes

    def observe(self, x, y):
        if self.state.done:
            raise RuntimeError("the decision is locked")
        # Reentrant calls or an error while ingesting this row must never
        # allow replacing a paid observation with a more favorable one.
        self._invalid = True
        model, plan = self._model, self._design
        if isinstance(model, ExactSegment):
            scores = model.contrast_cells(x, y, self._parts)
        else:
            scores = model.score_cells(x, y, self._parts)
        if len(scores) != len(self._cells) or any(
            not lo <= hi <= model.U for lo, hi in scores
        ):
            raise ArithmeticError("score cover violates the locked model")
        wealth = tuple(
            multiply_bounds(cell.wealth, _factor(bet, z, self._raw), plan.digits)
            for cell, bet, z in zip(self._cells, self._stakes, scores)
        )
        peaks = tuple(max(old, w[0]) for old, w in zip(self._state.peaks, wealth))
        ceilings = tuple(max(old, w[1]) for old, w in zip(self._state.ceilings, wealth))
        t = self._state.labels + 1
        pvalue = 1 / min(peaks)
        approved = pvalue <= plan.alpha
        done = (approved and self._stop) or t == plan.n
        resolved = (
            None
            if self._scope == "outer_rectangle"
            else min(ceilings) * plan.beta <= 3 * min(peaks)
        )
        if done:
            self._stakes = ()
        else:
            for cell, z, w in zip(self._cells, scores, wealth):
                cell.wealth = w
                cell.add(*z)
            if t >= plan.m:
                self._stakes = tuple(cell.stake() for cell in self._cells)
        low = min(w[0] for w in wealth)
        upper = max if self._scope == "outer_rectangle" else min
        current = (low, upper(w[1] for w in wealth))
        self._state = ContinuumState(
            t, pvalue, approved, done, peaks, ceilings, resolved, self._scope, current
        )
        self._invalid = False
        return self.state


def verify_continuum(
    design, model, rows, *, parts, raw=False, full_rectangle=False
) -> ContinuumState:
    """Read ordered, fresh (x, y) pairs until approval, deadline or exhaustion."""
    verifier = ContinuumVerifier(
        design, model, parts=parts, raw=raw, full_rectangle=full_rectangle
    )
    for row in ordered(rows):
        x, y = ordered(row)
        if verifier.observe(x, y).done:
            break
    return verifier.state
