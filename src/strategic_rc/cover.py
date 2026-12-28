"""One paid observation supplies score intervals for all persistent cost cells."""

from dataclasses import dataclass
from fractions import Fraction as F

from .composite import _funding, _product, _sum
from .continuum import OffsetRectangle, _Cell, _factor, _check_parts
from .exact import ExactSegment, as_fraction
from .history import Design, ZERO, multiply_bounds, ordered


@dataclass(frozen=True)
class CoverState:
    labels: int
    peaks: tuple[F, ...]
    ceilings: tuple[F, ...]
    approved: bool
    done: bool

    @property
    def pvalue(self):
        return 1 / min(self.peaks)


class CoverAccount:
    """History, matched raw or a single composite raw account at every cost."""

    @staticmethod
    def matched_replay(normalized_cells, *, cap, proxy_sd, trace=None):
        """Benchmark-only replay at the same normalized cap and level .05."""
        from .stream_batch import matched_peaks
        return matched_peaks(normalized_cells,cap,proxy_sd,trace=trace)

    @staticmethod
    def replay(design, normalized_cells, *, proxy_sd=None, static_cap=None,
               enclosures=False, trace=None, ons_only=False):
        """Benchmark-only path replay on normalized intervals from score_cover."""
        from .stream_batch import cover_paths
        return cover_paths(design, normalized_cells, proxy_sd=proxy_sd, static_cap=static_cap,
                           enclosures=enclosures, trace=trace, ons_only=ons_only)

    def __init__(
        self, design, U, count, *, mode="historical", weights=None, depth=None
    ):
        if not isinstance(design, Design) or type(count) is not int or count <= 0:
            raise ValueError("expected a Design and a positive number of cells")
        self._U = as_fraction(U)
        if self._U <= 0 or mode not in ("historical", "matched_raw", "composite"):
            raise ValueError("invalid bound or account type")
        self._plan = design
        self._raw = mode != "historical"
        if mode == "composite":
            local, self._wa, self._rates, values = _funding(
                design, self._U, (F(1, 3),) * 3 if weights is None else weights, depth
            )
        else:
            if weights is not None or depth is not None:
                raise ValueError("weights and depth apply only to composite")
            local, self._wa, self._rates, values = design, F(1), (), ()
        self._extra = [values] * count
        self._cells = tuple(
            _Cell(design.c / self._U, local.radius, design.digits) for _ in range(count)
        )
        self._history = (ZERO,) * count
        self._invalid = False
        ones = (F(1),) * count
        self._state = CoverState(0, ones, ones, False, False)

    @property
    def state(self):
        if self._invalid:
            raise RuntimeError("invalidated cover")
        return self._state

    def observe(self, row):
        past = self.state
        if past.done:
            raise RuntimeError("stream already stopped")
        self._invalid = True
        ranges = tuple(
            tuple(as_fraction(x) for x in ordered(pair)) for pair in ordered(row)
        )
        if len(ranges) != len(self._cells) or any(
            not a <= b <= self._U for a, b in ranges
        ):
            raise ValueError("invalid score cover")
        plan = self._plan
        t = past.labels + 1
        lower, upper = [], []
        for k, (cell, stake, z) in enumerate(
            zip(self._cells, self._history, ranges, strict=True)
        ):
            cell.wealth = multiply_bounds(
                cell.wealth, _factor(stake, z, self._raw), plan.digits
            )
            self._extra[k] = tuple(
                multiply_bounds(w, _factor(rate, z, True), plan.digits)
                for w, rate in zip(self._extra[k], self._rates, strict=True)
            )
            lo, hi = _sum((_product((self._wa,) * 2, cell.wealth), *self._extra[k]))
            lower.append(max(past.peaks[k], lo))
            upper.append(max(past.ceilings[k], hi))
            cell.add(*z)
        success = plan.alpha * min(lower) >= 1
        done = success or t == plan.n
        if not done and t >= plan.m:
            self._history = tuple(c.stake() for c in self._cells)
        self._state = CoverState(t, tuple(lower), tuple(upper), success, done)
        self._invalid = False
        return self.state


def verify_cover(design, model, rows, *, parts, **settings):
    """Generate score intervals from the two built-in geometries."""
    _check_parts(parts)
    if isinstance(model, ExactSegment):
        count = parts
    elif isinstance(model, OffsetRectangle):
        count = parts ** sum(
            lo < hi for lo, hi in (model.candidate_offsets, model.baseline_offsets)
        )
    else:
        raise TypeError("expected ExactSegment or OffsetRectangle")
    account = CoverAccount(design, model.U, count, **settings)
    for pair in ordered(rows):
        x, y = ordered(pair)
        if isinstance(model, ExactSegment):
            scores = model.contrast_cells(x, y, parts)
        else:
            scores = model.score_cells(x, y, parts)
        if account.observe(scores).done:
            break
    return account.state
