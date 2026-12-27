"""Transform and first-passage diagnostics for specified finite score laws.

A floating calculation proposes witnesses. Separate rational inequalities in
check_historical and check_raw bound the rates. Neither enters verification.
A small numerical gap is not proof of an asymptotic tie.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import exp, floor, fsum, inf, isfinite, isqrt, lcm, log, sqrt
from statistics import NormalDist

import numpy as np

from .exact import NormalizedGain, _items


def _rational(x):
    if isinstance(x, NormalizedGain):
        raise ValueError("expected original contrast Z, received normalized gain")
    if isinstance(x, (bool, np.bool_)):
        raise TypeError("expected a real number")
    if isinstance(x, (float, np.floating)):
        if not isfinite(x):
            raise ValueError("expected a finite real number")
        return F.from_float(float(x))
    value = F(x)
    return F(int(value.numerator), int(value.denominator))


def _num(value):
    f = float(value)
    if not isfinite(f) or (not f and value):
        raise ArithmeticError("value outside numerical range")
    return f


def _alpha(value):
    p = _num(_rational(value))
    if not 0 < p < 1:
        raise ValueError("expected a level strictly between zero and one")
    return p


def _size(n):
    if type(n) is not int or n <= 0:
        raise ValueError("expected a positive integer")
    return n


def _atoms(law):
    masses = {}
    for item in _items(law):
        z, prob = map(_rational, _items(item))
        if not 0 <= prob <= 1:
            raise ValueError("invalid probability")
        if prob:
            masses[z] = masses.get(z, F(0)) + prob
    if sum(masses.values()) != 1:
        raise ValueError("probabilities must sum to unity exactly")
    if max(masses) <= 0 or sum(z * p for z, p in masses.items()) >= 0:
        raise ValueError(
            "need a negative mean and positive probability of a positive score"
        )
    return tuple(sorted(masses.items()))


def _array(atoms):
    z = np.array([_num(x) for x, _ in atoms])
    p = np.array([_num(prob) for _, prob in atoms])
    if len(set(z)) != len(z) or fsum(z * p) >= 0:
        raise ArithmeticError("precision loss in the score law")
    return z, p


def _tilt(logp, exponent):
    """Return log partition and normalized weights without positive overflow."""
    a = logp + exponent
    pivot = np.max(a, axis=-1, keepdims=True)
    weights = np.exp(a - pivot)
    denom = np.sum(weights, axis=-1, keepdims=True)
    return np.squeeze(pivot + np.log(denom), axis=-1), weights / denom


def _minimum(z, p):
    """Minimize the one-dimensional log MGF on the nonnegative half-line."""
    if fsum(z * p) >= 0:
        return 0.0, 0.0, p
    scale = max(abs(z))
    z = z / scale
    right = 1.0
    lp = np.log(p)
    while True:
        _, q = _tilt(lp, right * z)
        if fsum(q * z) >= 0:
            break
        right *= 2
        if not isfinite(right):
            raise ArithmeticError("could not bracket tilt")
    left = 0.0
    for _ in range(110):
        t = (left + right) / 2
        _, q = _tilt(lp, t * z)
        if fsum(q * z) < 0:
            left = t
        else:
            right = t
    t = (left + right) / 2
    k, q = _tilt(lp, t * z)
    if not isfinite(t / scale) or abs(fsum(q * z)) > 1e-9 * fsum(q * abs(z)):
        raise ArithmeticError("unresolved centered tilt")
    if -k <= 1e-14:
        raise ArithmeticError("rate too close to zero for binary64")
    return float(t / scale), float(-k), q


@dataclass(frozen=True)
class DynamicTerms:
    t: float
    information: float
    variance: float
    s: float
    skew: float
    residual: float
    gamma: float
    xi: float

    def log_miss_terms(self, n, alpha):
        """The displayed terms of log V_n only. O(1) remains unknown."""
        _size(n)
        quantile = -NormalDist().inv_cdf(_alpha(alpha))
        return (-n * self.information, sqrt(n) * self.s * quantile, self.gamma * log(n))


def _dynamic(z, p):
    t, information, q = _minimum(z, p)
    scale = max(abs(z))
    x = z / scale
    sd = sqrt(fsum(q * x**2))
    if sd == 0:
        raise ArithmeticError("unresolved tilted variance")
    y = -x / sd
    skew = fsum(q * y**3)
    residual = 0.0 if len(z) == 2 else fsum(q * (y * y - 1 - skew * y) ** 2)
    variance = float(sd * scale) ** 2
    s = t * sd * scale
    gamma = s * s * residual / 8 - 0.5
    xi = skew / 6 - s * residual / 4
    if variance == 0 or not all(
        map(isfinite, (variance, s, skew, residual, gamma, xi))
    ):
        raise ArithmeticError("unresolved tilted moments")
    return DynamicTerms(
        t, information, variance, float(s), skew, residual, float(gamma), float(xi)
    )


def dynamic_terms(law):
    """Known-law coefficients in the main note, p. XXXVII."""
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        return _dynamic(*_array(_atoms(law)))


def _raw_gain_bounds(value):
    """Enclose -log(1-value) for rational value < 1, even at tiny scales."""
    lo, hi = _logs(1 / (1 - value))
    # Supporting lines for log at 1 and at 1-value. The gap is quadratic
    # in value while the absolute precision of _logs is fixed.
    return max(lo, value), min(hi, value / (1 - value))


def _zero_rate(atoms, stake, n, alpha):
    """Check a near-zero drift by clearing rational weights in the log sum.

    Only used when the sign is unresolved. Bound the size of the exact
    product and leave difficult signs unresolved rather than guessing zero.
    """
    factors = [(1 - stake * x, p) for x, p in atoms]
    if n is not None:
        factors.append((alpha, F(1, n)))
    common = lcm(*(p.denominator for _, p in factors))
    budget = 1_000_000
    product_value = F(1)
    for factor, p in factors:
        power = (p * common).numerator
        budget -= power * max(
            factor.numerator.bit_length(), factor.denominator.bit_length()
        )
        if budget < 0:
            return False
        product_value *= factor**power
    return product_value <= 1


def raw_rate(law, stake, *, U, c, n=None, alpha=None):
    """I(lambda,0) for a fixed positive bet, or I(lambda,D/(n lambda)).

    n is the number of eligible draws. A literal zero stake never wins.
    Use dynamic_terms(law).information for the vanishing-stake limit.
    """
    atoms = _atoms(law)
    U, c, stake = map(_rational, (U, c, stake))
    if U <= 0 or not 0 < c < 1 or not 0 <= stake <= c / U or atoms[-1][0] > U:
        raise ValueError("invalid endpoint, cap or stake")
    if (n is None) != (alpha is None):
        raise ValueError("provide both n and alpha, or neither")
    lo = hi = F(0)
    if n is not None:
        _size(n)
        alpha = _rational(alpha)
        if not 0 < alpha < 1:
            raise ValueError("expected a level strictly between zero and one")
        lo, hi = (x / n for x in _raw_gain_bounds(1 - alpha))
    if stake == 0:
        return 0.0
    bounds = [_raw_gain_bounds(stake * x) for x, _ in atoms]
    probs = tuple(p for _, p in atoms)
    if lo + sum(p * a for (a, _), p in zip(bounds, probs)) >= 0:
        return 0.0
    if hi + sum(p * b for (_, b), p in zip(bounds, probs)) >= 0:
        if _zero_rate(atoms, stake, n, alpha):
            return 0.0
        raise ArithmeticError("unresolved log drift, use check_raw for bounds")

    # The transform minimizes over all nonnegative tilts. Scale the entire
    # shifted vector in rational arithmetic before converting to binary64.
    # The factor two on these midpoints is common and cancels as well.
    values = [a + b + lo + hi for a, b in bounds]
    scale = max(map(abs, values))
    gains = np.array([_num(x / scale) for x in values])
    p = np.array([_num(weight) for weight in probs])
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        if len(set(gains)) != len(gains) or fsum(gains * p) >= 0:
            raise ArithmeticError("precision loss in the raw transform")
        return _minimum(gains, p)[1]


@dataclass(frozen=True)
class JointExpansion:
    local: tuple[DynamicTerms, ...]
    coordinates: tuple[tuple[float, ...], ...]
    occupied: int
    leading: float
    log_sum: float
    effective_gamma: float
    relative_log_sum: float


def _independent_rows(rows):
    """Select independent observation differences as tilt coordinates."""
    pivots = {}
    for row in rows[1:]:
        vector = [v - u for v, u in zip(row, rows[0])]
        work = vector.copy()
        for pos, base in pivots.items():
            if work[pos]:
                work = [a - work[pos] * b for a, b in zip(work, base)]
        if any(work):
            pos = next(i for i, x in enumerate(work) if x)
            pivots[pos] = [x / work[pos] for x in work]
            yield vector


def _cube_indices(coordinate, n, closed):
    """Exact floor and boundary test for sqrt(n) times a binary64 coordinate."""
    x = F.from_float(coordinate)
    a = n * x.numerator**2
    b = x.denominator**2
    root = isqrt(a // b)
    boundary = root**2 * b == a
    i = root if x >= 0 else -root - int(not boundary)
    return (i - 1, i) if closed and boundary else (i,)


def joint_expansion(rows, *, n, alpha, closed=True, max_cubes=100000):
    """Joint logarithmic sum on a finite family of shared-observation scores.

    rows contains (tuple_of_scores, probability), one score per cost.
    Closed grid boundaries use binary64 coordinates. Changing to half-open
    cells changes the answer by at most dimension * log(2) in exact arithmetic.
    """
    if _size(n) < 2 or type(closed) is not bool:
        raise ValueError("need n > 1 and boolean closed")
    _size(max_cubes)
    data = []
    for entry in _items(rows):
        row, p = _items(entry)
        row = tuple(map(_rational, _items(row)))
        p = _rational(p)
        if not row or not 0 <= p <= 1 or (data and len(row) != len(data[0][0])):
            raise ValueError(
                "expected score vectors of a fixed positive dimension and valid masses"
            )
        if p:
            data.append((row, p))
    if not data:
        raise ValueError("empty observation law")
    vectors, weights = zip(*data)
    terms = tuple(dynamic_terms(tuple(zip(col, weights))) for col in zip(*vectors))
    basis = tuple(_independent_rows(vectors))
    coords = tuple(
        tuple(_num(vec[j] * F(row.t)) for vec in basis) for j, row in enumerate(terms)
    )
    # Treat estimated coefficients as dyadics. First remove the common
    # leading term, then add the logarithmic terms. Even the difference
    # between two leading terms can be lost if each is rounded separately.
    quantile = -NormalDist().inv_cdf(_alpha(alpha))
    scale = F(sqrt(n)) * F(quantile)
    leading = tuple(-n * F(term.information) + scale * F(term.s) for term in terms)
    largest = max(leading)
    ln = log(n)
    maxima = {}
    for term, point, base in zip(terms, coords, leading):
        relative = _num(base - largest + F(term.gamma) * F(ln))
        cells = []
        count = 1
        for coordinate in point:
            cells.append(_cube_indices(coordinate, n, closed))
            count *= len(cells[-1])
            if count > max_cubes:
                raise ValueError("too many boundary cubes")
        for key in product(*cells):
            maxima[key] = max(maxima.get(key, -inf), relative)
            if len(maxima) > max_cubes:
                raise ValueError("too many occupied cubes")
    pivot = max(maxima.values())
    relative_sum = pivot + log(fsum(exp(value - pivot) for value in maxima.values()))
    log_sum = _num(largest + F(relative_sum))
    return JointExpansion(
        terms,
        coords,
        len(maxima),
        _num(largest),
        log_sum,
        relative_sum / ln,
        relative_sum,
    )


@dataclass(frozen=True)
class PrimalWitness:
    """Finite list on the sorted score support. Every row sums to unity."""

    support: tuple[float, ...]
    pilot: tuple[float, ...]
    lengths: tuple[float, ...]
    active: tuple[tuple[float, ...], ...]
    score: float
    cost: float


@dataclass(frozen=True)
class DualCell:
    lower_a: float
    upper_a: float
    h: float
    xi_nonzero: float
    value: float


@dataclass(frozen=True)
class HistoricalRate:
    pilot_ratio: F
    lower: float
    upper: float
    primal: PrimalWitness
    dual: tuple[DualCell, ...]
    panels: int
    law: tuple[tuple[F, F], ...]

    @property
    def per_total(self):
        return self.lower / (1 + self.pilot_ratio), self.upper / (1 + self.pilot_ratio)

    def compare(self, raw, *, immediate=False, margin=1e-9):
        """Numerical direction against a tagged fixed raw exponent."""
        _require_fixed(raw, self.law)
        if not isfinite(margin) or margin < 0 or type(immediate) is not bool:
            raise ValueError("invalid rate or comparison settings")
        lo, hi = self.per_total if immediate else (self.lower, self.upper)
        if raw.lower > hi + margin:
            return "raw"
        if lo > raw.upper + margin:
            return "historical"
        return "unresolved"


class _ScoreLaw:
    def __init__(self, z, p, ratio, panels):
        self.original = tuple(map(float, z))
        self.z = z / np.max(abs(z))
        self.p = p
        self.keep = z != 0
        self.zero = float(p[~self.keep].sum())
        self.positive = float(p[self.keep].sum())
        self.x = self.z[self.keep]
        self.x2 = self.x**2
        if min(self.x2) < 1e-15:
            raise ArithmeticError("score support has excessive dynamic range")
        self.r = ratio
        self.panels = panels
        self.lp = np.log(p)
        self.lpn = np.log(p[self.keep] / self.positive)
        self.z2 = self.z**2
        self.center, self.info, _ = _minimum(self.z, p)
        self.center_non, self.info_non, _ = _minimum(
            self.x, p[self.keep] / self.positive
        )
        self.most_positive = self.z.argmax()

    def duration(self, xi):
        """Map the conditional nonzero dual level to the full law and derivative."""
        if not self.zero:
            return xi, 1.0
        a, b = log(self.positive) - xi, log(self.zero)
        total = np.logaddexp(a, b)
        return -float(total), exp(a - total)

    def transform(self, u, h, xi):
        """Evaluate the perspective 2u*zeta(h/u,xi) and the conditional tilt."""
        w = h / u[:, None]
        a = self.lpn + w * self.x + xi
        # At the minimum of these line roots all terms are <= 1 and one is 1.
        upper = np.min(-a / self.x2, axis=1)
        # Solve for the difference, avoiding cancellation with a large root.
        offset = a + upper[:, None] * self.x2
        y = np.zeros(len(u))
        for _ in range(80):
            value, q = _tilt(offset, y[:, None] * self.x2)
            if np.max(abs(value)) < 5e-13:
                return 2 * u * (upper + y), q
            y -= value / (q @ self.x2)
        raise ArithmeticError("quadratic transform root unresolved")

    def objective(self, a, h, xi):
        """Concave dual at one outer point, evaluated using midpoint quadrature."""
        n = self.panels
        delta = (1 - a) / n
        u = a + (np.arange(n) + 0.5) * delta
        values, q = self.transform(u, h, xi)
        weight = delta / (a * a)
        d = weight * np.sum(values)
        logm, pilot = _tilt(self.lp, -d * self.z2)
        v = pilot @ self.z2
        level, prob = self.duration(xi)
        f = level - self.r * logm
        return float(f), (q, pilot, prob, v, u, weight)

    def derivatives(self, state):
        q, pilot, prob, v, u, weight = state
        sq = q @ self.x2
        ratio = (q @ self.x) / sq
        grad = -2 * weight * np.array([np.sum(ratio), np.sum(u / sq)])
        A = self.x - ratio[:, None] * self.x2
        B = 1 - self.x2 / sq[:, None]
        xx = np.sum(np.sum(q * A * A, axis=1) / (u * sq))
        xy = np.sum(np.sum(q * A * B, axis=1) / sq)
        yy = np.sum(np.sum(q * B * B, axis=1) * u / sq)
        cov = pilot @ (self.z2 - v) ** 2
        curvature = self.r * (
            2 * weight * v * np.array([[xx, xy], [xy, yy]]) + cov * np.outer(grad, grad)
        )
        curvature[1, 1] += prob * (1 - prob)
        return self.r * v * grad + np.array([0.0, prob]), curvature

    def maximize(self, a):
        # This is a witness search only. Validity of a reported real-arithmetic
        # bound does not require convergence of Newton's method or this fit.
        params = np.array([self.center_non * (1 - a) / (-log(a)), self.info_non])
        value, state = self.objective(a, *params)
        for _ in range(22):
            grad, curvature = self.derivatives(state)
            norm = max(abs(grad))
            if norm < 1e-9:
                break
            ridge = 1e-11 * max(1.0, float(np.max(abs(curvature))))
            try:
                direction = np.linalg.solve(curvature + ridge * np.eye(2), grad)
            except np.linalg.LinAlgError:
                direction = grad / norm
            direction /= max(1.0, max(abs(direction)) / (1 + max(abs(params))))
            accepted = False
            for _ in range(14):
                trial = params + direction
                if (
                    0 < trial[0] < 8 * self.center_non
                    and -min(8.0, 16 * self.r) < trial[1] < 12
                ):
                    v, s = self.objective(a, *trial)
                    if v >= value + 1e-5 * (grad @ direction):
                        value, state, params, accepted = v, s, trial, True
                        break
                direction *= 0.5
            if not accepted:
                break
        return params, state

    def lower_bound(self, left, right, h, xi):
        # The perspective k(u) is concave. Integrate its chord on [left,right]
        # exactly as a function of the moving lower integration limit.
        grid = np.linspace(right, 1, self.panels + 1)
        if left:
            val, _ = self.transform(np.concatenate(([left], grid)), h, xi)
            at_left, values = val[0], val[1:]
        else:
            values, _ = self.transform(grid, h, xi)
            at_left = -2 * h / min(self.x[self.x > 0])
        integral = (
            (1 - right)
            * (sum(values[1:-1]) + 0.5 * (values[0] + values[-1]))
            / self.panels
        )
        slope = (values[0] - at_left) / (right - left)
        intercept = at_left - slope * left
        total = integral + right * (intercept + slope * right / 2)

        # (integral of the chord from a to right + integral)/a**2
        # is quadratic in 1/a. Check both endpoints and the vertex.
        def bound(a):
            return (integral + (right - a) * (values[0] - slope * (right - a) / 2)) / (
                a * a
            )

        d = bound(right)
        if left:
            d = min(d, bound(left))
        elif total <= 0:
            return 0.0
        if total > 0 and intercept > 0 and left < 2 * total / intercept < right:
            d = min(d, bound(2 * total / intercept))
        level, _ = self.duration(xi)
        m, _ = _tilt(self.lp, -d * self.z2)
        return max(0.0, float(level - self.r * m))

    def witness(self, state):
        q, pilot, prob, v, u, _ = state
        if v <= 0 or prob <= 0:
            return None
        first = self.r * v
        law = np.zeros((len(q), len(self.p)))
        law[:, self.keep] = prob * q
        if self.zero:
            law[:, ~self.keep] = 1 - prob
        length = u / (q @ self.x2)
        length /= np.sum(length)

        # Strict primal feasibility is checked on the actual finite list.
        def mix(amount):
            rows = (1 - amount) * law
            rows[:, self.most_positive] += amount
            energy = np.concatenate(
                ([first], first + np.cumsum(length * (rows @ self.z2)))
            )
            denom = np.sqrt(energy[1:]) + np.sqrt(energy[:-1])
            return 2 * fsum(length * (rows @ self.z) / denom), rows

        score, rows = mix(0.0)
        if score <= 1e-9:
            lo, hi = 0.0, 1.0
            for _ in range(38):
                mid = (lo + hi) / 2
                if mix(mid)[0] > 1e-9:
                    hi = mid
                else:
                    lo = mid
            score, rows = mix(hi)
        if score <= 0 or min(length) <= 0:
            return None

        def entropy(weights):
            logw = np.zeros_like(weights)
            np.log(weights, where=weights > 0, out=logw)
            return np.sum(weights * (logw - self.lp), axis=-1)

        cost = self.r * entropy(pilot) + length @ entropy(rows)
        return PrimalWitness(
            self.original,
            tuple(map(float, pilot)),
            tuple(map(float, length)),
            tuple(tuple(map(float, r)) for r in rows),
            float(score),
            float(cost),
        )

    def cell(self, left, right):
        a = (left + right) / 2
        (h, xi), state = self.maximize(a)
        # Infeasible energy ratios can have infinite dual optima. Modest
        # finite levels avoid cancellation and suffice for useful witnesses.
        xi = min(12.0, max(-min(8.0, 16 * self.r), float(xi)))
        low = self.lower_bound(left, right, h, xi)
        # A pilot-only witness is useful at singular energy ratios. Select
        # z directly and invert the conditional transform at zero tilt.
        for z in (right, -(1 - left)):
            trial = -float(_tilt(self.lpn, z * self.x2)[0])
            test = self.lower_bound(left, right, 0.0, trial)
            if test > low:
                low, h, xi = test, 0.0, trial
        if low < 0.95 * self.info and self.info > 0.1:
            for weight, level in (
                (0.4, 0.8),
                (0.5, 0.2),
                (0.65, 0.5),
                (0.25, 0.8),
                (0.8, 0.15),
            ):
                point, trial = weight * self.center_non, level * self.info_non
                test = self.lower_bound(left, right, point, trial)
                if test > low:
                    low, h, xi = test, point, trial
        return DualCell(left, right, float(h), float(xi), low), self.witness(state)


def historical_rate(law, pilot_ratio, *, panels=48, cells=32, tol=1e-4):
    """Estimate a global bracket for J_P(m/k), per active observation.

    The lower witness covers the whole compactified outer domain and the
    upper witness is a finite strictly feasible list. The inequalities are
    exact in real arithmetic. Floating evaluations are *not* certificates.
    cells caps the number of intervals. tol is an early-exit criterion only.
    Inspect the returned gap. There is no guarantee tol was reached.
    """
    ratio = _rational(pilot_ratio)
    r = _num(ratio)
    if r <= 0 or not isfinite(tol) or tol < 0 or _size(panels) < 2 or _size(cells) < 2:
        raise ValueError("invalid split or search settings")
    atoms = _atoms(law)
    z, p = _array(atoms)
    with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
        dist = _ScoreLaw(z, p, r, panels)
        base = sqrt(r / (1 + r))
        if not 0 < base < 1:
            raise ArithmeticError("unresolved pilot ratio")
        _, state = dist.maximize(base)
        # A constant centered tilt, perturbed toward the positive atom, gives
        # an independent initial feasible list even at extreme energy ratios.
        _, _, centered = _minimum(dist.x, dist.p[dist.keep] / dist.positive)
        _, prob = dist.duration(dist.info_non)
        baseline = dist.witness(
            (centered[None, :], dist.p, prob, dist.p @ dist.z2, np.ones(1), 1)
        )
        candidates = [w for w in (baseline, dist.witness(state)) if w is not None]
        best = min(candidates, key=lambda w: w.cost, default=None)
        cover = []

        def add(a, b):
            nonlocal best
            cell, upper = dist.cell(a, b)
            cover.append(cell)
            if upper is not None and (best is None or upper.cost < best.cost):
                best = upper

        add(0.0, base)
        add(base, 1.0)
        strongest = tuple(cover)
        while len(cover) < cells:
            worst = min(cover, key=lambda box: box.value)
            if best is not None and best.cost - worst.value <= tol:
                break
            mid = (worst.lower_a + worst.upper_a) / 2
            if not worst.lower_a < mid < worst.upper_a:
                break
            cover.remove(worst)
            add(worst.lower_a, mid)
            add(mid, worst.upper_a)
            if min(box.value for box in cover) >= min(box.value for box in strongest):
                strongest = tuple(cover)
        cover = strongest
        lower = min(cell.value for cell in cover)
        if best is None or lower > best.cost or lower > dist.info + 1e-11:
            raise ArithmeticError("inconsistent numerical witnesses")
        return HistoricalRate(
            ratio,
            lower,
            best.cost,
            best,
            tuple(sorted(cover, key=lambda x: x.lower_a)),
            panels,
            atoms,
        )


# An independent verifier treats floating outputs as guesses for rationals.
# Every inequality below uses integers and Fraction only.
_UNIT = 1 << 128


def _exp_upper(x):
    """exp(x) <= (1-x/m)^(-m). Round upward after each squaring."""
    if x > 1024:
        raise ArithmeticError("positive exponent beyond the witness budget")
    m = 1 << 64
    n, d = x.numerator, x.denominator
    y = -((-_UNIT * m * d) // (m * d - n))
    for _ in range(64):
        y = -((-y * y) // _UNIT)
    return F(y, _UNIT)


def _log_component(x):
    """Enclose log(x) on [1,2] by the positive series for twice atanh."""
    n, d = x.numerator - x.denominator, x.numerator + x.denominator
    a = _UNIT * n // d
    b = -((-_UNIT * n) // d)
    lo, hi = a, b
    low = high = 0
    for i in range(1, 55, 2):
        low += lo // i
        high += -((-hi) // i)
        lo = lo * a * a // (_UNIT * _UNIT)
        hi = -((-hi * b * b) // (_UNIT * _UNIT))
    return F(2 * low, _UNIT), F(2 * high, _UNIT) + F(9 * hi, 4 * 55 * _UNIT)


_LN2 = _log_component(F(2))


def _logs(x):
    if x <= 0:
        raise ArithmeticError("nonpositive log argument")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2) ** k:
        k -= 1
    lo, hi = _log_component(x / F(2) ** k)
    a, b = sorted(k * t for t in _LN2)
    return lo + a, hi + b


def _probabilities(row):
    """Dyadic probabilities summing to exactly one."""
    unit = 1 << 86
    if not row or min(row) < 0:
        raise ValueError("invalid witness probabilities")
    values = [floor(F(x) * unit) for x in row]
    values[values.index(max(values))] += unit - sum(values)
    if min(values) < 0:
        raise ValueError("invalid witness probabilities")
    return tuple(F(x, unit) for x in values)


def _entropy_upper(q, p):
    return sum(a * _logs(a / b)[1] for a, b in zip(q, p) if a)


def _sqrt_bounds(x):
    if x < 0:
        raise ArithmeticError("negative energy")
    t = isqrt((x.numerator * _UNIT * _UNIT) // x.denominator)
    return F(t, _UNIT), F(t + 1, _UNIT)


def _strict_cost(witness, z, p, r):
    """Check strict score feasibility and bound the entropy of the rational list."""
    count = len(witness.lengths)
    if (
        not count
        or len(witness.active) != count
        or any(len(row) != len(p) for row in (witness.pilot,) + witness.active)
    ):
        raise ValueError("incompatible primal witness")
    pilot = _probabilities(witness.pilot)
    lengths = _probabilities(witness.lengths)
    energy = r * sum(w * x * x for w, x in zip(pilot, z))
    if energy <= 0 or min(lengths) <= 0:
        raise ArithmeticError("degenerate pilot or block")
    cost = r * _entropy_upper(pilot, p)
    score = F(0)
    previous = _sqrt_bounds(energy)
    for duration, row in zip(lengths, witness.active):
        q = _probabilities(row)
        cost += duration * _entropy_upper(q, p)
        mean = sum(w * x for w, x in zip(q, z))
        energy += duration * sum(w * x * x for w, x in zip(q, z))
        current = _sqrt_bounds(energy)
        side = int(mean >= 0)
        denom = previous[side] + current[side]
        if denom <= 0:
            raise ArithmeticError("unresolved pilot energy")
        # Round downward before adding to avoid denominator growth.
        score += F(floor(2 * duration * mean * _UNIT / denom), _UNIT)
        previous = current
    if score <= 0:
        raise ArithmeticError("strict primal feasibility unresolved")
    return cost


def _verified_cell(cell, dist, z, p, r):
    left, right, h = map(F, (cell.lower_a, cell.upper_a, cell.h))
    if not 0 <= left < right <= 1 or h < 0:
        raise ValueError("invalid dual cell")
    n = dist.panels
    points = [left] + [right + (1 - right) * F(i, n) for i in range(n + 1)]
    # Approximate only the proposed heights. No approximate score, transform
    # root, normalization, or dual objective enters the actual inequalities.
    nodes = np.array([float(t) for t in points if t])
    proposal, _ = dist.transform(nodes, float(h), cell.xi_nonzero)
    heights = list(map(F, proposal.tolist()))
    if not left:
        heights.insert(0, -2 * h / min(x for x in z if x > 0))
    # Selecting xi = -log(max transformed mass) makes all proposed heights
    # simultaneous lower witnesses to 2*u*zeta(h/u,xi).
    maximum = F(0)
    for u, k in zip(points, heights):
        if u:
            mass = sum(
                w * _exp_upper((h * x + k * x * x / 2) / u) for x, w in zip(z, p)
            )
            maximum = max(maximum, mass)
    left_height = heights[0]
    right_height = heights[1]
    area = (1 - right) * (sum(heights[2:-1]) + (right_height + heights[-1]) / 2) / n
    slope = (right_height - left_height) / (right - left)
    intercept = left_height - slope * left
    const = area + right * intercept + slope * right * right / 2

    # Minimize const/a² - intercept/a - slope/2 on the whole cell.
    def parabola(t):
        return const * t * t - intercept * t - slope / 2

    d = parabola(1 / right)
    if left:
        d = min(d, parabola(1 / left))
    elif const < 0 or (const == 0 and intercept > 0):
        return F(0)
    if const > 0 and intercept > 0 and left < 2 * const / intercept < right:
        d = min(d, parabola(intercept / (2 * const)))
    if d < -1024:
        return F(0)
    pilot = sum(w * _exp_upper(-d * x * x) for x, w in zip(z, p))
    return max(F(0), -_logs(maximum)[1] - r * _logs(pilot)[1])


@dataclass(frozen=True)
class RateInterval:
    """Rational bounds and the domain and time convention they refer to."""

    lower: F
    upper: F
    kind: str = "unclassified"
    law: tuple[tuple[F, F], ...] = ()
    pilot_ratio: F | None = None
    stake: F | None = None
    n: int | None = None
    alpha: F | None = None


def _require_fixed(raw, law):
    if (
        not isinstance(raw, RateInterval)
        or raw.kind != "raw_fixed"
        or raw.n is not None
        or raw.alpha is not None
        or raw.stake is None
        or raw.pilot_ratio is not None
        or not 0 <= raw.lower <= raw.upper
    ):
        raise ValueError("expected check_raw for a fixed stake without n or alpha")
    if not law or raw.law != law:
        raise ValueError("the score laws must agree")


def check_historical(law, pilot_ratio, result):
    """Check the primal and dual by rational weak inequalities independently.

    Supply the original data and exact pilot ratio. A floating historical_rate
    result proposes a cover and distributions, never trusted objective values.
    """
    r = _rational(pilot_ratio)
    if r <= 0 or _size(result.panels) < 2:
        raise ValueError("invalid ratio or panel count")
    atoms = _atoms(law)
    if result.law != atoms or result.pilot_ratio != r:
        raise ValueError("the proposed score law and pilot ratio must match the check")
    scores, p = zip(*atoms)
    scale = max(map(abs, scores))
    z = tuple(x / scale for x in scores)
    high = _strict_cost(result.primal, z, p, r)
    dist = _ScoreLaw(*_array(atoms), float(r), result.panels)
    left = F(0)
    bounds = []
    for cell in result.dual:
        if left != F(cell.lower_a):
            raise ValueError("gap in dual cover")
        bounds.append(_verified_cell(cell, dist, z, p, r))
        left = F(cell.upper_a)
    if left != 1:
        raise ValueError("incomplete dual cover")
    low = min(bounds)
    if high < low:
        raise ArithmeticError("inconsistent rational witnesses")
    return RateInterval(low, high, "historical", atoms, pilot_ratio=r)


def check_raw(law, stake, *, U, c, n=None, alpha=None):
    """Rational bounds on I_lambda or its moving-deadline transform.

    The upper witness is an explicit probability vector with nonnegative
    mean transformed score. The lower witness is a single Chernoff tilt.
    """
    atoms = _atoms(law)
    U, c, stake = map(_rational, (U, c, stake))
    if U <= 0 or not 0 < c < 1 or not 0 <= stake <= c / U or atoms[-1][0] > U:
        raise ValueError("invalid endpoint, cap or stake")
    if (n is None) != (alpha is None):
        raise ValueError("provide both n and alpha, or neither")
    low, high = F(0), F(0)
    level = None
    if n is not None:
        _size(n)
        level = _rational(alpha)
        if not 0 < level < 1:
            raise ValueError("invalid alpha")
        low, high = (x / n for x in _raw_gain_bounds(1 - level))

    def interval(lo, hi):
        kind = "raw_fixed" if n is None else "raw_deadline_transform"
        return RateInterval(lo, hi, kind, atoms, stake=stake, n=n, alpha=level)

    if stake == 0:
        return interval(F(0), F(0))
    z, p = zip(*atoms)
    # The tangent bounds v <= -log(1-v) <= v/(1-v) remain informative
    # even when the stake lies below the absolute mesh of the log series.
    intervals = [_raw_gain_bounds(stake * x) for x in z]
    base = [a + low for a, _ in intervals]
    top = [b + high for _, b in intervals]
    if sum(w * x for w, x in zip(p, base)) >= 0:
        return interval(F(0), F(0))
    if max(base) <= 0:
        raise ArithmeticError("cannot resolve positive transformed score")
    scale = max(map(abs, base))
    base = [x / scale for x in base]
    top = [x / scale for x in top]
    try:
        t, _, weights = _minimum(
            np.array(list(map(_num, base))), np.array(list(map(_num, p)))
        )
        q = _probabilities(tuple(map(float, weights)))
    except ArithmeticError:
        t, q = 0.0, p
    mean = sum(w * x for w, x in zip(q, base))
    if mean < 0:
        i = base.index(max(base))
        extra = -mean / (base[i] - mean)
        q = tuple((1 - extra) * w + extra * (j == i) for j, w in enumerate(q))
    if t < 0 or min(q) < 0 or sum(q) != 1 or sum(w * x for w, x in zip(q, base)) < 0:
        raise ArithmeticError("failed tilted mass check")
    mass = sum(w * _exp_upper(F(t) * x) for w, x in zip(p, top))
    lower = max(F(0), -_logs(mass)[1])
    higher = _entropy_upper(q, p)
    if lower > higher:
        raise ArithmeticError("inconsistent raw witnesses")
    return interval(lower, higher)


def compare_intervals(historical, raw, *, pilot_ratio, immediate=False):
    """Compare certified limiting rates at the same total budget."""
    r = _rational(pilot_ratio)
    if r <= 0 or type(immediate) is not bool:
        raise ValueError("invalid comparison clock")
    if (
        not isinstance(historical, RateInterval)
        or historical.kind != "historical"
        or historical.pilot_ratio != r
        or not 0 <= historical.lower <= historical.upper
    ):
        raise ValueError("expected check_historical at the specified pilot ratio")
    _require_fixed(raw, historical.law)
    factor = 1 + r if immediate else F(1)
    if historical.lower > raw.upper * factor:
        return "historical"
    if historical.upper < raw.lower * factor:
        return "raw"
    return "unresolved"


@dataclass(frozen=True)
class LogMissRatio:
    """Exact ratio and bounds on its natural logarithm.

    A positive miss divided by zero gives positive infinity. A ratio of
    zero to zero is undefined and all three fields are None.
    """

    ratio: F | float | None
    lower: F | float | None
    upper: F | float | None


def _loss(a, b):
    if b == 0:
        return LogMissRatio(inf, inf, inf) if a else LogMissRatio(None, None, None)
    ratio = a / b
    # Tangents to log also give useful bounds for a ratio close to unity.
    lo, hi = _logs(ratio)
    return LogMissRatio(ratio, max(lo, 1 - 1 / ratio), min(hi, ratio - 1))


@dataclass(frozen=True)
class PolicyLogLoss:
    """Miss probabilities for the same law, total budget, level and cap."""

    n: int
    pilot: int
    raw: bool
    miss: F
    oracle_miss: F
    immediate_raw_miss: F

    @property
    def information(self) -> LogMissRatio:
        """Executable policy relative to the same-clock, same-multiplier optimum."""
        return _loss(self.miss, self.oracle_miss)

    @property
    def clock_penalty(self) -> LogMissRatio:
        """Includes the multiplier difference when the first oracle clips."""
        return _loss(self.oracle_miss, self.immediate_raw_miss)

    @property
    def total(self) -> LogMissRatio:
        """Evaluate directly so a 0/0 component cannot obscure a positive miss."""
        return _loss(self.miss, self.immediate_raw_miss)


def policy_log_loss(lock_text, law, *, max_visits=100_000, max_work=500_000):
    """Evaluate the two comparisons on pp. XXXV–XXXVI for a locked policy.

    Integrate all iid paths, including the pilot, before taking logs.
    The law enters only the outer summation and the two oracle recursions.
    max_work applies separately to each oracle.
    """
    from .advanced import _account, policy_passage
    from .oracle import optimal_deadline

    _, design, U, raw, pilot, _ = _account(lock_text)
    # Preserve both levels of a one-shot iterable for the second oracle.
    atoms = tuple(_items(row) for row in _items(law))
    result = policy_passage(lock_text, atoms, max_visits=max_visits, max_work=max_work)
    miss = 1 - result.certified_power
    oracle = 1 - result.optimal_power
    immediate = optimal_deadline(
        atoms,
        n=design.n,
        m=0,
        alpha=design.alpha,
        U=U,
        c=design.c,
        multiplier="raw",
        max_work=max_work,
    ).miss
    if not 0 <= immediate <= oracle <= miss <= 1:
        raise ArithmeticError("inconsistent miss probabilities across clocks")
    return PolicyLogLoss(design.n, pilot, raw, miss, oracle, immediate)
