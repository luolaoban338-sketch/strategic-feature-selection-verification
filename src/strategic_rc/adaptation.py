"""Predictable feedback for the information regimes in the proof companion.

Use adaptive_account or verify_adaptive to bind the choice of multiplier.
Only the stake calculation uses mpmath. The executed action is a rational in
[0,c/U] and settlement uses the existing sequential.Account implementation.
These are numerical reference policies, not finite-precision rate theorems.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction as F
from functools import lru_cache
from math import isfinite, prod

from mpmath import mp

from .exact import as_fraction
from .history import Design, ONE, multiply_bounds, ordered
from .sequential import Account, Past


def block_lengths(N, start=1):
    """Mirror dyadic wings around a central block (pp. CIII and CXCIV)."""
    if type(N) is not int or type(start) is not int or not 1 <= start <= N:
        raise ValueError("require positive integer start <= N")
    wing = []
    length = start
    while 6 * length <= N + 2 * start:
        wing.append(length)
        length *= 2
    return (*wing, N - 2 * (length - start), *reversed(wing))


def _context(dps):
    if type(dps) is not int or dps < 20:
        raise ValueError("dps must be an integer >= 20")
    ctx = mp.clone()
    ctx.dps = dps + 16
    return ctx


def _real(ctx, x):
    return ctx.mpf(x.numerator) / x.denominator


def _rational(ctx, x):
    if not ctx.isfinite(x):
        raise ArithmeticError("nonfinite numerical action")
    return F(ctx.nstr(x, ctx.dps - 16))


def _project(x, low, high):
    return min(high, max(low, x))


def feedback_inputs(terms, *, disclose_xi):
    """Lock only the chosen tilted inputs of an external finite-law diagnostic.

    The decimal strings preserve each binary64 value exactly, including in
    JSON locks. This conversion does not certify the accuracy of that value
    relative to the population quantity. No law or additional input travels
    with the lock. Call before verification, never on the tested observations.
    """
    from .rates import DynamicTerms

    if not isinstance(terms, DynamicTerms) or type(disclose_xi) is not bool:
        raise TypeError("expected DynamicTerms and an explicit boolean disclose_xi")

    def token(x):
        if type(x) is not float or not isfinite(x):
            raise ValueError("expected a finite binary64 parameter")
        return str(Decimal.from_float(x))

    if not terms.variance > 0:
        raise ValueError("positive tilted variance required")
    result = dict(
        v_star=token(terms.variance), parameter_source="dynamic_terms_binary64"
    )
    if disclose_xi:
        result["xi"] = token(terms.xi)
    return result


def _inputs(v_star, xi, source):
    """The only float bridge is for deliberately disclosed scalar parameters."""
    if v_star is None:
        if xi is not None or source is not None:
            raise ValueError("xi or parameter_source requires v_star")
        return None, None, "undisclosed"
    if source not in (None, "dynamic_terms_binary64"):
        raise ValueError("unknown parameter_source")
    binary = type(v_star) is float or type(xi) is float

    def read(x):
        if type(x) is float:
            if not isfinite(x):
                raise ValueError("expected a finite scalar")
            return F.from_float(x)
        q = as_fraction(x)
        if source is not None:
            try:
                if F.from_float(float(q)) != q:
                    raise ValueError("expected an exact binary64 representation")
            except OverflowError as exc:
                raise ValueError("parameter outside binary64") from exc
        return q

    v = read(v_star)
    if v <= 0:
        raise ValueError("v_star must be strictly positive")
    return (
        v,
        None if xi is None else read(xi),
        source or ("external_binary64" if binary else "supplied"),
    )


@dataclass(frozen=True)
class TiltEstimate:
    """Rounded plug-in estimates in X=-Z/U units from an ordinary pilot."""

    t: F
    beta: F
    mu: F
    residual: F
    gamma: F
    xi: F
    ell: F


def _tilt(ctx, observations):
    # A finite pilot has a unique positive root iff its ordinary mean
    # is positive and there is at least one strictly negative return.
    if not observations or min(observations) >= 0 or sum(observations) <= 0:
        return None
    counts = Counter(observations)
    values = [_real(ctx, x) for x in counts]
    bottom = min(values)

    def weights(t):
        return [n * ctx.exp(-t * (x - bottom)) for x, n in zip(values, counts.values())]

    def derivative(t):
        return ctx.fdot(values, weights(t))

    if derivative(ctx.zero) <= 0:
        raise ArithmeticError("pilot mean unresolved, increase dps")
    left, right = ctx.zero, 1 / max(map(abs, values))
    while derivative(right) > 0:
        left, right = right, 2 * right
    # The first upper bound may exceed the root by many orders of
    # magnitude for a nearly centered pilot. First get relative scale.
    while not left and derivative(right / 2) <= 0:
        right /= 2
    for _ in range(ctx.prec):
        t = (left + right) / 2
        if derivative(t) > 0:
            left = t
        else:
            right = t
    t = (left + right) / 2
    w = weights(t)
    mass = ctx.fsum(w)
    beta = ctx.sqrt(mass / ctx.fdot(w, [x * x for x in values]))
    y = [beta * x for x in values]
    mu = ctx.fdot(w, [x**3 for x in y]) / mass
    # A centered standardized binary return has Y²-1 = mu*Y exactly.
    residual = (
        ctx.zero
        if len(counts) == 2
        else ctx.fdot(w, [(x * x - 1 - mu * x) ** 2 for x in y]) / mass
    )
    strength = t / beta
    gamma = -ctx.mpf("0.5") + strength**2 * residual / 8
    xi = mu / 6 - strength * residual / 4
    ell = gamma / strength + mu / 6
    return TiltEstimate(
        *(_rational(ctx, x) for x in (t, beta, mu, residual, gamma, xi, ell))
    )


def pilot_tilt(scores, U, *, dps=50):
    """Estimate tilted inputs from prespecified ordinary observations.

    Returns None if there is no unique strictly positive root. This
    diagnostic is separate from the pilot size cutoff used by the policy.
    """
    U = as_fraction(U)
    values = tuple(as_fraction(x) for x in ordered(scores))
    if U <= 0 or any(z > U for z in values):
        raise ValueError("positive U and scores <= U required")
    return _tilt(_context(dps), tuple(-x / U for x in values))


def _shape(ctx, z, j, *, full=False):
    # p. LXXXVI. delta=1/1024, degree*delta>1/2 and varrho=31/32.
    # The missing area under f/varrho on the positive half-axis is
    # <= 1+1/(2*(2*degree-1)), so M=32 suffices on p. CIV.
    degree = 513
    length = ctx.root(j, 1024)
    ratio = z / length
    t = ratio**degree
    norm = ctx.sqrt(1 + t * t)
    rho = ctx.mpf(31) / 32
    H = 1 + rho * t / norm
    if not full:
        return H
    second = rho * degree * ratio ** (degree - 1) / (length * norm**3)
    power = ctx.mpf(degree + 1) / (2 * degree)
    area = (
        rho
        * length
        * ratio ** (degree + 1)
        / (degree + 1)
        * ctx.hyp2f1(ctx.mpf("0.5"), power, power + 1, -t * t)
    )
    return H, second, z + area


def _log_clock(ctx, m):
    return 1 + ctx.log(m)


def _beta(ctx, squares, count, length):
    B = _log_clock(ctx, length)
    return B if not squares else _project(ctx.sqrt(count / squares), 1 / B, B)


def _normal(ctx, p):
    small = min(p, 1 - p)
    if not small > 0:
        raise ArithmeticError("unresolved capital coordinate, increase dps")
    with ctx.extraprec(max(0, -ctx.mag(small)) + 12):
        z = ctx.sqrt(2) * ctx.erfinv(1 - 2 * small)
    return +z if p <= ctx.mpf("0.5") else -z


def _phi(ctx, z):
    return ctx.exp(-z * z / 2) / ctx.sqrt(2 * ctx.pi)


def _factor(ctx, fraction, ret, raw):
    gain = fraction * ret
    return 1 + (gain if raw else min(ctx.one, gain))


class ActionUnresolved(ArithmeticError):
    """A numerical action branch requires more precision before settlement."""


def _guard_comparison(ctx, a, b):
    """Detect numerical ties. This screen is not an interval certificate."""
    scale = max(abs(a), abs(b))
    if scale and abs(a - b) <= scale * ctx.power(10, 24 - ctx.dps):
        raise ActionUnresolved("action unresolved near a branch boundary, increase dps")


def _feasible(ctx, fraction, cap):
    _guard_comparison(ctx, fraction, cap)
    return fraction if 0 <= fraction <= cap else ctx.zero


@lru_cache(maxsize=8)
def _pi_bounds(terms):
    """Machin's identity with outward alternating bounds, in rational arithmetic."""
    if terms <= 0 or terms % 2:
        raise ValueError("positive even number of terms required")

    def arctan(q):
        # The even partial sum omits a positive term.
        lo = sum(F((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(terms))
        return lo, lo + F(1, (2 * terms + 1) * q ** (2 * terms + 1))

    a, b = arctan(5)
    x, y = arctan(239)
    return 16 * a - 4 * y, 16 * b - 4 * x


def _within_cap(d, cap, lo, hi):
    """For a² u = d and 0 < lo <= u <= hi, decide a <= cap, a, cap >= 0."""
    if d <= cap * cap * lo:
        return True
    if d > cap * cap * hi:
        return False
    return None


def _centered_fit(d, cap, dps):
    # With p=1/2, the initial nonreserve fraction satisfies a² pi = d.
    # Compare before rounding either the cap or the proposed fraction.
    terms = 8
    while terms <= max(1024, 2 * dps):
        verdict = _within_cap(d, cap, *_pi_bounds(terms))
        if verdict is not None:
            return verdict
        terms *= 2
    raise ActionUnresolved("action unresolved at the centered cap, increase dps")


def _ceil_three_quarters(N):
    # Integer comparison, including perfect fourth powers.
    from math import isqrt

    t = N**3
    root = isqrt(isqrt(t))
    return root + int(root**4 < t)


class _Edge:
    """Edge continuations, pp. LXXXV and CXIV–CXVIII."""

    def __init__(self, ctx, j, z, p, c, raw, beta, *, exit_legal=None):
        self.exit_legal = exit_legal
        self.ctx, self.j, self.p, self.cap, self.raw, self.beta = (
            ctx,
            j,
            p,
            c,
            raw,
            beta,
        )
        self.remaining = j
        self.length = abs(z)
        self.small = z > 0
        self.exit = False
        self.squares = ctx.zero
        self.gap = 1 - p
        self.limit = self.gap * ctx.exp(z * z / 32)
        self.basic = 1 / ctx.sqrt(j)
        if self.small and beta is None:
            k = int(ctx.floor(_log_clock(ctx, j)))
            self.rates = [
                _feasible(ctx, ctx.power(2, a) * self.length * self.basic, c)
                for a in range(-k, k + 1)
            ]
            self.holdings = [p / len(self.rates)] * len(self.rates)

    def action(self):
        ctx = self.ctx
        if self.p >= 1 or (self.j <= 1 and self.beta is None):
            return ctx.zero
        if self.small:
            if self.beta is None:
                return min(self.cap, ctx.fdot(self.holdings, self.rates) / self.p)
            return _feasible(ctx, self.beta * self.length * self.basic, self.cap)
        if self.exit:
            rate = (self.beta or ctx.one) * self.basic
            if self.exit_legal is not None:
                return min(rate, self.cap) if self.exit_legal else ctx.zero
            return _feasible(ctx, rate, self.cap)
        self.deficit = 1 + self.gap - self.p
        rate = self.basic
        if self.beta is not None:
            rate *= self.beta * self.length
        elif self.j - self.remaining >= self.j // 2:
            rate *= _beta(ctx, self.squares, self.j // 2, self.j // 2) * self.length
        return _feasible(ctx, rate * self.deficit / self.p, self.cap)

    def settle(self, fraction, X):
        ctx = self.ctx
        self.p *= _factor(ctx, fraction, X, self.raw)
        self.remaining -= 1
        if self.small and self.beta is None:
            self.holdings = [
                holding * _factor(ctx, rate, X, self.raw)
                for holding, rate in zip(self.holdings, self.rates)
            ]
        if self.small or self.exit or self.p >= 1:
            return
        threshold = ctx.mpf("0.5")
        if self.beta is None and self.j - self.remaining <= self.j // 2:
            self.squares += min(X, _log_clock(ctx, self.j // 2) ** 2) ** 2
            threshold = self.limit
        if 1 + self.gap - self.p >= threshold:
            self.exit = True


def _M(ctx, j):
    return ctx.log(ctx.e + ctx.log(j))


def _pilot_anchor(ctx, N, m_eff, pilot, beta):
    t = ctx.one
    precision = ctx.zero
    limit = int(ctx.floor(_M(ctx, N)))
    if limit < 2:
        return t, precision
    est = _tilt(ctx, pilot[:m_eff])
    if est is None:
        return t, precision
    s = _real(ctx, est.t) / beta
    observations = [_real(ctx, x) * beta for x in pilot[:m_eff]]
    for B in range(2, limit + 1):
        if (
            1 <= B * s
            and s <= B
            and B * sum(B * y <= -1 for y in observations) >= m_eff
        ):
            H = beta * ctx.exp(beta * (4 * B * B + B)) + 2 * B
            precision = min((1 / (2 * B**3 * H)) ** 2, ctx.one / (B * B)) / 16
            return s, precision
    return t, precision


def _grid_average(ctx, low, high, L, log_weight, correction):
    n = max(1, int(ctx.ceil((high - low) * L)))
    nodes = [low + (high - low) * i / n for i in range(n + 1)]
    logs = [log_weight(t) for t in nodes]
    center = max(logs)
    weights = [ctx.exp(t - center) for t in logs]
    return ctx.fdot(weights, [correction(t) for t in nodes]) / ctx.fsum(weights)


def _integral_average(ctx, low, high, log_weight, slope, correction):
    """Quadrature around the mode of a concave log density, p. CCVII."""
    if slope(low) <= 0:
        peak = low
    elif slope(high) >= 0:
        peak = high
    else:
        left, right = low, high
        for _ in range(ctx.prec):
            mid = (left + right) / 2
            if slope(mid) > 0:
                left = mid
            else:
                right = mid
        peak = (left + right) / 2
    center = log_weight(peak)

    def cut(value):
        # On either side of a mode the omitted tail decreases at least
        # exponentially. Truncate only after the specified log drop.
        level = center - ctx.dps * ctx.log(10)
        if log_weight(value) >= level:
            return value
        inner, outer = peak, value
        for _ in range(ctx.prec):
            mid = (inner + outer) / 2
            if log_weight(mid) > level:
                inner = mid
            else:
                outer = mid
        return outer

    points = sorted({cut(low), peak, cut(high)})
    if len(points) < 2:
        raise ArithmeticError("unresolved posterior width, increase dps")

    def density(x):
        return ctx.exp(log_weight(x) - center)

    def integral(f):
        return ctx.quad(f, points, method="gauss-legendre", maxdegree=6)

    return integral(lambda x: density(x) * correction(x)) / integral(density)


class _KnownScale:
    """Supplied tilted variance, unspecified correction and optional pilot."""

    def __init__(self, ctx, N, p, pilot, beta):
        self.ctx, self.N = ctx, N
        self.L = L = ctx.log(N)
        W = ctx.log(L)
        self.k = _ceil_three_quarters(N)
        self.initial = ctx.sqrt(N) * _normal(ctx, p)
        self.S = self.cubes = self.fourths = ctx.zero
        self.effective = min(len(pilot), int(ctx.floor(L)))
        self.integral = self.effective >= ctx.sqrt(L)
        self.late_grid = not self.integral and W > ctx.e
        if self.integral:
            self.M = _M(ctx, N)
            self.J = 0
            self.t, self.precision = _pilot_anchor(ctx, N, self.effective, pilot, beta)
            self.rho = ctx.root(self.effective**3, 4)
        elif self.late_grid:
            self.M = ctx.log(W)
            self.J = int(ctx.ceil(ctx.sqrt(W)))
            self.r0 = ctx.root(W, 4)
        else:
            # The earlier common-scale grid is defined when the later
            # asymptotic grid [1/log W, log W] is empty.
            self.M = _M(ctx, N)
            self.J = int(ctx.ceil(ctx.sqrt(L)))
            self.r0 = ctx.root(L, 4)

    def settle(self, j, y):
        self.S += y
        if self.N - j < self.k:
            self.cubes += y**3
            self.fourths += y**4
            if self.N - j + 1 == self.k:
                self.mu = _project(self.cubes / self.k, -self.M, self.M)
                self.residual = _project(
                    self.fourths / self.k - 1 - (self.cubes / self.k) ** 2,
                    self.ctx.zero,
                    self.M,
                )

    def coefficient(self, j, z, h, H):
        ctx = self.ctx
        if self.N - j < self.k:
            return 1 / H
        _, second, g = _shape(ctx, z, j, full=True)
        x = z * z
        drift = self.S - self.initial + ctx.sqrt(j) * g
        tau = ctx.log(ctx.mpf(self.N) / j)
        D, mu = self.residual, self.mu
        M = _M(ctx, j) if self.integral else self.M
        if M <= 1 or (self.integral and j == 1):
            return ctx.zero
        K = (1 + M) ** 4 if self.integral else 1 + M**4
        half = ctx.mpf("0.5")
        Hmin, Hmax = ctx.one / 32, ctx.mpf(63) / 32
        c0 = half / (Hmax * Hmax)
        if self.integral or self.late_grid:
            if self.integral:
                strength = self.precision * self.effective
                r0 = self.rho + strength
                q = self.rho + tau / 2
                r = q + strength
                B = 256 / (Hmin * Hmin)
                C = (1 + 4 * B**2 / c0) * (1 + D**4) * ctx.log1p(tau / (2 * r0))
            else:
                r0 = self.r0
                q = r = r0 + tau / 2
                # Geometric upper bound for the lattice tail after index 31.
                lattice = (
                    4
                    * ctx.exp(half)
                    * (
                        ctx.fsum(
                            (n + 1) ** 2 * ctx.exp(-half * n * n) for n in range(32)
                        )
                        + 2 * 33**2 * ctx.exp(-512)
                    )
                )
                B = 2 * lattice / (Hmin * Hmin)
                C = (1 + 2 * B**2 / c0) * (1 + D * D) * ctx.log1p(tau / (2 * r0))
            Q = x**3 / (q * q + x * x)
            Pprime = 2 * z * x * (2 * r + x) / (r + x) ** 2
            Qprime = 2 * z * x * x * (3 * q * q + x * x) / (q * q + x * x) ** 2
        else:
            Q = x * x / (self.r0 + x)
            Pprime = ctx.zero
            Qprime = 2 * z * x * (2 * self.r0 + x) / (self.r0 + x) ** 2

        linear = drift + (x - Q) * mu / 6
        quadratic = D * (x - Q - tau) / 8

        def log_weight(t):
            # Terms independent of the integration variable cancel.
            base = linear * t + quadratic * t * t
            if self.integral:
                penalty = ((1 + D) * self.rho + strength / (1 + t)) * (t - self.t) ** 2
                return base - penalty - C * (1 + t) ** 10
            if self.late_grid:
                return base - (1 + D) * r0 * t * t - C * t**4
            return base - (self.r0 * t) ** 2

        def slope(t):
            penalty = 2 * ((1 + D) * self.rho + strength / (1 + t)) * (t - self.t)
            return (
                linear
                + 2 * quadratic * t
                - penalty
                + strength * ((t - self.t) / (1 + t)) ** 2
                - 10 * C * (1 + t) ** 9
            )

        def correction(t):
            B = -half + t * t * D / 8 + t * mu / 6
            Rprime = Pprime + (K - B) * Qprime
            return ((mu / 6 - t * D / 4) * z - Rprime / t) / H**2 + (
                mu / 2 - 1 / t
            ) * second / H**3

        if self.integral:
            d = _integral_average(ctx, 1 / M, M, log_weight, slope, correction)
        else:
            d = _grid_average(ctx, 1 / M, M, self.L, log_weight, correction)
        _guard_comparison(ctx, 1 / H, -h * d)
        return 1 / H + h * d


class _Feedback:
    """Single-account causal state. A policy instance owns one stream."""

    def __init__(self, design, U, pilot, raw, v_star, xi, dps):
        self.ctx = ctx = _context(dps)
        self.design = design
        self.U = U
        self.pilot = pilot
        self.N = design.n - pilot
        self.raw = raw
        self.cap = design.c / U
        self.c = _real(ctx, design.c)
        self.alpha = _real(ctx, design.alpha)
        if self.c >= 1 or self.alpha >= 1:
            raise ArithmeticError("level or cap unresolved, increase dps")
        self.beta = (
            None if v_star is None else _real(ctx, U) / ctx.sqrt(_real(ctx, v_star))
        )
        self.xi = None if xi is None else _real(ctx, xi)
        self._inputs = v_star, xi
        self._beta_squared = F(1) if v_star is None else U**2 / v_star
        self._centered_check = None
        self._guard = ctx.power(10, 8 - dps)
        self._refined = False
        self._executed = []
        self._factors = []
        self._bounds = ONE
        self._crossed = False
        self._seen = 0
        self._next = F(0)

    def _begin(self, scores):
        ctx, N = self.ctx, self.N
        self.j = N
        self.closed = False
        self.edge = None
        self.scale = None
        self.saved = None
        self.bonus = ctx.zero
        self.constant = self.c / ctx.sqrt(N)
        self.virtual = self.main = self.total = self.alpha
        # Small-budget conventions on pp. CXXXIV and CXCIII.
        uses_reserve = self.beta is not None and self.xi is None
        if ((self.beta is None and self.pilot > 0) or uses_reserve) and (
            N // 4 == 0 or self.design.alpha**2 * N <= 1
        ):
            self.closed = True
            return

        pilot = tuple(-z / self.U for z in scores)
        long_pilot = self.beta is None and self.pilot >= _ceil_three_quarters(N)
        if long_pilot or uses_reserve:
            self.bonus = 1 / ctx.sqrt(N)
            self.virtual = self.main = self.alpha - self.bonus
            if self.virtual <= 0:
                raise ArithmeticError("reserve split unresolved, increase dps")
        if self.beta is not None:
            if self.xi is None:
                self.scale = _KnownScale(ctx, N, self.virtual, pilot, self.beta)
            return
        start = 1
        if long_pilot:
            start = min(self.pilot, N // 4)
            self.saved = _tilt(ctx, pilot[:start])
            if self.saved is None:
                self.closed = True
                return
        self.schedule = iter(block_lengths(N, start))
        self._start_block()

    def _start_block(self):
        ctx = self.ctx
        length = next(self.schedule)
        self.last = self.saved is not None and self.j == length
        self.B = _log_clock(ctx, length)
        if self.last:
            self.estimate = _real(ctx, self.saved.beta)
            self.xi = _real(ctx, self.saved.xi)
            self.ell = _real(ctx, self.saved.ell)
        elif self.j == self.N:
            self.estimate = (
                ctx.one
                if self.saved is None
                else _project(_real(ctx, self.saved.beta), 1 / self.B, self.B)
            )
        else:
            self.estimate = _beta(ctx, self.squares, self.length, length)
        self.length = self.in_block = length
        self.T = ctx.mpf(length)
        self.S = self.squares = ctx.zero

    def _halt(self):
        self.closed = True
        return self.ctx.zero

    def _cap_action(self, fraction):
        if self.j == self.N and self.design.alpha == F(1, 2) and not self.bonus:
            # At z=0 the unknown rule has b=H=1. With supplied v and xi,
            # the correction vanishes and the scale contributes U/sqrt(v).
            d = F(2, self.N) * self._beta_squared
            admissible = _centered_fit(d, self.design.c, self.ctx.dps)
            self._centered_check = admissible
            if admissible:
                return min(fraction, self.c)
        else:
            _guard_comparison(self.ctx, fraction, self.c)
            if 0 <= fraction <= self.c:
                return fraction
        # An infeasible action halts the unknown-law block rule (p. CIV).
        # With supplied inputs only the present action is idle (p. CXLII).
        return self._halt() if self.beta is None else self.ctx.zero

    def _action(self):
        ctx, j, p = self.ctx, self.j, self.virtual
        if self.closed or p >= 1:
            return self._halt()
        if self.edge is not None:
            return self.edge.action()
        if p <= 0:
            raise ArithmeticError("nonpositive virtual capital")
        width = ctx.root(j, 1024)
        outside = ctx.erfc(33 * width / ctx.sqrt(2)) / 2
        _guard_comparison(ctx, min(p, 1 - p), outside)
        if min(p, 1 - p) < outside:
            return self._halt()
        if self.j == self.N and not self.bonus and self.design.alpha != F(1, 2):
            # Rounding the initial normal variate to zero can erase an
            # arbitrarily large correction even far from the rounded cap.
            _guard_comparison(ctx, p, ctx.mpf("0.5"))
        z = _normal(ctx, p)
        _guard_comparison(ctx, abs(z), 32 * width)
        if abs(z) >= 32 * width:
            if self.j == self.N:
                return self._halt()
            # This fixed edge continuation can exactly equal the cap.
            self.edge = _Edge(
                ctx,
                j,
                z,
                p,
                self.c,
                self.raw,
                self.beta,
                exit_legal=self._beta_squared <= j * self.design.c**2,
            )
            return self.edge.action()
        h = 1 / ctx.sqrt(j)
        H = _shape(ctx, z, j)
        density = _phi(ctx, z)
        if self.beta is not None:
            self.cutoff = _log_clock(ctx, j) ** 2 / self.beta
            if self.scale is not None:
                if j <= self.scale.J:
                    return self._halt()
                b = self.scale.coefficient(j, z, h, H)
            else:
                _guard_comparison(ctx, H, -h * self.xi * z)
                b = 1 / H + h * self.xi * z / (H * H)
            fraction = h * density * b * self.beta / p
            return self._cap_action(fraction)

        if j <= 1:
            return self._halt()
        b = self.estimate + (3 * self.S / 4) ** 3 / (self.T * self.T)
        if self.last:
            self.cutoff = _log_clock(ctx, j) ** 2
            b = _project(b, self.estimate / 2, 2 * self.estimate)
            _guard_comparison(ctx, H, -h * self.xi * z)
            A = 1 / H + h * self.xi * z / (H * H)
            self.unit = h * density * A
            largest = 2 * self.estimate * self.unit
            # Entire parameter interval and every bounded virtual outcome.
            _guard_comparison(ctx, largest, p)
            _guard_comparison(ctx, largest * self.cutoff, 1 - p)
            _guard_comparison(ctx, largest * self.cutoff, p)
            if (
                self.unit < 0
                or largest >= p
                or largest * self.cutoff >= 1 - p
                or largest * self.cutoff >= p
            ):
                return self._halt()
            fraction = self.unit * b / p
        else:
            self.cutoff = self.B**2
            _guard_comparison(ctx, H, -h * z**5)
            denominator = H + h * z**5
            if denominator <= 0:
                return self._halt()
            b = _project(b, ctx.zero, self.B)
            fraction = h * density * b / (p * denominator)
        return self._cap_action(fraction)

    def _settle(self, X):
        ctx, j = self.ctx, self.j
        self.total *= _factor(ctx, _real(ctx, self._next * self.U), X, self.raw)
        self.bonus *= _factor(ctx, self.constant, X, self.raw)
        self.main *= _factor(ctx, self.rate, X, self.raw)
        if self.closed:
            return
        if self.edge is not None:
            self.edge.settle(self.rate, X)
            return
        x = min(X, self.cutoff)
        if self.beta is None:
            if self.last:
                # Differentiate at the saved, unprojected pilot beta.
                znext = _normal(ctx, self.virtual + self.unit * self.estimate * x)
                derivative = (
                    ctx.sqrt(j - 1) * _shape(ctx, znext, j - 1) + 2 * self.ell * znext
                )
                self.S += self.unit * x * derivative / _phi(ctx, znext)
                self.T += ctx.sqrt(ctx.mpf(self.length) / j)
            else:
                self.S += x
                self.T += x * x
                self.squares += x * x
            self.in_block -= 1
        elif self.scale is not None:
            self.scale.settle(j, x * self.beta)
        self.virtual *= _factor(ctx, self.rate, x, self.raw)
        self.j -= 1
        if self.beta is None and self.in_block == 0 and self.j:
            self._start_block()

    def _near_endpoint(self):
        # The negative band is beyond 32 standard deviations. An apparently
        # exact 1 can be a rounded virtual value well inside that band.
        p = self.edge.p if self.edge is not None else self.virtual
        return not self.closed and abs(1 - p) <= self._guard

    def _refine(self, scores, *, action=False):
        """Replay the *virtual* history only, preserving all executed bets."""
        if self._refined:
            if action:
                raise ActionUnresolved(
                    "action unresolved after refinement, increase dps"
                )
            raise ArithmeticError(
                "virtual endpoint unresolved after refinement, increase dps"
            )
        ctx = self.ctx
        outer = 33 * ctx.root(self.N, 1024)
        # Allow for the small normal tail at the far side of the widest
        # band, plus the original significant digits and a guard.
        extra = int(ctx.ceil(outer**2 / (2 * ctx.log(10)) + ctx.log10(1 + outer))) + 32
        replay = _Feedback(
            self.design,
            self.U,
            self.pilot,
            self.raw,
            *self._inputs,
            ctx.dps - 16 + extra,
        )
        replay._begin(scores[: self.pilot])
        for z, stake in zip(scores[self.pilot :], self._executed, strict=True):
            replay.rate = replay._action()
            # The real capital denominator must use the original rational
            # stake, even if its higher-precision counterpart differs.
            replay._next = stake
            replay._settle(_real(replay.ctx, -z / self.U))
            if replay._near_endpoint():
                raise ArithmeticError(
                    "virtual endpoint unresolved after refinement, increase dps"
                )
        replay._executed, replay._factors = self._executed, self._factors
        replay._bounds, replay._seen = self._bounds, self._seen
        replay._refined = True
        self.__dict__.update(vars(replay))

    def __call__(self, past: Past):
        count = len(past.scores)
        if count != self._seen or past.U != self.U or past.design != self.design:
            raise RuntimeError(
                "feedback state must belong to a single sequential account"
            )
        self._seen += 1
        if count < self.pilot or self._crossed:
            return F(0)
        if count == self.pilot:
            self._begin(past.scores)
        else:
            # This branch runs after the last observation, never before it.
            z = past.scores[-1]
            gain = -self._next * z
            factor = 1 + (gain if self.raw else min(F(1), gain))
            self._factors.append(factor)
            self._bounds = multiply_bounds(
                self._bounds, (factor, factor), self.design.digits
            )
            lo, hi = self._bounds
            if self.design.alpha * hi >= 1:
                if (
                    self.design.alpha * lo >= 1
                    or self.design.alpha * prod(self._factors) >= 1
                ):
                    self._crossed = True
                    return F(0)
            self._executed.append(self._next)
            self._settle(_real(self.ctx, -z / self.U))
            if self._near_endpoint():
                self._refine(past.scores)
        try:
            self.rate = self._action()
        except ActionUnresolved:
            # Discard the tentative action and its branch side effects. Replay
            # only settled rows, never an unread feature or future outcome.
            self._refine(past.scores, action=True)
            self.rate = self._action()
        combined = self.rate
        if self.bonus:
            combined = (self.main * self.rate + self.bonus * self.constant) / self.total
        # Clip the final rational itself. A rounded cap used only in the
        # numerical state cannot certify feasibility of an actual action.
        self._next = _project(_rational(self.ctx, combined) / self.U, F(0), self.cap)
        return self._next


class FeedbackAccount(Account):
    """A sequential account with a separate report on numerical proposals."""

    def __init__(self, design, U, *, policy, raw, stop_on_hit, parameter_source):
        self._parameter_source = parameter_source
        super().__init__(design, U, policy=policy, raw=raw, stop_on_hit=stop_on_hit)

    @property
    def feedback_status(self):
        policy = self._policy
        v, xi = policy._inputs
        return dict(
            information="none"
            if v is None
            else ("scale" if xi is None else "scale_and_xi"),
            parameter_source=self._parameter_source,
            action_check="guarded_numerical",
            centered_initial_cap_feasible=policy._centered_check,
            action_dps=policy.ctx.dps - 16,
            action_refined=policy._refined,
        )


def adaptive_account(
    design: Design,
    U,
    *,
    pilot=0,
    raw=False,
    v_star=None,
    xi=None,
    parameter_source=None,
    dps=50,
    stop_on_hit=True,
):
    """Build a predictable feedback benchmark with one actual wealth process.

    The deadline counts the pilot. Its draws are paid, with zero stakes.
    The historical design.m never inserts a second waiting period.
    v_star is E_Q[Z^2] under the centered tilt, xi is defined on p. CXLII.
    Python float parameters are retained as their exact binary64 ratios.
    Use feedback_inputs for a provenance-labelled lock from dynamic_terms.
    With no disclosed inputs, the mirrored block rule starts immediately.
    """
    if not isinstance(design, Design):
        raise TypeError("expected a Design")
    if type(pilot) is not int or not 0 <= pilot < design.n:
        raise ValueError("require integer 0 <= pilot < n")
    U = as_fraction(U)
    if U <= 0:
        raise ValueError("positive U required")
    v_star, xi, source = _inputs(v_star, xi, parameter_source)
    feedback = _Feedback(design, U, pilot, raw, v_star, xi, dps)
    return FeedbackAccount(
        design,
        U,
        policy=feedback,
        raw=raw,
        stop_on_hit=stop_on_hit,
        parameter_source=source,
    )


def verify_adaptive(design, U, scores, **options):
    """Read unnormalized Z lazily with the same safety and stopping interface."""
    account = adaptive_account(design, U, **options)
    for score in ordered(scores):
        if account.observe(score).done:
            break
    return account.state
