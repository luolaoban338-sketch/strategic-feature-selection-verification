"""One-sided finite-sample limits for clustered counts. Standard library only.

For each independent outer repetition, K conditional on p is Binomial(m,p),
where 0 <= p <= a. The target is the population mean of p. Setting a=1 also
covers arbitrary dependence within a repetition for K/m in [0,1]. Use the
same family size k for every rule in the family. No simulations or file I/O.
"""
from decimal import (
    Context, Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR,
    localcontext,
)
from math import expm1, inf, isfinite, log, log1p, nextafter
from numbers import Integral, Real


def _int(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(name + " must be an integer")
    if value < minimum:
        raise ValueError(name + " is too small")
    return int(value)


def _level(value, name, allow_one):
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise TypeError(name + " must be a real scalar")
    # Interpret 0.05 as the specified decimal 1/20, not its binary approximation.
    try:
        d = Decimal(str(value))
    except ArithmeticError as exc:
        raise ValueError("Use a decimal or floating-point level") from exc
    if not d.is_finite() or not 0 < d <= 1 or (not allow_one and d == 1):
        raise ValueError("Invalid " + name)
    return d


def _witness(total, n, m, a, k, alpha):
    """A floating-point search proposes z. The final guarantee does not rely on it."""
    if total == 0:
        return 0.0
    x, penalty = total/n, (log(k)-log(alpha))/n

    def score(z):
        if not 0 < z < 1:
            return inf
        log_z = log(z)
        base = log_z if a == 1 else log1p(-a*(1-z))
        den = -expm1(m*base)
        return -expm1(x*log_z-penalty)/den if den > 0 else inf

    # Minimize the inverted bound over 0 < z < 1. Keep the best witness even
    # if the objective is flat or the two trial points round to the same float.
    lo, hi = 0.0, 1.0
    best = (score(0.5), 0.5)
    for _ in range(108):
        d = (hi-lo)/3
        left, right = lo+d, hi-d
        if left >= right:
            break
        fl, fr = score(left), score(right)
        best = min(best, (fl, left), (fr, right))
        # Both ratios can round to one across an initial plateau at small
        # z for large totals. Only the side nearer one can improve in that
        # case. Retain a strict leftward move when the left score is lower.
        if fl < fr:
            hi = right
        else:
            lo = left
    return best[1]


def _ipow(base, exponent):
    """Directed integer power on nonnegative decimals. Define z**0 = 1 at z=0."""
    value = Decimal(1)
    while exponent:
        if exponent & 1:
            value *= base
        exponent >>= 1
        if exponent:
            base *= base
    return value


def _context(rounding):
    return Context(prec=72, rounding=rounding, Emin=MIN_EMIN, Emax=MAX_EMAX)


def _certify(z, total, n, m, a, k, alpha):
    """Conservative bisection at a single z using outward bounds on both sides."""
    cap = float(a)
    if Decimal.from_float(cap) < a:
        cap = nextafter(cap, inf)
    if not 0 <= z < 1 or (z == 0 and total):
        return cap
    z = Decimal.from_float(z)
    with localcontext(_context(ROUND_FLOOR)):
        rhs = alpha * _ipow(z, total)
    with localcontext(_context(ROUND_CEILING)):
        if rhs <= 0:
            return cap
        A = _ipow((1-a) + a*z, m)
        lo, hi = 0.0, cap
        for _ in range(72):
            trial = (lo+hi)/2
            if not lo < trial < hi:
                break
            u = Decimal.from_float(trial)
            # k [(a-u+u A)/a]^n <= alpha z^total suffices. All factors
            # are nonnegative and u is the exact real value of the float.
            if u >= a or k * _ipow(((a-u) + u*A)/a, n) <= rhs:
                hi = trial
            else:
                lo = trial
        return hi


def upper(total, n=8192, m=1024, a=0.05, k=6, alpha=0.05):
    """Return an upward-certified float for the absolute mean event probability.

    total is the integer count over n independent repetitions of m checks.
    a is a *conditional probability* cap. It never truncates observed counts.
    With a=1, only independence of the n bounded outer observations is needed.
    The marginal failure budget is alpha/k. Family coverage uses a union bound.
    """
    n, m, k = _int(n, "n"), _int(m, "m"), _int(k, "k")
    total = _int(total, "total", 0)
    if total > n*m:
        raise ValueError("total exceeds n*m")
    a, alpha = _level(a, "a", True), _level(alpha, "alpha", False)
    af, ef = float(a), float(alpha)
    # The cap itself remains valid if an extreme parameter cannot be searched
    # in binary64. No arithmetic fallback may produce a tighter claim.
    z = 1.0
    if min(af, ef) > 0 and isfinite(af) and isfinite(ef):
        try:
            z = _witness(total, n, m, af, k, ef)
        except (OverflowError, ValueError):
            z = 1.0
    return _certify(z, total, n, m, a, k, alpha)
