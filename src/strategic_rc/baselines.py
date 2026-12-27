"""Explicit comparator contracts, independent of any historical data."""
from fractions import Fraction as F
from math import isqrt
from statistics import mean

from .evalues import Plan
from .exact import as_fraction


def _floor_log2(x):
    """Exact floor of log2 for a positive Fraction, including values below 1."""
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    return exponent - int(x < F(2)**exponent)


def _log_component(r):
    """Enclose log(r) for 1 <= r <= 2 by 48 terms of twice atanh(t)."""
    t = (r - 1) / (r + 1)
    t2 = t*t
    power, lower = t, F(0)
    for k in range(1, 97, 2):
        lower += 2*power/k
        power *= t2
    # The omitted positive terms start at t**97. Relative to 2t the
    # geometric remainder is <= (1/3)**96 / (97*(1-1/9)) < 2**-150.
    return lower, lower + 2*power/(97*(1 - t2))


def _log_bounds(x):
    """Enclose log(x) without subtracting nearly equal rounded logarithms."""
    if x < 1:
        raise ValueError("expected a ratio at least one")
    exponent = _floor_log2(x)
    low, high = _log_component(F(x) / 2**exponent)
    if exponent:
        a, b = _log_component(F(2))
        low, high = low + exponent*a, high + exponent*b
    return low, high


def _sqrt_bounds(x):
    """Enclose a positive rational root with relative width at most 2**-100."""
    if x <= 0:
        raise ValueError("positive radicand required")
    unit = F(2)**(_floor_log2(x)//2 - 100)
    scaled = x / unit**2
    # sqrt(scaled) >= 2**100. Integer flooring before isqrt is exact.
    m = isqrt(scaled.numerator // scaled.denominator)
    return m*unit, (m + int(m*m != scaled))*unit


def direct_plan(budget, proxy_sd, *, alpha=F(1, 20), mode="anytime"):
    """Naive-E with a locked proxy SD in score units. No label enters here.

    Round the design stake down before applying the exact 19/20 cap.
    Its relative shortfall is below 2**-98 even when proxy_sd comes from
    b9_proxy. This numerical convention is independent of level control.
    """
    lock = Plan(budget, alpha, mode)
    sd = as_fraction(proxy_sd)
    if sd <= 0:
        raise ValueError("positive finite proxy SD required")
    log_lower, _ = _log_bounds(1 / lock.alpha)
    lower, _ = _sqrt_bounds(2*log_lower / (budget*sd**2))
    bet = min(F(19, 20), lower)
    return Plan(budget, alpha, mode, static=bet)


def b9_proxy(delta):
    """Round the equal-weight SD up within 2**-100 relative error, U=101 d²."""
    d = as_fraction(delta)
    if not d:
        raise ValueError("delta must be finite and nonzero")
    sigma, epsilon = F(7, 20), F(1, 100)
    variance = (4*d**2*sigma**2 + 2*epsilon**2*sigma**4) / (101*d**2)**2
    _, upper = _sqrt_bounds(variance)
    return upper


def triple_location(values):
    """Exact all-triples median average. A diagnostic, without a level guarantee."""
    x = sorted(as_fraction(s) for s in values)
    k = len(x)
    if k < 3:
        raise ValueError("At least three labels required")
    return 6*sum(v*i*(k-i-1) for i, v in enumerate(x))/(k*(k-1)*(k-2))


def triple_jackknife(values):
    """Slow independent deletion formula for checking small inputs."""
    x = tuple(as_fraction(s) for s in values)
    if len(x) < 4:
        raise ValueError("At least four labels required")
    center = triple_location(x)
    return (len(x)-1)*mean((triple_location(x[:i]+x[i+1:])-center)**2
                          for i in range(len(x)))
