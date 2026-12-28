"""Deadline planning for the historical account (main manuscript, pp. 9–14).

These are numerical evaluations of population inequalities. They never read
observations, choose a stake, or authorize approval. Inputs concern the score Z
at one candidate and one cost under the conditional iid law. In particular,
sigma bounds its uncentered Lp norm.

Detection estimates use 70-digit Decimal arithmetic and may round in either
direction. betting_power_ceiling rounds upward and covered_cost_error is exact.
Use integers, Fractions or Decimals to specify exact inputs. A float denotes
its stored value. Very large budgets can exceed the Decimal exponent range.
"""

from dataclasses import dataclass
from decimal import (
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    ROUND_CEILING,
    Underflow,
    localcontext,
)
from fractions import Fraction


_CONTEXT = Context(prec=70, traps=[InvalidOperation, DivisionByZero, Overflow, Underflow])
_ONE = Decimal(1)
_HALF = Decimal("0.5")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, Fraction)):
        raise TypeError(f"{name} must be numeric")
    if isinstance(value, Fraction):
        x = Decimal(value.numerator) / value.denominator
    elif isinstance(value, float):
        x = Decimal.from_float(value)
    else:
        x = Decimal(value)
    if not x.is_finite():
        raise ValueError(f"{name} must be finite")
    return x


def _positive(value, name):
    x = _number(value, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _ratio(value, name):
    """Retain exact inputs when checking strict or closed domain boundaries."""
    _number(value, name)
    return Fraction(value)


def _unit(value, name):
    x = _positive(value, name)
    if x >= 1:
        raise ValueError(f"{name} must lie in (0, 1)")
    return x


def _order(p):
    x = _number(p, "p")
    if not 1 < x <= 2 or p > 2:
        raise ValueError("p must lie in (1, 2]")
    return x


def _constants(alpha, beta, c, p, rho):
    if rho > _HALF:
        raise ValueError("rho cannot exceed one half")
    D = -alpha.ln()
    F = (3 / beta).ln()
    e = _ONE.exp()
    H = (e + 1) / (rho * (1 - 1 / e))
    theta = (p - 1) / p
    C = max(1 / (1 - c) + 1 / rho, H**theta / (1 - c) + H ** (-1 / p) / rho)
    return D, F, H, theta, C


def betting_power_ceiling(*, n, alpha, U, c, delta, pilot=0):
    """Upper bound on conditional passage probability given a population gap.

    The fixed cost has conditional mean gain delta, score bound U and
    predictable normalized stakes in [0,c]. The first pilot bets must be
    zero. A mixture may use only the pilot common to every component.
    The result is rounded up and capped at one. It is not an approval rule.
    """
    if type(n) is not int or type(pilot) is not int or not 0 <= pilot <= n:
        raise ValueError("require integers 0 <= pilot <= n")
    with localcontext(_CONTEXT) as ctx:
        ctx.rounding = ROUND_CEILING
        a, cap = _ratio(alpha,"alpha"), _ratio(c,"c")
        gap, bound = _ratio(delta,"delta"), _ratio(U,"U")
        if not (0 < a < 1 and 0 <= cap < 1 and gap >= 0 and bound > 0):
            raise ValueError("invalid level, cap, population gap or scale")
        value = _number(a,"alpha")
        # Compute the factor as a single exact ratio before rounding up.
        # Saturation at 1/alpha cannot change the capped result.
        k = n-pilot
        if k and gap and cap:
            limit = _number(1/a,"limit")
            factor = min(limit,_number(1+cap*gap/bound,"factor"))
            while k:
                if k & 1:
                    value = min(_ONE,value*factor)
                k //= 2
                if k:
                    factor = min(limit,factor*factor)
        return min(_ONE,value)


def covered_cost_error(*, alpha, eta):
    """Exact transfer bound given conditional level on coverage and miss chance <= eta."""
    with localcontext(_CONTEXT):
        a, miss = _ratio(alpha,"alpha"), _ratio(eta,"eta")
    if not 0 < a < 1 or not 0 <= miss <= 1:
        raise ValueError("invalid conditional level or coverage shortfall")
    return miss+(1-miss)*a


def _curvature(c, s):
    """B_s via a positive binomial series near zero to avoid cancellation."""
    if s == 1:
        return 1 / (1 - c)
    if c <= _HALF:
        total = term = (s + 1) / 2
        j = 2
        while True:
            term *= c * (s + j) / (j + 1)
            if total + term == total:
                return total
            total += term
            j += 1
    h = -(1 - c).ln()
    x = s * h
    if x > _HALF:
        return ((x.exp() - 1) / s - c) / (c * c)
    # (exp(s h) - 1)/s evaluated without subtracting unity for small s.
    total = term = h
    j = 1
    while True:
        j += 1
        term *= x / j
        if total + term == total:
            return (total - c) / (c * c)
        total += term


@dataclass(frozen=True)
class DetectionBounds:
    """Constants and sufficient score gaps at a specified deadline."""

    rho: Decimal
    L: Decimal
    R: Decimal
    x: Decimal
    H: Decimal
    radius: Decimal
    C: Decimal
    standard_gap: Decimal
    B_s: Decimal
    K_s: Decimal
    w_s: Decimal
    C_s: Decimal
    refined_gap: Decimal
    separate_gap: Decimal


def detection_bounds(*, n, m, alpha, beta, U, c, p, sigma, s=1, rho=None):
    """Evaluate Theorem 2, its adjustable inverse-power bound and comparison.

    The pilot costs m of n observations. By default rho is the smaller block
    proportion. beta is the full local miss target, split equally three ways.
    Under the stated moment condition, a gap at least standard_gap or at
    least refined_gap suffices for power 1-beta. The parameter s belongs only
    to the proof. No change of account or rejection rule is involved.
    """
    if type(n) is not int or type(m) is not int or not 0 < m < n:
        raise ValueError("n and m must be integers with 0 < m < n")
    with localcontext(_CONTEXT):
        alpha, beta = _unit(alpha, "alpha"), _unit(beta, "beta")
        U, c = _positive(U, "U"), _unit(c, "c")
        p, sigma = _order(p), _positive(sigma, "sigma")
        if _ratio(s, "s") > 1:
            raise ValueError("s must lie in (0, 1]")
        s = _positive(s, "s")
        k = n - m
        limit = Fraction(min(k, m), n)
        if rho is not None and _ratio(rho, "rho") > limit:
            raise ValueError("both blocks must contain at least rho*n observations")
        rho = _positive(limit if rho is None else rho, "rho")
        D, F, H, theta, C = _constants(alpha, beta, c, p, rho)
        L = D + F
        x = L / n
        moment, endpoint = sigma * x**theta, U * x / c
        radius = max(moment, endpoint)
        B = _curvature(c, s)
        K = max(_ONE, B * c ** (1 - 2 * theta))
        w = (D + F / s) / (k * x)
        refined = max(K + w, K * H**theta + w * H ** (-1 / p))
        separate = H**theta + H / (1 - c) + 1 / rho
        return DetectionBounds(
            rho=rho,
            L=L,
            R=_ONE.exp() * L,
            x=x,
            H=H,
            radius=radius,
            C=C,
            standard_gap=C * radius,
            B_s=B,
            K_s=K,
            w_s=w,
            C_s=refined,
            refined_gap=max(refined * moment, K * moment + w * endpoint),
            separate_gap=separate * radius,
        )


def _variance_root(a, b, d, V):
    # Here 0 < a < b, d > 0. Infinite means an empty sufficient condition.
    if b > 1 or (b == 1 and V > 0):
        return Decimal("Infinity")
    if b == 1:
        return d / (1 - a)
    return max(
        b * (V / (1 - b * b)).sqrt(), (d + a * (d * d + (1 - a * a) * V).sqrt()) / (1 - a * a)
    )


def variance_threshold(*, n, m, alpha, beta, U, c, variance, s=1, rho=None):
    """Return the refined gap threshold at p=2 for Var(Z)=variance.

    Infinity means the sufficient inequality is empty at these inputs.
    Near the transition b=1 the result is sensitive to rounding.
    """
    with localcontext(_CONTEXT):
        V = _number(variance, "variance")
        if V < 0:
            raise ValueError("variance must be nonnegative")
        U, c = _positive(U, "U"), _unit(c, "c")
        # K_s, C_s and w_s are independent of the score norm.
        r = detection_bounds(n=n, m=m, alpha=alpha, beta=beta, U=U, c=c, p=2, sigma=1, s=s, rho=rho)
        return _variance_root(r.K_s * r.x.sqrt(), r.C_s * r.x.sqrt(), r.w_s * U * r.x / c, V)


def sufficient_budget(*, alpha, beta, U, c, p, sigma, delta, rho):
    """Real-valued p. 9 sufficient budget for the specified minimum split.

    Choose an integer n above this bound with a feasible integer pilot.
    Recheck the chosen split with detection_bounds. The population gap
    delta must be positive and cannot exceed the supplied norm bound.
    """
    with localcontext(_CONTEXT):
        alpha, beta = _unit(alpha, "alpha"), _unit(beta, "beta")
        U, c = _positive(U, "U"), _unit(c, "c")
        if _ratio(rho, "rho") > _HALF:
            raise ValueError("rho cannot exceed one half")
        p, rho = _order(p), _positive(rho, "rho")
        if _ratio(delta, "delta") > _ratio(sigma, "sigma"):
            raise ValueError("a gap larger than sigma violates the moment assumption")
        sigma, delta = _positive(sigma, "sigma"), _positive(delta, "delta")
        D, F, _, _, C = _constants(alpha, beta, c, p, rho)
        return (D + F) * max(C * U / (c * delta), (C * sigma / delta) ** (p / (p - 1)))


@dataclass(frozen=True)
class NecessaryBudget:
    """Lower bounds on a uniform deadline. The moment construction is local."""

    endpoint: Decimal
    moment: Decimal | None


def _log1p(x):
    # Compensate for low-order digits lost when adding one to a positive x.
    r = 1 + x
    return x if r == 1 else r.ln() * x / (r - 1)


def _kl_term(v, y, diff):
    """v ln(v/y) - (v-y), evaluated without first-order cancellation."""
    x = diff / y
    if abs(x) > _HALF:
        return v * (v / y).ln() - diff
    # (1+x) ln(1+x) - x = sum_{j>=2} (-x)^j / (j (j-1)).
    total = term = x * x / 2
    j = 2
    while True:
        term *= -x * (j - 1) / (j + 1)
        if total + term == total:
            return y * total
        total += term
        j += 1


def necessary_budget(
    *, alpha, beta, U, p, sigma, delta, xi=2, zeta=Fraction(1, 2), q_star=Fraction(1, 4)
):
    """Real-valued converse bounds for uniform level and power (p. 14).

    The bounds apply to every valid procedure required to work on the whole
    stated class. The moment field is None outside the witness restrictions.
    """
    with localcontext(_CONTEXT):
        gap = 1 - _ratio(alpha, "alpha") - _ratio(beta, "beta")
        alpha, beta = _unit(alpha, "alpha"), _unit(beta, "beta")
        U, p = _ratio(U, "U"), _order(p)
        sigma, delta = _ratio(sigma, "sigma"), _ratio(delta, "delta")
        xi, zeta = _ratio(xi, "xi"), _ratio(zeta, "zeta")
        q_star = _ratio(q_star, "q_star")
        if xi <= 1 or q_star <= 0 or q_star * xi >= 1 or not 0 < zeta < 1:
            raise ValueError("require 0 < zeta < 1 < xi and 0 < q_star < 1/xi")
        if gap <= 0 or not 0 < delta <= sigma or U <= 0:
            raise ValueError("require 1-beta > alpha, 0 < delta <= sigma and U > 0")
        gap = _number(gap, "probability gap")
        endpoint = _log1p(gap / alpha) / _log1p(_number(delta / U, "relative gap"))
        if delta > (xi - 1) * U:
            return NecessaryBudget(endpoint, None)
        scale = delta / ((xi - 1) * sigma)
        if p == 2:
            q = (1 + xi) * scale**2
        else:
            base = _number(1 + xi, "witness") * _number(scale, "scale") ** p
            if base >= 1:
                return NecessaryBudget(endpoint, None)
            q = base ** (1 / (p - 1))
        if q > q_star:
            return NecessaryBudget(endpoint, None)
        K = _number((xi - zeta) ** 2 / (zeta * (1 - xi * q_star)), "K")
        kl_forward = _kl_term(1 - beta, alpha, gap) + _kl_term(beta, 1 - alpha, -gap)
        kl_reverse = _kl_term(alpha, 1 - beta, -gap) + _kl_term(1 - alpha, beta, gap)
        return NecessaryBudget(endpoint, max(kl_forward, kl_reverse) / (K * _number(q, "q")))
