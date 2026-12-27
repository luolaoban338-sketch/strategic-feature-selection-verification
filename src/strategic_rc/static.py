"""Exact first passage and optimal constant raw betting at a known finite law.

The grouped survival and maximum convolution use only rational arithmetic.
Optimizing over the continuous stake interval uses exact real-root isolation
from SymPy. See STATIC.md for the comparison with predictable actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

from .exact import _items, as_fraction
from .oracle import WorkLimitExceeded


@dataclass(frozen=True)
class AlgebraicStake:
    """The unique real root in a rational interval, highest coefficient first.

    The polynomial need not be irreducible. Uniqueness in the indicated
    interval is checked when evaluating this stake with constant_passage.
    """

    coefficients: tuple[int, ...]
    interval: tuple[F, F]

    def __post_init__(self):
        coeffs = _items(self.coefficients)
        left, right = map(as_fraction, _items(self.interval))
        if (
            len(coeffs) < 2
            or any(type(v) is not int for v in coeffs)
            or not coeffs[0]
            or not 0 <= left <= right
        ):
            raise ValueError(
                "expected a nonconstant integer polynomial and ordered nonnegative bounds"
            )
        object.__setattr__(self, "coefficients", coeffs)
        object.__setattr__(self, "interval", (left, right))


@dataclass(frozen=True)
class StaticResult:
    """First-hit masses in active draw order. Misses use the full deadline."""

    stake: F | AlgebraicStake
    m: int
    active_hits: tuple[F, ...]

    @property
    def n(self):
        return self.m + len(self.active_hits)

    @property
    def power(self):
        return sum(self.active_hits, F(0))

    @property
    def miss(self):
        return 1 - self.power

    @property
    def mean_labels(self):
        return self.n * self.miss + sum(
            (self.m + i) * p for i, p in enumerate(self.active_hits, 1)
        )


class _Guard:
    def __init__(self, max_work):
        if type(max_work) is not int or max_work < 1:
            raise ValueError("max_work must be a positive integer")
        self.remaining = max_work

    def spend(self, amount):
        self.remaining -= amount
        if self.remaining < 0:
            raise WorkLimitExceeded("exact static comparison exceeds max_work")


def _inputs(law, n, m, alpha, U, c, max_work):
    if type(n) is not int or type(m) is not int or not 0 <= m <= n:
        raise ValueError("expected integers 0 <= m <= n")
    alpha, U, c = map(as_fraction, (alpha, U, c))
    if not 0 < alpha < 1 or U <= 0 or not 0 < c < 1:
        raise ValueError("require alpha and c in (0,1) and U > 0")
    guard = _Guard(max_work)
    guard.spend(n - m)
    masses = {}
    for atom in _items(law):
        z, p = map(as_fraction, _items(atom))
        if z > U or not 0 <= p <= 1:
            raise ValueError("scores must be <= U and masses must lie in [0,1]")
        if p:
            masses[z] = masses.get(z, F(0)) + p
    if sum(masses.values()) != 1:
        raise ValueError("probabilities must sum to one")
    return tuple(sorted(masses.items())), alpha, c / U, guard


def _add(masses, key, value):
    masses[key] = masses.get(key, F(0)) + value


def _convolve(a, b, guard, target=None):
    guard.spend(len(a) * len(b))
    combined = {}
    for x, p in a.items():
        for y, q in b.items():
            value = x * y
            if target is None or value < target:
                _add(combined, value, p * q)
    return combined


def _survival(factors, target, k, guard):
    alive = {F(1): F(1)}
    before = F(1)
    for _ in range(k):
        alive = _convolve(alive, factors, guard, target)
        after = sum(alive.values(), F(0))
        yield before - after
        before = after


def _maximum_convolution(factors, target, k, guard):
    # Ordinary sums in log space are ordinary products here. Only truncate
    # after taking the positive part. A high terminal product can fall later.
    ordinary = {F(1): F(1)}
    maxima = [ordinary]
    positive = []
    before = F(1)
    for j in range(1, k + 1):
        ordinary = _convolve(ordinary, factors, guard)
        part = {}
        for value, p in ordinary.items():
            if value < target:
                _add(part, max(F(1), value), p)
        positive.append(part)
        current = {}
        guard.spend(j)
        for i, mu in enumerate(positive, 1):
            for value, p in _convolve(mu, maxima[j - i], guard, target).items():
                _add(current, value, p / j)
        maxima.append(current)
        after = sum(current.values(), F(0))
        yield before - after
        before = after


def _count_graph(sp, atoms, alpha, k, x, guard):
    # One vertex per prefix count vector. Active edges carry the atom mass.
    d = len(atoms)
    guard.spend(d)
    target = sp.Poly(sp.Rational(alpha.numerator, alpha.denominator), x, domain="QQ")
    factors = [
        (sp.Poly(1 - sp.Rational(z.numerator, z.denominator) * x, x, domain="QQ"), p)
        for z, p in atoms
    ]
    nodes = {(0,) * d: (0, target)}
    polys = [target - 1]
    layers = []
    for j in range(1, k + 1):
        guard.spend(len(nodes) * d * (d + j))
        next_nodes = {}
        edges = []
        for counts, (src, wealth) in nodes.items():
            for i, (factor, p) in enumerate(factors):
                key = counts[:i] + (counts[i] + 1,) + counts[i + 1 :]
                if key not in next_nodes:
                    guard.spend((j + 1) ** 2)
                    next_capital = wealth * factor
                    next_nodes[key] = len(polys), next_capital
                    polys.append(next_capital - 1)
                edges.append((src, next_nodes[key][0], p))
        layers.append(edges)
        nodes = next_nodes
    return layers, polys


def _hits(layers, crossing):
    alive = {0: F(1)}
    for layer in layers:
        next_alive = {}
        mass = F(0)
        for src, dst, p in layer:
            if src not in alive:
                continue
            if dst in crossing:
                mass += alive[src] * p
            else:
                _add(next_alive, dst, alive[src] * p)
        alive = next_alive
        yield mass


def _exact_fraction(r):
    a, b = r.as_numer_denom()
    return F(int(a), int(b))


def _isolate(sp, x, polys, cap, witness, bits, guard):
    # Sentinels separate both endpoints and any supplied witness interval
    # from all other roots, including arbitrarily near coincidences.
    def linear(q):
        return sp.Poly(x - sp.Rational(q.numerator, q.denominator), x, domain="QQ")

    extra = [linear(F(0)), linear(cap)]
    if witness is not None:
        guard.spend(len(witness.coefficients) ** 2)
        extra.extend(map(linear, witness.interval))
        extra.append(sp.Poly.from_list(list(witness.coefficients), x, domain="QQ"))
    guard.spend(bits + len(polys) + len(extra))
    roots = sp.intervals(
        polys + extra,
        inf=0,
        sup=sp.Rational(cap.numerator, cap.denominator),
        eps=sp.Rational(1, 1 << bits),
        strict=True,
    )
    left_bound = None
    positive = set()
    for (lo, hi), multiplicity in roots:
        left, right = _exact_fraction(lo), _exact_fraction(hi)
        if not 0 <= left <= right <= cap or (
            left_bound is not None and left <= left_bound
        ):
            raise ArithmeticError("non-disjoint or out-of-range root intervals")
        if witness is None:
            if left_bound is not None:
                yield (left_bound + left) / 2, positive
            if left == right:
                stake = left
            else:
                index = min(multiplicity)
                primitive = polys[index].clear_denoms(convert=True)[1].primitive()[1]
                coeffs = tuple(map(int, primitive.all_coeffs()))
                stake = AlgebraicStake(coeffs, (left, right))
            yield stake, positive.union(multiplicity)
        elif (
            len(polys) + len(extra) - 1 in multiplicity
            and witness.interval[0] <= left <= right <= witness.interval[1]
        ):
            yield witness, positive.union(multiplicity)
        # Every prefix polynomial is strictly negative at the origin.
        positive.symmetric_difference_update(
            i for i, mult in multiplicity.items() if i < len(polys) and mult % 2
        )
        left_bound = right
    if left_bound != cap:
        raise ArithmeticError("root isolation did not include the upper endpoint")


def _sweep(atoms, n, m, alpha, cap, guard, bits, witness=None):
    import sympy as sp

    x = sp.Symbol("stake")
    layers, polys = _count_graph(sp, atoms, alpha, n - m, x, guard)
    work = sum(map(len, layers)) + len(polys)
    best = None
    key = None
    for stake, crossing in _isolate(sp, x, polys, cap, witness, bits, guard):
        if witness is not None and best is not None:
            raise ValueError("the supplied interval contains multiple roots")
        guard.spend(work)
        result = StaticResult(stake, m, tuple(_hits(layers, crossing)))
        candidate = (result.power, -result.mean_labels, isinstance(stake, F))
        if key is None or candidate > key:
            best, key = result, candidate
    if best is None:
        raise ValueError("the supplied interval contains no root")
    return best


def constant_passage(
    law, *, n, alpha, U, c, stake, m=0, method="survival", max_work=1_000_000
) -> StaticResult:
    """Exact first passage for a fixed raw stake, after m paid pilot draws.

    Use 'survival' for absorbed wealth masses or 'convolution' for the
    first-maximum identity. The latter needs a rational stake. A supplied
    AlgebraicStake is re-isolated and evaluated via prefix count states.
    """
    atoms, alpha, cap, guard = _inputs(law, n, m, alpha, U, c, max_work)
    if method not in ("survival", "convolution"):
        raise ValueError("expected survival or convolution")
    if isinstance(stake, AlgebraicStake):
        if method != "survival" or stake.interval[1] > cap:
            raise ValueError(
                "algebraic stakes require survival and an interval inside [0,c/U]"
            )
        return _sweep(atoms, n, m, alpha, cap, guard, 48, witness=stake)
    stake = as_fraction(stake)
    if not 0 <= stake <= cap:
        raise ValueError("fixed stake is outside [0,c/U]")
    factors = {}
    for z, p in atoms:
        _add(factors, 1 - stake * z, p)
    evaluate = _survival if method == "survival" else _maximum_convolution
    return StaticResult(stake, m, tuple(evaluate(factors, 1 / alpha, n - m, guard)))


def best_constant(
    law, *, n, alpha, U, c, m=0, isolation_bits=48, max_work=1_000_000
) -> StaticResult:
    """Maximize exact power over the whole closed raw stake interval.

    Break power ties by smaller mean paid use and then prefer a rational
    representative. isolation_bits controls the width of returned root
    intervals. All signs and threshold equalities are decided exactly.
    """
    if type(isolation_bits) is not int or isolation_bits < 1:
        raise ValueError("isolation_bits must be a positive integer")
    atoms, alpha, cap, guard = _inputs(law, n, m, alpha, U, c, max_work)
    return _sweep(atoms, n, m, alpha, cap, guard, isolation_bits)
