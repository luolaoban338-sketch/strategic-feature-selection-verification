"""Deadline bounds from certified masses of score intervals.

A cell (lo, hi, p) supplies a subpopulation of mass p with scores in
[lo, hi]. Cells can share endpoints, but the assigned subpopulations
must be disjoint. Unassigned mass can have any law on (-infinity, U].
No statement about a sampling confidence band is implicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod

from .exact import as_fraction
from .finite_law import Passage
from .history import Bounds, Design, ONE, multiply_bounds, ordered, stake_bounds
from .oracle import WorkLimitExceeded, optimal_deadline


@dataclass(frozen=True)
class LawBounds:
    historical: Passage
    matched_raw: Passage
    fixed_raw: Passage
    best_clipped: Bounds
    best_raw: Bounds
    unassigned_path_mass: F

    @property
    def power_gap(self):
        """Historical power minus power of the specified fixed raw stake."""
        a, b = self.historical.power
        x, y = self.fixed_raw.power
        return a - y, b - x

    @property
    def ranking(self):
        a, b = self.power_gap
        if a > 0:
            return "historical"
        if b < 0:
            return "fixed_raw"
        if a == b == 0:
            return "tie"
        return "unresolved"


def cells_from_cdf(cuts, cdf):
    """Take differences of CDF bounds at increasing rational cutpoints.

    The left tail up to and including the first cut is unassigned. The
    interval (left,right] gets at least F_low(right)-F_high(left).
    Each CDF call must return an exact rational lower and upper bound.
    """
    xs = tuple(as_fraction(x) for x in ordered(cuts))
    if len(xs) < 2 or any(x >= y for x, y in zip(xs, xs[1:])):
        raise ValueError("need at least two strictly increasing cuts")
    bounds = []
    lower = F(0)
    for x in xs:
        lo, hi = (as_fraction(a) for a in ordered(cdf(x)))
        if not 0 <= lo <= hi <= 1 or hi < lower:
            raise ValueError("inconsistent CDF bounds")
        lower = max(lower, lo)
        bounds.append((lo, hi))
    return tuple(
        (x, y, max(F(0), b[0] - a[1]))
        for x, y, a, b in zip(xs, xs[1:], bounds, bounds[1:])
    )


def _interval_path(path, plan, cap, fixed, start):
    # Each possible history induces a different action. Bounding the score
    # alone and substituting a single history would not enclose those actions.
    possible = [None] * 3
    certain = [None] * 3
    wealth = [ONE] * 3
    smallest, largest = [], []
    for j, (lo, hi, _) in enumerate(path):
        a, b = (
            (F(0), F(0))
            if j < plan.m
            else (
                stake_bounds(largest, cap, plan.radius, plan.digits)[0],
                stake_bounds(smallest, cap, plan.radius, plan.digits)[1],
            )
        )
        smallest.append(F(0) if lo <= 0 <= hi else min(abs(lo), abs(hi)))
        largest.append(max(abs(lo), abs(hi)))
        # Extrema at the four corners of the interval product.
        values = (a * lo, a * hi, b * lo, b * hi)
        x, y = 1 - max(values), 1 - min(values)
        s = fixed if j >= start else F(0)
        factors = ((min(x, F(2)), min(y, F(2))), (x, y), (1 - s * hi, 1 - s * lo))
        for i, factor in enumerate(factors):
            if certain[i] is not None:
                continue
            # A specified rational fixed stake has exact finite products.
            if i == 2:
                wealth[i] = (wealth[i][0] * factor[0], wealth[i][1] * factor[1])
            else:
                wealth[i] = multiply_bounds(wealth[i], factor, plan.digits)
            if possible[i] is None and plan.alpha * wealth[i][1] >= 1:
                possible[i] = j + 1
            if plan.alpha * wealth[i][0] >= 1:
                certain[i] = j + 1
    return tuple(zip(certain, possible))


def deadline_bounds(
    cells, *, design, U, fixed, immediate=False, max_visits=100_000, max_work=500_000
):
    """Uniform bounds over laws with the supplied mass guarantees.

    All share the same n paid draws. Historical and its matched raw copy
    always use the paid m-row pilot. immediate controls the fixed stake
    and both optimized benchmarks. The oracle sees the law. A pilot is
    independent randomization when the iid law is known.
    """
    if not isinstance(design, Design) or type(immediate) is not bool:
        raise ValueError("need Design and boolean immediate")
    U, fixed = map(as_fraction, (U, fixed))
    if U <= 0 or not 0 <= fixed <= design.c / U:
        raise ValueError("positive U and legal fixed stake required")
    atoms = []
    for cell in ordered(cells):
        lo, hi, p = (as_fraction(x) for x in ordered(cell))
        if not (lo <= hi <= U and 0 <= p <= 1):
            raise ValueError("invalid score interval or mass")
        if p:
            atoms.append((lo, hi, p))
    mass = sum((p for _, _, p in atoms), F(0))
    if mass > 1:
        raise ValueError("cell masses exceed one")
    n = design.n
    m = 0 if immediate else design.m
    if type(max_visits) is not int or max_visits < n:
        raise WorkLimitExceeded("max_visits must cover the deadline")
    if not mass:
        full = (F(0), F(1))
        a = Passage(full, (F(design.m + 1), F(n)))
        return LawBounds(a, a, Passage(full, (F(m + 1), F(n))), full, full, F(1))
    work = n
    for _ in range(n):
        work *= len(atoms)
        if work > max_visits:
            raise WorkLimitExceeded("interval tree exceeds max_visits")

    def oracle_bounds(variant):
        # On the active block, all retained symbols have conditional law
        # p/mass. Other paths can add at most the probability of omission.
        kept = mass ** (n - m)

        def value(index):
            law = tuple((row[index], row[2] / mass) for row in atoms)
            return optimal_deadline(
                law,
                n=n,
                m=m,
                alpha=design.alpha,
                U=U,
                c=design.c,
                multiplier=variant,
                max_work=max_work,
            ).power

        return kept * value(1), kept * value(0) + (1 - kept)

    spill = 1 - mass**n
    low = [F(0)] * 3
    high = [spill] * 3
    early = [spill * (design.m + 1)] * 2 + [spill * (m + 1)]
    late = [spill * n] * 3
    for path in product(atoms, repeat=n):
        weight = prod(x[2] for x in path)
        for j, (sure, maybe) in enumerate(
            _interval_path(path, design, design.c / U, fixed, m)
        ):
            low[j] += weight * (sure is not None)
            high[j] += weight * (maybe is not None)
            early[j] += weight * (maybe or n)
            late[j] += weight * (sure or n)
    passages = tuple(Passage((low[j], high[j]), (early[j], late[j])) for j in range(3))
    return LawBounds(*passages, oracle_bounds("clipped"), oracle_bounds("raw"), spill)
