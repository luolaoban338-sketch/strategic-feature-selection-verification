"""Exact mass accounting on small known iid score laws, with no sampling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import prod

from .exact import as_fraction
from .history import Bounds, Design, ordered
from .oracle import WorkLimitExceeded, optimal_deadline
from .sequential import verify_scores


@dataclass(frozen=True)
class Passage:
    power: Bounds
    mean_labels: Bounds

    @property
    def miss(self):
        return 1 - self.power[1], 1 - self.power[0]


@dataclass(frozen=True)
class Comparison:
    clipped: Passage
    matched_raw: Passage
    optimal_clipped_power: F
    optimal_raw_power: F
    immediate_raw_power: F


def compare_deadline(design: Design, U, law, *, max_visits=100_000, max_work=500_000):
    """Compare actual passage, same-stake raw, and three known-law optima.

    max_visits bounds n times the number of full paths for each multiplier.
    max_work limits each Bellman table separately. Both raise on overflow.
    Mean labels include the pilot and charge the full deadline on a miss.
    The bounds collapse to equalities when every crossing time is resolved.
    """
    if not isinstance(design, Design):
        raise TypeError("expected a Design")
    if type(max_visits) is not int or max_visits < design.n:
        raise WorkLimitExceeded("max_visits must cover at least the deadline")
    U = as_fraction(U)
    if U <= 0:
        raise ValueError("positive U required")
    masses = {}
    for pair in ordered(law):
        z, prob = (as_fraction(x) for x in ordered(pair))
        if z > U or not 0 <= prob <= 1:
            raise ValueError("expected scores <= U and probability masses in [0,1]")
        if prob:
            masses[z] = masses.get(z, F(0)) + prob
    if sum(masses.values()) != 1:
        raise ValueError("probabilities must sum to one")
    visits = design.n
    for _ in range(design.n):
        visits *= len(masses)
        if visits > max_visits:
            raise WorkLimitExceeded("path enumeration exceeds max_visits")
    args = dict(n=design.n, U=U, alpha=design.alpha, c=design.c, max_work=max_work)
    atoms = tuple(masses.items())
    clipped = optimal_deadline(atoms, **args, m=design.m, multiplier="clipped")
    raw = optimal_deadline(atoms, **args, m=design.m)
    immediate = optimal_deadline(atoms, **args)

    def passage(use_raw):
        low = high = early = late = F(0)
        for path in product(masses, repeat=design.n):
            weight = prod(masses[z] for z in path)
            state = verify_scores(design, U, path, raw=use_raw)
            low += weight * state.approved
            high += weight * (state.possible_hit is not None)
            early += weight * (state.possible_hit or design.n)
            late += weight * (state.first_hit or design.n)
        return Passage((low, high), (early, late))

    return Comparison(passage(False), passage(True), clipped.power, raw.power, immediate.power)
