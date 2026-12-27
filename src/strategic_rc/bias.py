"""Proposition I. Exact diagnostics for the effect of a location substitution.

The population calculation uses externally specified conditional moments or
finite laws. The sample calculation reconstructs the grouped statistic. Neither
provides a p-value or a sequential approval rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F

from .baselines import triple_jackknife, triple_location
from .exact import _items, as_fraction


def _positive(value, name):
    x = as_fraction(value)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _scale(zeta):
    zeta = as_fraction(zeta)
    if zeta < 0:
        raise ValueError("zeta must be nonnegative")
    return zeta


def _weight(x):
    x = as_fraction(x)
    if not 0 <= x <= 1:
        raise ValueError("weights must lie in [0,1]")
    return x


def _law(law):
    atoms = []
    for pair in _items(law):
        response, probability = _items(pair)
        atoms.append((as_fraction(response), _weight(probability)))
    if sum(p for _, p in atoms) != 1:
        raise ValueError("probabilities must sum to one")
    return sorted(atoms)


def _triple_target(atoms):
    # P(median <= y) = G(F(y)), where G is the binomial majority probability.
    # Ties telescope when an atom is given in multiple pieces.
    total = cdf = previous = F(0)
    for y, p in atoms:
        cdf += p
        current = cdf**2 * (3 - 2 * cdf)
        total += y * (current - previous)
        previous = current
    return total


def triple_target(law) -> F:
    """Mean of the median of three iid draws from (response, probability) pairs."""
    return _triple_target(_law(law))


@dataclass(frozen=True)
class PopulationCell:
    """Conditional summaries for one cell with predictions a and a + d.

    baseline_risk is E[(a-Y)^2 | cell]. baseline_limit is the corresponding
    contribution to S before weighting. The location can be any supplied T.
    """

    weight: F
    baseline: F
    difference: F
    mean: F
    location: F
    baseline_risk: F
    baseline_limit: F

    def __post_init__(self):
        object.__setattr__(self, "weight", _weight(self.weight))
        for key in (
            "baseline",
            "difference",
            "mean",
            "location",
            "baseline_risk",
            "baseline_limit",
        ):
            object.__setattr__(self, key, as_fraction(getattr(self, key)))
        if self.baseline_risk < (self.baseline - self.mean) ** 2:
            raise ValueError("baseline risk is smaller than squared mean residual")

    @classmethod
    def from_law(cls, weight, baseline, difference, law, *, cap=None, zeta=1):
        """Compute T for iid triples and S for scaled, optionally capped loss."""
        atoms = _law(law)
        a = as_fraction(baseline)
        m = sum(y * p for y, p in atoms)
        s = sum((a - y) ** 2 * p for y, p in atoms)
        capped = s
        if cap is not None:
            cap = _positive(cap, "cap")
            capped = sum(min((a - y) ** 2, cap) * p for y, p in atoms)
        return cls(weight, a, difference, m, _triple_target(atoms), s, _scale(zeta) * capped)


@dataclass(frozen=True)
class BiasReport:
    """The true contrast and the two terms in the signed shift B."""

    theta: F
    location_shift: F
    baseline_shift: F

    @property
    def shift(self) -> F:
        return self.location_shift + self.baseline_shift

    @property
    def limit(self) -> F:
        return self.theta - self.shift

    @property
    def strict_reversal(self) -> bool:
        """True only for an unsafe proposal with a strictly negative limit."""
        return self.theta > 0 and self.limit < 0


def location_bias(cells, epsilon) -> BiasReport:
    """Evaluate the Proposition I sign criterion with population weights.

    Probability limits require consistency and a vanishing margin as in the
    manuscript. A zero limit leaves the limiting decision undetermined.
    """
    eps = _positive(epsilon, "epsilon")
    mass = theta = location = baseline = F(0)
    for g in _items(cells):
        if not isinstance(g, PopulationCell):
            raise TypeError("expected PopulationCell entries")
        p, d = g.weight, g.difference
        mass += p
        theta += p * (d**2 + 2 * d * (g.baseline - g.mean) - eps * g.baseline_risk)
        location += p * 2 * d * (g.location - g.mean)
        baseline += p * eps * (g.baseline_limit - g.baseline_risk)
    if mass != 1:
        raise ValueError("cell weights must sum to one")
    return BiasReport(theta, location, baseline)


def in_reversal_interval(v, h, epsilon, s, S) -> bool:
    """Strict membership for a=m, d=-v, h=E[m-T]>0 and s,S nonnegative.

    Compare both quadratics exactly, including equality at either endpoint.
    """
    h = _positive(h, "h")
    eps = _positive(epsilon, "epsilon")
    v, s, S = map(as_fraction, (v, s, S))
    if s < 0 or S < 0:
        raise ValueError("s and S must be nonnegative")
    return v > 0 and v**2 > eps * s and v**2 - 2 * v * h < eps * S


@dataclass(frozen=True)
class GroupedStatistic:
    """The statistic is contrast + t * sqrt(variance)."""

    linear: F
    baseline: F
    contrast: F
    variance: F
    t: F

    @property
    def margin_squared(self) -> F:
        return self.t**2 * self.variance

    @property
    def sign(self) -> int:
        """Exact sign including the signed radical, even at cancellation."""
        x, y = self.contrast, self.t
        if self.margin_squared == 0:
            return (x > 0) - (x < 0)
        if x * y >= 0:
            return (y > 0) - (y < 0)
        delta = x**2 - self.margin_squared
        return ((x > 0) - (x < 0)) * ((delta > 0) - (delta < 0))


def grouped_statistic(groups, epsilon, *, cap, zeta, t) -> GroupedStatistic:
    """Reconstruct the grouped robust branch for small diagnostic inputs.

    Supply (population weight, baseline, difference, responses) per cell.
    Distinct sample indices form the triples. Each cell requires at least
    four observations for the delete-one variance.
    """
    eps = _positive(epsilon, "epsilon")
    cap = _positive(cap, "cap")
    zeta, t = _scale(zeta), as_fraction(t)
    mass = linear = baseline = variance = F(0)
    for row in _items(groups):
        weight, a, d, responses = _items(row)
        p, a, d = _weight(weight), as_fraction(a), as_fraction(d)
        values = tuple(as_fraction(y) for y in _items(responses))
        location = triple_location(values)
        variance += (p * d) ** 2 * triple_jackknife(values)
        mass += p
        linear += p * (d**2 + 2 * d * (a - location))
        baseline += p * zeta * sum(min((a - y) ** 2, cap) for y in values) / len(values)
    if mass != 1:
        raise ValueError("cell weights must sum to one")
    return GroupedStatistic(linear, baseline, linear - eps * baseline, variance, t)
