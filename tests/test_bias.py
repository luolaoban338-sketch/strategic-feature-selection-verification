"""Independent finite-law and finite-sample checks for Proposition I."""

from fractions import Fraction as F
from itertools import combinations, product
from statistics import median

import pytest

from strategic_rc.bias import (
    GroupedStatistic,
    PopulationCell,
    grouped_statistic,
    in_reversal_interval,
    location_bias,
    triple_target,
)


def test_iid_target_agrees_with_full_product_law_including_ties():
    law = [(4, F(1, 5)), (-8, F(1, 10)), (2, F(1, 2)), (4, F(1, 5)), (0, 0)]
    reference = sum(
        median((x, y, z)) * p * q * r for (x, p), (y, q), (z, r) in product(law, repeat=3)
    )
    assert triple_target(iter(law)) == reference
    assert triple_target([("1.25", 1)]) == F(5, 4)


def test_unsafe_reversal_persists_with_capping():
    law = [(0, F(3, 4)), (4, F(1, 4))]
    cell = PopulationCell.from_law(1, 1, F(-1, 2), law)
    assert (cell.mean, cell.location, cell.baseline_risk) == (1, F(5, 8), 3)
    report = location_bias([cell], F(1, 16))
    assert (report.theta, report.shift, report.limit) == (F(1, 16), F(3, 8), F(-5, 16))
    assert report.strict_reversal
    capped = PopulationCell.from_law(1, 1, F(-1, 2), law, cap=1, zeta="0.5")
    report = location_bias([capped], F(1, 16))
    assert report.baseline_shift == F(-5, 32)
    assert report.limit == F(-5, 32)
    assert report.strict_reversal


def test_grouped_population_matches_direct_squared_losses():
    groups = [
        (F(2, 7), -2, F(1, 2), [(1, F(1, 3)), (3, F(2, 3))]),
        (F(5, 7), 1, -2, [(2, F(1, 4)), (-3, F(3, 4))]),
    ]
    cells = [PopulationCell.from_law(*row, cap=6, zeta=2) for row in groups]
    eps = F(2, 5)
    result = location_bias(cells, eps)
    assert result.theta == sum(
        w * p * ((a + d - y) ** 2 - (1 + eps) * (a - y) ** 2)
        for w, a, d, law in groups
        for y, p in law
    )
    assert result.limit == sum(
        g.weight
        * (g.difference**2 + 2 * g.difference * (g.baseline - g.location) - eps * g.baseline_limit)
        for g in cells
    )


def test_strict_interval_excludes_both_endpoints():
    # sqrt(eps*s)=1, h+sqrt(h^2+eps*S)=3.
    for v in (0, 1, 1 + F(1, 10**70), 2, 3 - F(1, 10**70), 3, 4):
        assert in_reversal_interval(v, 1, 1, 1, 3) == (1 < v < 3)
        report = location_bias([PopulationCell(1, 0, -v, 0, -1, 1, 3)], 1)
        assert report.strict_reversal == (1 < v < 3)
    assert location_bias([PopulationCell(1, 0, -3, 0, -1, 1, 3)], 1).limit == 0
    assert not in_reversal_interval(1, 1, 1, 16, 0)
    assert in_reversal_interval(1, 1, 1, 0, 0)


def test_skewed_four_atom_law_can_have_zero_bias():
    r, p, q = F(1, 1000), F(1, 5), F(1, 3)

    def k(x):
        return x * (3 - 2 * x)

    w = (k(p) - k(r)) / (k(q) - k(r))
    b = w / q
    law = [(-1 / p, p), (0, 1 - p - q), (b, q - r), (b + (1 - w) / r, r)]
    cell = PopulationCell.from_law(1, 0, -1, law)
    assert sum(y**3 * mass for y, mass in law) > 0
    assert cell.mean == cell.location == 0
    assert location_bias([cell], F(1, 10)).shift == 0


def _brute_location(y):
    triples = list(combinations(y, 3))
    return F(sum(median(x) for x in triples), len(triples))


def test_sample_branch_against_explicit_triples_and_deletions():
    groups = [
        (F(1, 4), 1, 3, [4, -1, 4, 1, 2, -8]),
        (F(3, 4), 3, -1, [2, 9, 4, -1]),
    ]
    eps, t, zeta = F(1, 5), F(3, 2), F(4, 5)
    result = grouped_statistic(groups, eps, cap=4, zeta=zeta, t=t)
    linear = baseline = variance = F(0)
    for p, a, d, y in groups:
        center = _brute_location(y)
        k = len(y)
        deleted = [_brute_location(y[:i] + y[i + 1 :]) for i in range(k)]
        linear += p * ((a + d - center) ** 2 - (a - center) ** 2)
        baseline += p * zeta * sum(min((a - v) ** 2, 4) for v in y) / k
        variance += (p * d) ** 2 * F(k - 1, k) * sum((x - center) ** 2 for x in deleted)
    assert (result.linear, result.baseline) == (linear, baseline)
    assert result.contrast == linear - eps * baseline
    assert result.margin_squared == t**2 * variance


@pytest.mark.parametrize("x", [-2, -1, 0, 1, 2])
@pytest.mark.parametrize("t", [F(3, 2), F(-3, 2), F(0)])
def test_exact_signed_radical_at_cancellation(x, t):
    result = GroupedStatistic(F(x), F(0), F(x), F(4, 9), t)
    total = x + t * F(2, 3)
    assert result.sign == (total > 0) - (total < 0)


@pytest.mark.parametrize(
    "law",
    [
        [],
        [(1, -1), (2, 2)],
        [(1, "0.9")],
        [(2, 1.0)],
        [(False, 1)],
        ["11"],
    ],
)
def test_invalid_law_rejected(law):
    with pytest.raises(ValueError):
        triple_target(law)


def test_invalid_population_inputs_rejected():
    with pytest.raises(ValueError):
        PopulationCell(1, 0, -1, 2, 1, 3, 0)
    with pytest.raises(ValueError):
        location_bias([PopulationCell("0.7", 0, -1, 0, 0, 0, 0)], 1)
    with pytest.raises(ValueError):
        in_reversal_interval(1, 1, 1, -1, 0)
    with pytest.raises(ValueError):
        PopulationCell.from_law(1, 1, 1, [(0, 1)], cap=0)


def test_invalid_sample_inputs_rejected():
    for group in [(1, 0, 2, [1, 2, 3]), (1, 0, 2, "1111"), ("0.2", 0, 2, range(5))]:
        with pytest.raises(ValueError):
            grouped_statistic([group], 1, cap=1, zeta=1, t=1)
    for epsilon, cap, zeta in [(0, 1, 1), (1, 0, 1), (1, 1, -1)]:
        with pytest.raises(ValueError):
            grouped_statistic([(1, 0, 1, range(5))], epsilon, cap=cap, zeta=zeta, t=1)
