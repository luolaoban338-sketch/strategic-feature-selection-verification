"""Independent first-hit trees, a tangent optimum and a quadratic field check."""

from fractions import Fraction as F
from itertools import product
from math import prod

import pytest

from strategic_rc.oracle import WorkLimitExceeded, optimal_deadline
from strategic_rc.static import AlgebraicStake, best_constant, constant_passage


LAW = [(-6, F(1, 4)), (-1, F(1, 8)), (0, F(3, 8)), (2, F(1, 4))]
OPTIONS = dict(alpha=F(1, 2), U=2, c=F(4, 5))


@pytest.fixture(autouse=True)
def python_ground_arithmetic(monkeypatch):
    # Avoid loading optional native accelerators in the reference checks.
    monkeypatch.setenv("MPMATH_NOGMPY", "1")
    monkeypatch.setenv("SYMPY_GROUND_TYPES", "python")


def _words(law, n, m, alpha, stake):
    hits = [F(0)] * (n - m)
    for path in product(law, repeat=n - m):
        capital = alpha
        for i, (z, _) in enumerate(path):
            capital *= 1 - stake * z
            if capital >= 1:
                hits[i] += prod(p for z, p in path)
                break
    return tuple(hits)


@pytest.mark.parametrize("n,m", [(0, 0), (4, 4), (4, 0), (6, 2)])
@pytest.mark.parametrize("stake", [0, F(1, 6), F(1, 5), F(2, 5)])
def test_grouped_and_convolution_agree_with_all_paths(n, m, stake):
    expected = _words(LAW, n, m, OPTIONS["alpha"], stake)
    config = dict(OPTIONS, n=n, m=m, stake=stake)
    result = constant_passage(LAW, **config)
    assert result == constant_passage(iter(LAW), method="convolution", **config)
    assert result.active_hits == expected
    assert result.miss == 1 - sum(expected)
    assert result.n == n
    assert result.mean_labels == m + sum(1 - sum(expected[:j]) for j in range(n - m))


def test_first_maximum_includes_recovery_and_respects_threshold_atoms():
    # At fixed fraction 1/2, the factors are 2 and 1/2. A first hit on
    # draw three requires the unique surviving word loss, gain, gain.
    law = [(-2, F(1, 2)), (1, F(1, 2))]
    options = dict(n=5, m=2, U=1, c=F(1, 2), alpha=F(1, 2), stake=F(1, 2))
    result = constant_passage(law, method="convolution", **options)
    assert result.active_hits == (F(1, 2), 0, F(1, 8))
    assert result.power == F(5, 8)
    assert result.mean_labels == 4
    assert result == constant_passage(law, **options)


def test_only_a_tangent_fraction_attains_the_optimum():
    # A loss then a gain requires (1-t)(1+3t) >= 4/3, equality only at t=1/3.
    law = [(-3, F(1, 2)), (1, F(1, 2))]
    options = dict(n=2, U=1, c=F(4, 5), alpha=F(3, 4))
    result = best_constant(law, **options)
    assert result.stake == F(1, 3)
    assert result.power == F(3, 4)
    assert result == constant_passage(
        law, stake=result.stake, method="convolution", **options
    )
    for sign in (-1, 1):
        near = constant_passage(
            law, stake=result.stake + sign * F(1, 10**100), **options
        )
        assert near.power == F(1, 2)
    assert (
        best_constant(law, **(options | dict(n=5, m=3))).mean_labels
        == 3 + result.mean_labels
    )


def _positive(a, b):
    # Is a+b*sqrt(5) >= 0? All comparisons take place over rationals.
    if b == 0:
        return a >= 0
    if b > 0:
        return a >= 0 or 5 * b * b >= a * a
    return a >= 0 and a * a >= 5 * b * b


def test_algebraic_tangent_and_witness_replay():
    # On a prefix containing all four atoms, the signed threshold
    # polynomial is proportional to -(t^2-10t+5)^2. The unique feasible
    # zero is 5-2 sqrt(5). Rounding it loses exactly the boundary paths.
    law = [(z, F(1, 4)) for z in (F(-1), F(1, 3), F(1, 7), F(1, 11))]
    cfg = dict(n=4, U=1, c=F(4, 5), alpha=F(231, 256))
    best = best_constant(law, **cfg)
    assert isinstance(best.stake, AlgebraicStake)
    lo, hi = best.stake.interval
    assert lo < hi and _positive(5 - lo, -2) and _positive(hi - 5, 2)
    # Verify the supplied polynomial exactly at the surd by Horner's rule.
    a = b = F(0)
    for coefficient in best.stake.coefficients:
        a, b = 5 * a - 10 * b + coefficient, 5 * b - 2 * a
    assert a == b == 0
    hits = [F(0)] * 4
    for path in product(law, repeat=4):
        a, b = cfg["alpha"], F(0)
        for i, (z, _) in enumerate(path):
            # (a+b sqrt(5)) times (1-5z+2z sqrt(5)).
            a, b = a * (1 - 5 * z) + 10 * b * z, b * (1 - 5 * z) + 2 * a * z
            if _positive(a - 1, b):
                hits[i] += F(1, 256)
                break
    assert tuple(hits) == best.active_hits
    assert best == constant_passage(law, stake=best.stake, **cfg)
    mid = constant_passage(law, stake=(lo + hi) / 2, **cfg)
    assert mid.power < best.power
    assert best_constant(law, **cfg, isolation_bits=3).power == best.power


def test_exact_stake_upper_endpoint_and_zero_growth():
    law = [(-3, 1)]
    cfg = dict(n=1, alpha=F(1, 2), U=1, c=F(1, 3))
    assert best_constant(law, **cfg).stake == F(1, 3)
    assert best_constant(law, **(cfg | dict(c=F(1, 3) - F(1, 10**60)))).power == 0
    assert best_constant([(0, 1)], **cfg).stake == 0
    assert best_constant([(1, 1)], **cfg).power == 0
    assert best_constant(law, **cfg, m=1).mean_labels == 1


def test_duplicated_atoms_and_coincident_prefix_roots():
    repeated = [(-3, F(1, 5)), (0, F(1, 5)), (-3, F(1, 5)), (1, F(2, 5))]
    grouped = [(1, F(2, 5)), (-3, F(2, 5)), (0, F(1, 5))]
    cfg = dict(n=4, alpha=F(3, 4), U=1, c=F(4, 5))
    result = best_constant(repeated, **cfg)
    assert result == best_constant(grouped, **cfg)
    assert result.active_hits == _words(grouped, 4, 0, cfg["alpha"], result.stake)


@pytest.mark.parametrize("m", [0, 1, 3])
def test_optimized_constant_vs_budget_grid_and_dynamic_benchmark(m):
    cfg = dict(OPTIONS, n=4, m=m)
    result = best_constant(LAW, **cfg)
    assert result == constant_passage(LAW, **cfg, stake=result.stake)
    assert result.power <= optimal_deadline(LAW, **cfg, max_work=5_000_000).power
    for j in range(33):
        fixed = constant_passage(LAW, **cfg, stake=F(j, 80))
        assert (fixed.power, -fixed.mean_labels) <= (result.power, -result.mean_labels)


def test_reject_incorrect_algebraic_witness_and_methods():
    cfg = dict(OPTIONS, n=2)
    for witness in (
        AlgebraicStake((1, 0, 1), (0, F(1, 3))),
        AlgebraicStake((20, -9, 1), (0, F(2, 5))),
        AlgebraicStake((3, -1), (0, 1)),
    ):
        with pytest.raises(ValueError):
            constant_passage(LAW, **cfg, stake=witness)
    with pytest.raises(ValueError):
        constant_passage(
            LAW,
            **cfg,
            stake=AlgebraicStake((3, -1), (0, F(2, 5))),
            method="convolution",
        )
    with pytest.raises(ValueError):
        AlgebraicStake((0, 2, -1), (0, F(1, 3)))
    with pytest.raises(ValueError):
        constant_passage(LAW, **cfg, stake=0, method="last_draw")


def test_explicit_limits_and_input_validation():
    for kwargs in (
        dict(n=-1),
        dict(n=2, m=3),
        dict(n=True),
        dict(n=1, alpha=1),
        dict(n=1, c=1),
        dict(n=1, isolation_bits=0),
        dict(n=1, max_work=False),
    ):
        with pytest.raises(ValueError):
            best_constant(LAW, **(OPTIONS | kwargs))
    with pytest.raises(WorkLimitExceeded):
        best_constant(LAW, n=10, max_work=50, **OPTIONS)
    with pytest.raises(WorkLimitExceeded):
        constant_passage(
            LAW, n=5, stake=F(1, 6), method="convolution", max_work=11, **OPTIONS
        )
    for law in ([], [(3, 1)], [(1, F(1, 2))], [(-2, 1), (-1, -1)]):
        with pytest.raises(ValueError):
            best_constant(law, n=2, **OPTIONS)
    for stake in (-1, 0.1, F(2, 5) + F(1, 10**40)):
        with pytest.raises(ValueError):
            constant_passage(LAW, n=2, stake=stake, **OPTIONS)
