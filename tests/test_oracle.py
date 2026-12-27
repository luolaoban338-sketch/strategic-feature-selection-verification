"""Finite-law Bellman checks against independent exact event calculations."""

from fractions import Fraction as F
from itertools import product

import pytest

from strategic_rc.oracle import WorkLimitExceeded, optimal_deadline


BINARY = [(-1, F(3, 4)), (1, F(1, 4))]


def test_only_interior_bet_attains_two_crossing_opportunities():
    # Target 6/5. A first win requires lambda >= 1/5. Recovery on a
    # loss then win requires (1-lambda)*3/2 >= 6/5, hence lambda <= 1/5.
    result = optimal_deadline(BINARY, n=2, alpha=F(5, 6), U=1, c=F(1, 2))
    assert result.first_stake == F(1, 5)
    assert result.power == F(15, 16)
    assert result.feedback(1, F(4, 5)).stake == F(1, 2)
    assert result.feedback(1, F(6, 5)).miss == 0
    assert result.feedback(0, F(6, 5) - F(1, 10**90)).miss == 1
    assert result.feedback(0, F(6, 5)).miss == 0
    assert result.feedback(2, 0).miss == 1
    weaker = optimal_deadline(BINARY, n=2, alpha=F(5, 6) - F(1, 10**90), U=1, c=F(1, 2))
    assert weaker.power == F(3, 4)


def test_first_draw_allowed_and_pilot_is_fully_charged():
    cfg = dict(alpha=F(5, 6), U=1, c=F(1, 2))
    a = optimal_deadline(BINARY, n=2, **cfg)
    b = optimal_deadline(BINARY, n=2, m=1, **cfg)
    c = optimal_deadline(BINARY, n=4, m=2, **cfg)
    assert a.power > b.power
    assert a.power == c.power
    assert c.first_stake == c.feedback(3).stake == 0
    assert c.first_eligible_stake == a.first_stake
    assert optimal_deadline(BINARY, n=2, m=2, **cfg).power == 0
    assert optimal_deadline(BINARY, n=0, **cfg).power == 0


def test_kink_and_endpoint_conventions():
    cfg = dict(n=1, U=2, c=F(1, 2))
    law = [(-8, 1)]
    assert optimal_deadline(law, alpha=F(1, 3), **cfg).first_stake == F(1, 4)
    assert optimal_deadline(law, alpha=F(1, 3), multiplier="clipped", **cfg).power == 0
    assert optimal_deadline(law, alpha=F(1, 2), multiplier="clipped", **cfg).power == 1
    assert optimal_deadline([(0, 1)], alpha=F(1, 2), **cfg).power == 0
    result = optimal_deadline(
        [(-4, F(3, 4)), (1, F(1, 4))], n=2, U=1, c=F(1, 2), alpha=F(3, 5), multiplier="clipped"
    )
    assert result.first_stake == F(1, 6)
    assert result.power == F(15, 16)


def _two_draw_reference(law, cap, target, clipped):
    # On the last draw, betting the cap maximizes the probability of a
    # crossing from every surviving state. Each path therefore constrains
    # the first stake to an interval. Count path weights at all endpoints.
    def factor(z, stake):
        return min(2, 1 - z * stake) if clipped else 1 - z * stake

    paths = []
    stakes = {F(0), cap}
    for (z, p), (other, q) in product(law, repeat=2):
        required = target / max(1, factor(other, cap))
        if z and 0 <= (1 - required) / z <= cap:
            stakes.add((1 - required) / z)
        paths.append((z, required, p * q))
    return max(
        sum(prob for z, level, prob in paths if factor(z, stake) >= level) for stake in stakes
    )


@pytest.mark.parametrize("mode", ["raw", "clipped"])
def test_whole_value_function_against_two_draw_path_intervals(mode):
    law = [(-5, F(1, 7)), (-1, F(2, 7)), (0, F(1, 7)), (2, F(3, 7))]
    result = optimal_deadline(law, n=2, alpha=F(1, 3), U=2, c="0.8", multiplier=mode)
    for i in range(1, 121):
        target = 1 + F(i, 13)
        power = _two_draw_reference(law, F(2, 5), target, mode == "clipped")
        assert result.feedback(2, 3 / target).miss == 1 - power


@pytest.mark.parametrize("mode", ["raw", "clipped"])
def test_all_binary_three_draw_events_by_backward_capital_requirements(mode):
    # Directly price every subset of the eight paths. At a node with
    # capital w in target units, a dollar bet q must satisfy
    # w+6q >= left, w-2q >= right, 0 <= q <= (2/5)w.
    # Clipping adds 2w >= left. Eliminating q yields the maximum below.
    law = [(-6, F(2, 3)), (2, F(1, 3))]
    result = optimal_deadline(law, n=3, alpha=F(1, 2), U=2, c=F(4, 5), multiplier=mode)
    weights = [a * b * c for (_, a), (_, b), (_, c) in product(law, repeat=3)]
    prices = {}
    for event in product((F(0), F(1)), repeat=8):
        req = event
        for _ in range(3):
            req = [
                max(
                    right,
                    left * F(5, 17),
                    (left + 3 * right) / 4,
                    left / 2 if mode == "clipped" else 0,
                )
                for left, right in zip(req[::2], req[1::2])
            ]
        mass = sum(p * x for p, x in zip(weights, event))
        prices[req[0]] = max(prices.get(req[0], 0), mass)
    best = F(0)
    for required in sorted(prices):
        if required > 0:
            assert result.feedback(3, 2 * required - F(1, 10**30)).miss == 1 - best
        best = max(best, prices[required])
        assert result.feedback(3, 2 * required).miss == 1 - best


@pytest.mark.parametrize("mode", ["raw", "clipped"])
def test_feedback_attains_the_reported_optimum_on_every_subtree(mode):
    law = [(-7, F(1, 5)), (-1, F(3, 5)), (2, F(1, 5))]
    result = optimal_deadline(law, n=5, m=1, alpha=F(3, 7), U=2, c=F(4, 5), multiplier=mode)

    def subtree(t, wealth):
        action = result.feedback(t, wealth)
        assert 0 <= action.stake <= F(2, 5)
        if wealth >= F(7, 3):
            assert action.stake == action.miss == 0
            return 0
        if not t:
            assert action.miss == 1 and action.stake == 0
            return 1
        total = F(0)
        for z, p in law:
            f = 1 - z * action.stake
            if mode == "clipped":
                f = min(2, f)
            total += p * subtree(t - 1, wealth * f)
        assert action.miss == total
        return total

    assert subtree(5, F(1)) == result.miss


def test_aggregation_and_explicit_work_limit():
    cfg = dict(n=4, alpha=F(1, 3), U=1, c=F(1, 2))
    law = [(1, "0.25"), (-1, "0.5"), (0, 0), (-1, F(1, 4))]
    assert optimal_deadline(iter(law), **cfg) == optimal_deadline(BINARY, **cfg)
    with pytest.raises(WorkLimitExceeded):
        optimal_deadline(law, max_work=10, **cfg)


def test_invalid_problem_definitions():
    cfg = dict(n=2, alpha=F(1, 3), U=1, c=F(1, 2))
    for bad in (
        dict(n=True),
        dict(n=-1),
        dict(m=3),
        dict(m=-1),
        dict(c=1),
        dict(alpha=0),
        dict(U=0),
        dict(multiplier="adapt"),
        dict(max_work=0),
    ):
        with pytest.raises(ValueError):
            optimal_deadline(BINARY, **(cfg | bad))
    for law in ([], [(0, "0.9")], [(2, 1)], [(1, -1), (0, 2)], [(0, 1.0)]):
        with pytest.raises(ValueError):
            optimal_deadline(law, **cfg)
    result = optimal_deadline(BINARY, **cfg)
    for t, wealth in [(-1, 1), (3, 1), (1, -1), (1, 1.0)]:
        with pytest.raises(ValueError):
            result.feedback(t, wealth)
