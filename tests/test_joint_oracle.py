"""Independent event-tree pricing and exact feedback replay."""

from fractions import Fraction as F
from itertools import combinations, product

import pytest

from strategic_rc.continuum import OffsetRectangle
from strategic_rc.exact import ExactSegment
from strategic_rc.joint_oracle import (
    _price,
    joint_deadline,
    joint_continuum,
    joint_cover,
)
from strategic_rc.oracle import WorkLimitExceeded, optimal_deadline


PAIRED = [((-2, 1), F(1, 2)), ((1, -2), F(1, 2))]
TRADE = [((-1,), F(1, 5)), ((-2,), F(3, 10)), ((1,), F(1, 2))]
SETUP = dict(alpha=F(2, 3), U=1, c=F(1, 2))


def _factor(z, stake, clipped):
    value = 1 - z * stake
    return min(F(2), value) if clipped else value


def _direct_price(z, requirements, cap, clipped):
    # Directly minimize required capital over fractions. Compare the
    # ratios r_i/(1-s*z_i) at both endpoints and at every pairwise
    # intersection. Clipping only adds a constant lower bound.
    candidates = {F(0), cap}
    for i, j in combinations(range(len(z)), 2):
        a, b = requirements[i], requirements[j]
        denominator = a * z[j] - b * z[i]
        if denominator:
            stake = (a - b) / denominator
            if 0 < stake < cap:
                candidates.add(stake)
    return min(
        max(req / _factor(score, s, clipped) for req, score in zip(requirements, z))
        for s in candidates
    )


@pytest.mark.parametrize("clipped", [False, True])
def test_all_prices_and_witnesses_against_direct_fraction_minimization(clipped):
    cap = F(2, 5)
    for scores in product(map(F, (-7, -1, 0, 2)), repeat=3):
        for remaining in product((F(0), F(2, 3), F(1)), repeat=3):
            price, stake = _price(scores, remaining, cap, clipped)
            assert price == _direct_price(scores, remaining, cap, clipped)
            assert 0 <= stake <= cap
            assert all(
                price * _factor(z, stake, clipped) >= req
                for z, req in zip(scores, remaining)
            )


def _full_trees(law, cap, clipped, draws, initial):
    # Enumerate the entire set of prescribed joint stopping events,
    # without Pareto pruning or intermediate affordability checks.
    dimensions = tuple(zip(*(row for row, _ in law)))
    probs = tuple(p for _, p in law)
    success = ((F(1),) * len(dimensions), F(1), F(0))
    old = [success, ((F(0),) * len(dimensions), F(0), F(0))]
    for _ in range(draws):
        new = [success]
        for children in product(old, repeat=len(law)):
            reqs, powers, times = zip(*children)
            prices = tuple(
                _direct_price(zs, rs, cap, clipped)
                for zs, rs in zip(dimensions, zip(*reqs))
            )
            new.append(
                (
                    prices,
                    sum(p * x for p, x in zip(probs, powers)),
                    1 + sum(p * t for p, t in zip(probs, times)),
                )
            )
        old = new
    feasible = {(p, t) for prices, p, t in old if max(prices) <= initial}
    return sorted(
        (p, t)
        for p, t in feasible
        if not any(
            power >= p and time <= t and (power, time) != (p, t)
            for power, time in feasible
        )
    )


def _replay(policy):
    # Reconstruct actual stopped paths from returned actions, independently
    # of the priced contracts. Any earlier unreported hit changes the cost.
    def branch(indices, wealth):
        hit = min(wealth) >= 1
        if hit or len(indices) == policy.n:
            assert policy.feedback(indices) == ()
            return F(hit), F(len(indices))
        stakes = policy.feedback(indices)
        assert len(stakes) == len(wealth)
        assert all(0 <= stake <= policy.c / policy.U for stake in stakes)
        if len(indices) < policy.m:
            assert not any(stakes)
        assert all(stake == 0 for w, stake in zip(wealth, stakes) if w >= 1)
        power = cost = F(0)
        for j, (scores, mass) in enumerate(policy.law):
            next_wealth = tuple(
                w * _factor(z, b, policy.multiplier == "clipped")
                for w, z, b in zip(wealth, scores, stakes)
            )
            p, t = branch(indices + (j,), next_wealth)
            power += mass * p
            cost += mass * t
        return power, cost

    assert branch((), (policy.alpha,) * len(policy.law[0][0])) == (
        policy.power,
        policy.mean_labels,
    )


@pytest.mark.parametrize("mode", ["raw", "clipped"])
@pytest.mark.parametrize(
    "law,draws",
    [
        (PAIRED, 3),
        ([((-6, 1), F(2, 3)), ((1, -3), F(1, 3))], 3),
        ([((-4, 1), F(1, 5)), ((-1, -4), F(3, 10)), ((1, -1), F(1, 2))], 2),
    ],
)
def test_full_frontier_against_all_success_trees(mode, law, draws):
    result = joint_deadline(law, n=draws, multiplier=mode, **SETUP)
    actual = [(p.power, p.mean_labels) for p in result.frontier]
    assert actual == _full_trees(law, F(1, 2), mode == "clipped", draws, F(2, 3))
    for policy in result.frontier:
        _replay(policy)


def test_distinct_crossings_and_different_cost_actions():
    # On the two winning words AB and BA, only one can be financed.
    # A first loss makes a subsequent doubling insufficient for one cost.
    result = joint_deadline(PAIRED, n=2, alpha=F(1, 2), U=1, c=F(1, 2))
    assert result.power == F(1, 4) and result.mean_labels == 2
    first = result.optimum.feedback()
    assert sorted(first) == [0, F(1, 2)]
    winner = first.index(F(1, 2))
    second = result.optimum.feedback([winner])
    assert second == first[::-1]
    _replay(result.optimum)


@pytest.mark.parametrize("mode", ["raw", "clipped"])
def test_relative_miss_and_external_randomization(mode):
    result = joint_deadline(TRADE, n=2, multiplier=mode, **SETUP)
    assert [(p.power, p.mean_labels) for p in result.frontier] == [
        (F(1, 2), F(3, 2)),
        (F(11, 20), F(17, 10)),
    ]
    assert result.miss == F(9, 20)
    assert result.for_miss_ratio(1).mean_labels == result.mean_labels
    deterministic = result.for_power(F(21, 40))
    assert deterministic.power == F(11, 20)
    # Miss ceiling 19/40 is a factor 19/18 above the oracle miss.
    blended = result.for_miss_ratio(F(19, 18), randomized=True)
    assert (blended.power, blended.mean_labels) == (F(21, 40), F(8, 5))
    assert [w for w, p in blended.choices] == [F(1, 2)] * 2
    assert result.for_miss_ratio(100).mean_labels == F(3, 2)
    with pytest.raises(ValueError):
        result.for_power(F(11, 20) + F(1, 10**100))


def test_deterministic_pilot_can_supply_a_random_choice():
    r = joint_deadline(TRADE, n=3, m=1, **SETUP)
    a = r.for_power(F(21, 40))
    assert (a.power, a.mean_labels) == (F(21, 40), F(13, 5))
    assert len(a.choices) == 1
    for pt in r.frontier:
        _replay(pt)
    for i in range(21):
        target = F(1, 2) + F(i, 400)
        result = r.for_power(target, randomized=True)
        # Independent enumeration of every two-policy mixture.
        prices = []
        for low, high in combinations(r.frontier, 2):
            if low.power <= target <= high.power:
                w = (target - low.power) / (high.power - low.power)
                prices.append(low.mean_labels * (1 - w) + high.mean_labels * w)
        assert result.power == target and result.mean_labels == min(prices)


@pytest.mark.parametrize("mode", ["clipped", "raw"])
@pytest.mark.parametrize("draws,pilot", [(0, 0), (2, 2), (3, 0), (4, 1)])
def test_duplicate_costs_agree_with_independent_scalar_bellman(mode, draws, pilot):
    cfg = dict(SETUP, multiplier=mode, n=draws, m=pilot)
    law = [(-7, F(1, 4)), (1, F(3, 4))]
    result = joint_deadline([((z, z), p) for z, p in law], **cfg)
    assert result.power == optimal_deadline(law, **cfg).power
    for policy in result.frontier:
        _replay(policy)


def test_identical_scores_at_distinguishable_symbols_and_unit_power():
    law = [((-8,), F(1, 2)), ((-8,), F(1, 2))]
    raw = joint_deadline(law, n=2, alpha=F(1, 4), U=1, c=F(1, 2))
    assert raw.for_miss_ratio(200).power == 1
    assert raw.mean_labels == 1
    assert len(raw.optimum.law) == 2
    _replay(raw.optimum)
    clipped = joint_deadline(
        law, n=2, alpha=F(1, 4), U=1, c=F(1, 2), multiplier="clipped"
    )
    assert clipped.power == 1 and clipped.mean_labels == 2
    _replay(clipped.optimum)


def test_work_limits_and_invalid_inputs():
    with pytest.raises(WorkLimitExceeded):
        joint_deadline(TRADE, n=3, max_work=10, **SETUP)
    for data in (
        [],
        [((0,), F(1, 2))],
        [((0,), 1), ((0,), 0)],
        [((), 1)],
        [((2,), 1)],
        [((1, 2), 1)],
        [((0,), "0.5"), ((1, 0), "0.5")],
    ):
        with pytest.raises(ValueError):
            joint_deadline(data, n=2, **SETUP)
    for bad in (
        dict(n=True),
        dict(m=4),
        dict(c=1),
        dict(alpha=0),
        dict(U=-1),
        dict(multiplier="auto"),
        dict(max_work=0),
    ):
        with pytest.raises(ValueError):
            joint_deadline(TRADE, **(dict(SETUP, n=2) | bad))
    result = joint_deadline(TRADE, n=2, **SETUP)
    with pytest.raises(ValueError):
        result.for_miss_ratio("0.75")
    for indices in ([True], [3], [-1], [1, 2, 0]):
        with pytest.raises(ValueError):
            result.optimum.feedback(indices)


X = (1, 0)
SHIFT = ExactSegment([2, 1], [1, 1], 1, X, X, [[0, 0], [0, 0]], [[0, 0], [0, 6]])
COMMON = dict(alpha=F(1, 2), c=F(1, 2), n=2)
ATOMS = [(X, 0, F(1, 2)), (X, 6, F(1, 2))]


@pytest.mark.parametrize("mode,truth", [("raw", F(1, 2)), ("clipped", F(1, 4))])
def test_cost_enclosure_and_independent_lifting(mode, truth):
    results = [
        joint_continuum(SHIFT, ATOMS, parts=d, multiplier=mode, **COMMON)
        for d in (1, 2, 4)
    ]
    coarse, middle, fine = results
    assert coarse.power == (0, truth)
    assert coarse.for_power(truth).upper is None
    assert coarse.for_power(truth).allocation is None
    assert coarse.for_miss_ratio(1).upper == 2
    assert middle.power[0] == F(1, 4)
    assert fine.power == (truth, truth)
    assert fine.for_miss_ratio(1).lower == fine.for_miss_ratio(1).upper == 2
    with pytest.raises(ValueError):
        fine.for_power(truth + F(1, 100))
    # Directly evaluate the original paired losses on a different dense
    # rational set using the guaranteed cell strategies. No score extrema
    # from joint_continuum are used in this calculation.
    policy = fine.for_miss_ratio(1).allocation.choices[0][1]
    hits = 0
    for path in product((0, 1), repeat=2):
        all_hit = True
        for index in range(32):
            t = F(index, 31)
            cell = min(3, int(4 * t))
            capital = F(1, 2)
            for step, symbol in enumerate(path):
                if capital >= 1:
                    break
                z = 2 - (6 * t - 6 * symbol) ** 2
                stake = policy.feedback(path[:step])[cell]
                capital *= _factor(z, stake, mode == "clipped")
            all_hit &= capital >= 1
        hits += all_hit
    assert F(hits, 4) == truth


def test_one_interior_point_rules_out_endpoint_approval():
    result = joint_continuum(SHIFT, [(X, 3, 1)], parts=1, **COMMON)
    # Z(t)=2-(6t-3)^2. The endpoints alone pass, but t=1/2 never gains.
    assert joint_deadline([((-7, -7), 1)], U=2, **COMMON).power == 1
    assert result.power == (0, 0)
    assert result.for_miss_ratio(1).upper == 2


def test_outer_box_never_certifies_an_unattainable_counterexample():
    model = OffsetRectangle([1], [0], 1, [0], [0], [0, 1], [0, 1])
    law = [([0], 1, 1)]
    full = joint_continuum(model, law, parts=2, full_rectangle=True, **COMMON)
    outer = joint_continuum(model, law, parts=2, **COMMON)
    assert full.power == (0, 0)
    assert outer.representatives is None and outer.power == (0, 1)
    assert outer.for_power(1).upper is None
    assert outer.for_power(0).lower == 1
    assert outer.for_miss_ratio(1).upper == 2
    assert outer.for_miss_ratio(1).allocation is None
    far = joint_continuum(model, [([0], 6, 1)], parts=2, **COMMON)
    assert far.power == (1, 1)
    assert far.for_power(1).upper == 1


def test_cover_guard_and_model_checks():
    with pytest.raises(WorkLimitExceeded):
        joint_continuum(SHIFT, ATOMS, parts=10**20, **COMMON)
    for options in [
        dict(parts=0),
        dict(parts=1, full_rectangle=True),
        dict(parts=False),
    ]:
        with pytest.raises(ValueError):
            joint_continuum(SHIFT, ATOMS, **options, **COMMON)
    with pytest.raises(ValueError):
        joint_continuum(SHIFT, [([2, 0], 0, 1)], parts=1, **COMMON)


@pytest.mark.parametrize("mode", ["raw", "clipped"])
@pytest.mark.parametrize("m", [0, 1])
def test_disconnected_cover_against_independent_event_pricing(mode, m):
    # Z(t,y)=2-(6t-y)^2 on [0,1/3] union [2/3,1], with y in {0,6}.
    # Upper columns are the two cell maxima. Representatives are attainable
    # costs t=0,1. Sampled interior costs play no role in the certificate.
    law = [((2, -14), (2, -34), F(1, 3)), ((-14, 2), (-34, 2), F(2, 3))]
    result = joint_cover(
        iter(law), n=2 + m, m=m, U=2, c=F(1, 2), alpha=F(1, 2), multiplier=mode
    )
    finite = []
    for y, prob in ((0, F(1, 3)), (6, F(2, 3))):
        scores = tuple(
            2 - (6 * t - y) ** 2 for t in (0, F(1, 5), F(1, 3), F(2, 3), F(5, 6), 1)
        )
        finite.append((scores, prob))
    frontier = _full_trees(finite, F(1, 4), mode == "clipped", 2, F(1, 2))
    power, mean = frontier[-1]
    assert result.power == (power, power)
    assert power == (F(4, 9) if mode == "raw" else F(2, 9))
    time = result.for_miss_ratio(1, randomized=True)
    assert time.lower == time.upper == mean + m
    assert time.allocation is not None
    for weight, policy in time.allocation.choices:
        assert weight > 0
        _replay(policy)


def test_cover_without_representatives_and_unequal_widths():
    empty = joint_cover([((-2,), (), 1)], U=1, **COMMON)
    assert empty.representatives is None and empty.power == (1, 1)
    assert empty.for_power(1).upper == 1
    loose = joint_cover([((1,), (-3, -4), 1)], U=1, **COMMON)
    assert loose.power == (0, 1)
    assert loose.for_power(1).upper is None
    assert loose.for_miss_ratio(1).upper == 2
    swapped = joint_cover([((1,), (-4, -3), 1)], U=1, **COMMON)
    assert swapped.power == loose.power


def test_coverage_cannot_switch_cells_between_symbols():
    # Each row has a dominating column. Neither column dominates the
    # representative jointly, so there is no valid persistent assignment.
    invalid = [((0, -3), (-1,), F(1, 2)), ((-3, 0), (-1,), F(1, 2))]
    with pytest.raises(ValueError, match="common dominating cell"):
        joint_cover(invalid, U=1, **COMMON)


@pytest.mark.parametrize(
    "law",
    [
        [],
        [((), (), 1)],
        [((2,), (), 1)],
        [((0,), (2,), 1)],
        [((0,), (), F(1, 2))],
        [((0,), (), 0), ((0,), (), 1)],
        [((0,), (), F(1, 2)), ((0,), (-1,), F(1, 2))],
        [((0, 0), (), F(1, 2)), ((0,), (), F(1, 2))],
        [({0}, (), 1)],
    ],
)
def test_generic_cover_rejects_invalid_law(law):
    with pytest.raises(ValueError):
        joint_cover(law, U=1, **COMMON)


def test_generic_cover_stops_before_excess_work():
    def large():
        yield from range(4)
        raise AssertionError("read after certificate budget")

    with pytest.raises(WorkLimitExceeded):
        joint_cover([(large(), (), 1)], U=5, max_work=3, **COMMON)
    with pytest.raises(WorkLimitExceeded):
        joint_cover([((0, 0), (0, 0), 1)], U=1, max_work=7, **COMMON)
    with pytest.raises(ValueError):
        joint_cover([((0,), (), 1)], U=1, max_work=False, **COMMON)
