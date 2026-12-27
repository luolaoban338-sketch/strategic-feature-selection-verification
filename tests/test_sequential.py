"""Pathwise, filtration and finite null-tree checks for today's account."""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product

import pytest

from strategic_rc.history import Design
from strategic_rc.sequential import Account, Bet, verify_scores


@pytest.mark.parametrize("raw", [False, True])
def test_all_prefixes_vs_independent_bisection(raw):
    # No discarded squares, root formula, or use of the rounded radius.
    scores = [-9, -3, 1, -1, -5, -2, -2, 1, 0] * 4
    plan = Design(len(scores), 6, "0.4", "0.25", "0.8", digits=12)
    account = Account(plan, 1, raw=raw, stop_on_hit=False)
    with localcontext() as ctx:
        ctx.prec = 100
        R = D(1).exp() * D(30).ln()
        wealth = peak = D(1)
        first = None
        for j, score in enumerate(scores):

            def feasible(t):
                return sum(min((z * t) ** 2, 1) for z in scores[:j]) <= R

            a, b = D(0), D("0.8")
            if j < plan.m:
                b = a
            elif not feasible(b):
                for _ in range(235):
                    x = (a + b) / 2
                    if feasible(x):
                        a = x
                    else:
                        b = x
            lo, hi = account.next_stake
            assert lo <= F(b) <= hi
            mult = 1 - score * b
            wealth *= mult if raw else min(2, mult)
            peak = max(peak, wealth)
            if peak >= D("2.5") and first is None:
                first = j + 1
            state = account.observe(score)
            assert state.wealth[0] <= F(wealth) <= state.wealth[1]
            assert state.peak[0] <= F(peak) <= state.peak[1]
            assert state.first_hit == first
    assert state.done and state.labels == plan.n


def test_locked_bets_are_prepared_before_reading_rows_and_not_after_stop():
    calls = []

    def policy(past):
        calls.append(past.scores)
        return 0 if not past.scores else past.cap

    def scores():
        assert calls == [()]
        yield 1
        assert calls == [(), (1,)]
        yield -4
        raise AssertionError("consumed a post-stop label")

    state = verify_scores(Design(8, 3, "0.5", "0.2"), 1, scores(), policy=policy)
    assert state.approved and state.first_hit == state.labels == 2
    assert len(calls) == 2


def test_raw_is_allowed_immediate_budget_dependent_and_arbitrarily_small_bets():
    def policy(past):
        return past.cap / past.design.n**20

    for n in (2, 200):
        d = Design(n, 1, "0.5", "0.2")
        state = verify_scores(d, 1, [-2 * n**20], raw=True, policy=policy)
        assert state.approved and state.labels == 1
        assert not verify_scores(d, 1, [-2 * n**20], raw=True).approved


def test_custom_lower_clip_and_zero_stakes():
    d = Design(4, 1, "0.25", "0.2")
    account = Account(d, 2, policy=lambda p: Bet(p.cap, 1))
    assert account.observe(-100).wealth == (F(5, 4),) * 2
    assert verify_scores(d, 2, [-100] * 4, policy=lambda p: 0).peak == (1, 1)
    for action in (Bet(F(1, 4), -1), F(1, 3), -1, 0.0):
        with pytest.raises(ValueError):
            Account(d, 2, policy=lambda p: action)
    with pytest.raises(ValueError):
        Account(d, 2, raw=True, policy=lambda p: Bet(0, 1))


def test_invalid_score_cannot_be_replaced():
    a = Account(Design(4, 1, "0.25", "0.2"), 1)
    with pytest.raises(ValueError):
        a.observe(2)
    with pytest.raises(RuntimeError):
        a.observe(-5)
    with pytest.raises(RuntimeError):
        _ = a.state


def test_numerically_ambiguous_is_not_approved():
    alpha = F(10001, 20000)
    d = Design(2, 1, alpha, "0.2", digits=1)
    z = 2 * (1 - 1 / alpha)
    s = verify_scores(d, 1, [0, z])
    assert s.done and s.unresolved and not s.approved
    assert verify_scores(Design(2, 1, alpha, "0.2"), 1, [0, z]).approved


def test_raw_dominance_including_non_dyadic_tie_and_inexact_products():
    scores = [0, -F(2, 3), -2 - F(1, 10**83)] + [1, 1, -1, -3, 0, -6] * 7
    for digits in (1, 40):
        d = Design(len(scores), 1, F(3, 8), F(1, 2), digits=digits)
        a, b = [Account(d, 1, raw=r, stop_on_hit=False) for r in (False, True)]
        for z in scores:
            assert a.next_stake == b.next_stake
            x, y = a.observe(z), b.observe(z)
            assert y.wealth[0] >= x.wealth[0] and y.pvalue <= x.pvalue
        assert x.first_hit == y.first_hit == 3


@pytest.mark.parametrize("raw", [False, True])
def test_exact_anytime_null_mass_on_every_binary_path(raw):
    # E Z = 0, different probabilities. Accumulate full first-hit events.
    d = Design(6, 1, "0.25", "0.2")
    mass = F(0)
    for row in product((-3, 1), repeat=d.n):
        if verify_scores(d, 1, row, raw=raw).approved:
            mass += F(3 ** row.count(1), 4**d.n)
    assert 0 < mass <= d.alpha


def test_short_or_stopped_stream():
    d = Design(5, 2, "0.5", "0.2")
    account = Account(d, 1)
    assert not account.observe(-100).done
    assert not account.observe(-100).done
    assert account.observe(-100).done
    with pytest.raises(RuntimeError):
        account.observe(-100)
    assert not verify_scores(d, 1, []).done
    with pytest.raises(ValueError):
        verify_scores(d, 1, {0, 1})
