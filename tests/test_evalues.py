"""Known identities, exhaustive finite trees and a symbolic tail reduction."""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from statistics import median

import pytest

from strategic_rc.evalues import Plan, Verifier, verify_segment, _choose, _dictionary
from strategic_rc.exact import ExactSegment
from strategic_rc.baselines import (
    b9_proxy, direct_plan, triple_jackknife, triple_location,
)


def test_locked_dictionary_and_threshold():
    for alpha in (F(1, 20), F(1, 2), F(1, 2**25)):
        rule = Plan(3840, alpha)
        entries = _dictionary(rule)
        assert sum(w for w, _, _ in entries) == 1
        assert sum(w for w, _, l in entries if l) == F(1, 16)
        assert all(0 < b < 1 for _, b, _ in entries)
        assert entries[2][:2] == (F(1, 8), F(19, 80))
    assert Plan(3840).base == 11
    assert Plan(3840).cap == 2
    assert _choose([100]*11, 4) == F(1, 2)  # equality accepted
    assert _choose([4]*12, 4) == F(1, 8)
    assert _choose([2**200]*12, 4) == F(1, 2**201)


def test_cash_wealth_and_no_lookahead():
    v = Verifier(Plan(80, mode="fixed"))
    original = v.account_fractions
    for t in range(40):
        before, a = v.wealths[0], v.next_fractions[0]
        s = 2**10
        state = v.observe([s])
        assert state.evidence == before * min(1+a*s, 2)
        assert not state.approved and state.pvalue == 1
        if t < 39:
            assert original == v.account_fractions
    assert v.account_fractions[-2] == F(1, 2048)
    assert v.account_fractions[-1] == F(1, 2)
    assert len(v.next_fractions) == 1
    assert all(x >= 0 for x in (v._books[0].cash, *v._books[0].accounts))


def test_checkpoint_uses_the_past_cover_envelope_and_pays_the_lower_scores():
    rule = Plan(80, mode="fixed")
    narrow, wide = Verifier(rule, 2), Verifier(rule, 2)
    for _ in range(rule.half):
        assert narrow.next_fractions == wide.next_fractions
        assert narrow.account_fractions == wide.account_fractions
        narrow.observe_bounds([(0, 0), (0, 0)])
        wide.observe_bounds([(0, 0), (0, 4)])
        assert narrow.wealths == wide.wealths == (1, 1)
    # At L=11, 40 saturated terms exceed 11L/4 but 40*(4/8)^2 do not.
    assert narrow.account_fractions[:-2] == wide.account_fractions[:-2]
    assert narrow.account_fractions[-2:] == (F(1, 2), F(1, 2))
    assert wide.account_fractions[-2:] == (F(1, 8), F(1, 2))
    for a, b in zip(narrow.next_fractions, wide.next_fractions):
        assert a - b == F(1, 32) * (F(1, 2) - F(1, 8))
    for verifier in (narrow, wide):
        committed = verifier.next_fractions
        verifier.observe_bounds([(1, 2**100), (1, 1)])
        assert verifier.wealths == tuple(1 + a for a in committed)


def test_larger_cap_and_positive_cash_are_preserved_at_an_adverse_step():
    rule = Plan(6, F(1, 100), mode="fixed")
    assert rule.cap == 4
    v = Verifier(rule)
    before = _dictionary(rule)
    expected_accounts = tuple(w * min(1 + 20*a, 4) for w, a, _ in before)
    assert v.observe([20]).evidence == 4
    cash = 4 - sum(expected_accounts)
    assert cash > 0
    assert v._books[0].accounts == expected_accounts
    assert v._books[0].cash == cash
    a = v.next_fractions[0]
    assert v.observe([-1]).evidence == 4 * (1 - a)
    assert v._books[0].cash == cash
    assert v.wealths[0] == cash + sum(
        x * (1 - b) for x, (_, b, _) in zip(expected_accounts, before)
    )


def test_joint_passage_and_individually_clipped_account_lower_bound():
    # The second coordinate alone would permit approval.
    rule = Plan(10, mode="open")
    v = Verifier(rule, 2)
    entries = _dictionary(rule)
    independent = [w for w, _, _ in entries]
    for score in (-1, 400, -1, 2, 0, -1, -1, -1, -1, -1, -1):
        previous = v.wealths
        a = v.next_fractions
        fractions = v.account_fractions
        v.observe((score, 400))
        assert v.wealths[0] == previous[0] * min(1+a[0]*score, rule.cap)
        independent = [x*min(1+b*score, rule.cap)
                       for x, b in zip(independent, fractions)]
        assert v.wealths[0] >= sum(independent)
        assert v._books[0].cash == v.wealths[0] - sum(independent)
        assert not v.state.approved
    assert v.state.labels > rule.budget
    assert v.wealths[1] >= 1/rule.alpha


def test_pair_reverse_order_credit_and_penultimate_stop():
    # With two rows left and zero raw static stake, u=.5 and v=6.
    # uv=3, v(1+u)/2=4.5. Only the calibrated reverse-order term wins.
    v = Verifier(Plan(4, F(1, 4), mode="pair", static=0))
    v.observe([20])
    v.observe([20])
    assert v.next_fractions == ()
    assert not v.observe([F(-1, 2)]).done
    assert v.observe([5]).evidence == F(9, 2)
    assert v.state.approved
    with pytest.raises(RuntimeError):
        v.observe([0])
    v = Verifier(Plan(4, F(1, 4), "pair", F(0)))
    for s in [0, 0, 3]:
        v.observe([s])
    assert v.state.approved and v.state.labels == 3


def test_pair_excludes_an_extra_ordinary_look_across_costs():
    v = Verifier(Plan(4, F(1, 2), "pair", F(3, 4)), 2)
    v.observe([4, 0])
    v.observe([4, 0])
    assert v.wealths == (16, 1)
    # An ordinary update would give (4,4), but the pair requires B*u=1*0.
    first = v.observe([-1, 4])
    assert first.evidence == 1 and not first.done
    last = v.observe([0, 0])
    assert last.done and not last.approved


@pytest.mark.parametrize("mode", ["fixed", "anytime", "pair"])
@pytest.mark.parametrize("static", [None, F(3, 4)])
def test_exact_probability_all_prefixes(mode, static):
    # Exhaust *every* path, not a random draw. E S = -1/8.
    law = ((-1, F(7, 8)), (6, F(1, 8)))
    alpha = F(1, 5)
    rule = Plan(6, alpha, mode, static)
    atoms = []
    for path in product(law, repeat=rule.budget):
        v = Verifier(rule, 2)
        for s, _ in path:
            if v.observe([s, 100]).done:
                break
        atoms.append((prod(p for _, p in path), v.state))
    assert sum(p for p, _ in atoms) == 1
    assert sum(p for p, state in atoms if state.approved) <= alpha
    for cutoff in set(state.pvalue for _, state in atoms):
        assert sum(p for p, state in atoms if state.pvalue <= cutoff) <= cutoff


def test_genuinely_unbounded_infinite_variance_null():
    # Conditional on a positive score S=256*2^j, its probability is
    # (2/3)*3^(-j), j>=0. The conditional mean is 512 and E[S²]=infinity.
    # This represents the entire countably infinite law exactly. Every
    # positive value saturates every paying account. No scale changes below
    # depend on its size, since 11L/4 >= m. The aggregate also saturates
    # whenever S>=256: when all accounts double the cash stays zero.
    # On -1 all accounts are raw and cash remains zero.
    plan = Plan(6, F(1, 20))
    assert plan.cap == 2 and 11*plan.base >= 4*plan.half
    assert F(512, 513)*(-1)+F(1, 513)*512 == 0
    mass = F(0)
    for path in product((-1, 256), repeat=6):
        v = Verifier(plan)
        for s in path:
            assert min(v.account_fractions) * 256 >= 1
            assert v._books[0].cash == 0
            if v.observe([s]).done:
                break
        if v.state.approved:
            mass += F(512, 513)**path.count(-1) * F(1, 513)**path.count(256)
    assert 0 < mass <= plan.alpha


def test_no_extra_label_and_input_validation():
    seg = ExactSegment([3], [2], 1, [1], [1], [[0]], [[0]])
    def stream():
        yield [1], 50
        yield [1], 50
        raise AssertionError("read after acceptance")
    state = verify_segment(Plan(8, F(1, 4)), seg, stream(), parts=3)
    assert state.approved and state.labels == 2
    v = Verifier(Plan(3))
    for invalid in [[(-2, 1)], [(1, -1)], [], [(0, 0), (1, 1)], [(0, 0.1)]]:
        with pytest.raises(ValueError):
            v.observe_bounds(invalid)
        assert v.state.labels == 0
    with pytest.raises(ValueError):
        Plan(3, mode="pair")
    with pytest.raises(ValueError):
        Plan(2, alpha=1)
    with pytest.raises(ValueError):
        Plan(2, static=1)
    assert not verify_segment(Plan(10), seg, [([1], 1)]).done


def test_ambiguous_containers_are_rejected_without_altering_the_history():
    v = Verifier(Plan(80), 2)
    reference = Verifier(Plan(80), 2)
    for verifier in (v, reference):
        verifier.observe(iter(["0", "0"]))
    snapshot = v.state, v.wealths, v.next_fractions, tuple(v._history)
    for scores in ("10", b"10", bytearray(b"10"), memoryview(b"10"),
                   {0, 1}, frozenset({0, 1}), {1: 0, 2: 0}, 1):
        with pytest.raises(ValueError):
            v.observe(scores)
    for bounds in (["11", "00"], [b"11", (0, 1)], [{0, 1}, (0, 1)],
                   [{0: 1, 1: 0}, (0, 1)], [(0, 1), 2], {(0, 1), (0, 2)},
                   {(0, 1): 0, (0, 2): 1}, [(0, 1), (0, 2, 3)]):
        with pytest.raises(ValueError):
            v.observe_bounds(bounds)
    assert (v.state, v.wealths, v.next_fractions, tuple(v._history)) == snapshot
    assert v.observe_bounds(iter([iter(["1", "1"]), (2, 2)])) == reference.observe([1, 2])
    assert v.wealths == reference.wealths
    seg = ExactSegment([1], [0], 1, [0], [1], [[0]], [[0]])
    for rows in ({((1,), 0)}, {((1,), 0): 1}, [{(1,): 0, 0: 1}]):
        with pytest.raises(ValueError):
            verify_segment(Plan(2), seg, rows)


def test_constant_zero_boundary_path_preserves_unit_wealth():
    v = Verifier(Plan(8, mode="pair"))
    for _ in range(8):
        assert v.observe([0]).evidence == 1
    assert v.state.done and not v.state.approved


def test_baseline_identities():
    x = [1, 2, 9, 10, 20]
    assert triple_location(x) == F(sum(median(z) for z in combinations(x, 3)), 10)
    assert triple_jackknife([0, 0, 0, 0]) == 0
    assert direct_plan(3840, b9_proxy(".5")).static == F(19, 20)
    assert direct_plan(3840, b9_proxy(".003")).static < F(133, 10000)
