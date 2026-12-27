"""Cross-checks at the interface between the proposal, costs and family."""

from fractions import Fraction as F
from itertools import product

import pytest

from strategic_rc.family import FamilyVerifier, verify_family
from strategic_rc.history import Design
from strategic_rc.sequential import Account

LOCK = dict(
    baseline=(0,), candidates=((-1,), (1,)), epsilon=1, lower=(1,), upper=(1,), costs=(((0,),),)
)


@pytest.mark.parametrize("rule, expected", [("fixed_sequence", ()), ("holm", (1,))])
def test_pilot_and_predecessors(rule, expected):
    d = Design(4, 1, "0.25", "0.2")
    stream = FamilyVerifier(d, procedure=rule, **LOCK)
    assert stream.local_design.alpha == (F(1, 4) if rule == "fixed_sequence" else F(1, 8))
    assert stream.local_design.beta == F(1, 10)
    assert stream.bounds == (2, 2)
    assert stream.next_stakes == (((0, 0),),) * 2
    for i in range(4):
        state = stream.observe(iter([1]), 2)
        assert state.labels == i + 1
        assert state.pvalues == (1, F(1, 2**i))
    assert state.approved == expected and state.done and not state.unresolved
    assert not stream.next_stakes
    with pytest.raises(RuntimeError):
        stream.observe([1], 2)


@pytest.mark.parametrize("rule", ["holm", "fixed_sequence"])
def test_exact_familywise_null_mass_on_shared_stream(rule):
    # Both true nulls. At +/-1 the two scores are opposite and centered.
    d = Design(6, 1, "0.5", "0.2")
    hits = 0
    for path in product((-1, 1), repeat=d.n):
        s = verify_family(d, (([1], y) for y in path), procedure=rule, **LOCK)
        hits += int(bool(s.approved))
    assert 0 < F(hits, 2**d.n) <= d.alpha


def test_shared_cost_and_unscaled_score_against_direct_predictions():
    d = Design(15, 3, "0.01", "0.2", c="0.75")
    params = dict(
        baseline=[1],
        candidates=[[2]],
        epsilon="0.5",
        lower=[-1],
        upper=[1],
        costs=[[[0]], [[1]], [[2]]],
    )
    rows = [(F(i - 7, 7), i * i - 10) for i in range(15)]
    f = FamilyVerifier(d, **params)
    assert f.bounds == (147,)
    for x, y in rows:
        state = f.observe([x], y)
        if state.done:
            break
    expected = []
    for g in range(3):
        z = [(2 * x + 4 * g - y) ** 2 - F(3, 2) * (x + g - y) ** 2 for x, y in rows]
        # Use the actual horizon consumed by the family, including earlier hits.
        a = Account(f.local_design, 147, stop_on_hit=False)
        for score in z[: state.labels]:
            a.observe(score)
        expected.append(a.state.pvalue)
    assert state.local_pvalues == (tuple(expected),)
    assert state.pvalues == (max(expected),)


def test_no_zero_cost_fallback_inflation():
    lock = dict(
        baseline=[0], candidates=[[1]], epsilon=1, lower=[0], upper=[0], costs=[[[0]], [["0.01"]]]
    )
    f = FamilyVerifier(Design(4, 1, "0.25", "0.2"), **lock)
    assert f.bounds == (F(1, 5000),)
    f.observe([0], 0)
    assert f.next_stakes == (((2500, 2500),) * 2,)


def test_ambiguity_does_not_unlock_a_successor():
    alpha = F(10001, 20000)
    lock = dict(
        baseline=[0],
        candidates=[[0], [0]],
        epsilon=1,
        lower=[0],
        upper=[0],
        costs=[[[0]]],
        procedure="fixed_sequence",
    )
    d = Design(2, 1, alpha, "0.2", digits=1)
    s = verify_family(d, [([0], 0), ([0], "1.4142")], **lock)
    assert s.done and s.unresolved == (0, 1) and not s.approved
    assert s.pvalue_lower[0] <= alpha < s.pvalues[0]


def test_input_snapshot_and_no_future_read():
    lock = dict(LOCK, candidates=[[1]])
    d = Design(6, 1, "0.5", "0.2")

    def data():
        lock["candidates"][0][0] = -1
        yield [1], 2
        yield [1], 2
        raise AssertionError("read after all approvals")

    assert verify_family(d, data(), **lock).approved == (0,)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(costs=[]),
        dict(candidates=[]),
        dict(costs=[[[-1]]]),
        dict(candidates={(1,)}),
        dict(procedure="select_best"),
    ],
)
def test_invalid_family(invalid):
    with pytest.raises(ValueError):
        FamilyVerifier(Design(9, 1, "0.5", "0.2"), **(LOCK | invalid))


def test_replacing_an_invalid_row_is_forbidden():
    f = FamilyVerifier(Design(9, 1, "0.5", "0.2"), **LOCK)
    with pytest.raises(ValueError):
        f.observe([2], 0)
    with pytest.raises(RuntimeError):
        f.observe([1], 2)
