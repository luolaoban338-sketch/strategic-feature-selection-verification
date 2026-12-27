from fractions import Fraction as F
from itertools import product
from math import prod
import pytest

from strategic_rc.composite import CompositeRaw, verify_composite
from strategic_rc.history import Design


def test_original_capital_weighting_and_cash():
    design = Design(9, 3, "0.01", "0.2", c="0.75")
    book = CompositeRaw(design, 1, depth=2, weights=("0.5", "0.3", "0.2"))
    balances = [F(1, 2), F(3, 10), F(1, 10), F(1, 20), F(1, 20)]
    v = F(1)
    for i, z in enumerate([1, -3, 0, -2, 1, 0, -1, -1, 1]):
        rates = [F(3, 4) if i >= 3 else F(0), F(1, 4), F(3, 8), F(3, 16), F(0)]
        a = sum(r * w for r, w in zip(rates, balances)) / v
        assert book.next_stake == (a, a)
        balances = [w * (1 - r * z) for w, r in zip(balances, rates)]
        v *= 1 - a * z
        assert book.observe(z).wealth == (v, v)
        assert v == sum(balances)
        assert book.holdings == tuple((x, x) for x in balances)


def test_immediate_single_charge_and_first_passage():
    def stream():
        yield -1000
        raise AssertionError("read after passage")

    design = Design(10, 7, "0.1", "0.1")
    assert verify_composite(design, 1, stream()).first_hit == 1


def test_exact_centered_null_tree():
    design = Design(5, 2, "0.3", "0.1")
    atoms = [(-4, F(1, 5)), (1, F(4, 5))]
    hit = sum(
        prod(p for _, p in row)
        for row in product(atoms, repeat=5)
        if verify_composite(design, 1, (z for z, _ in row)).approved
    )
    assert 0 < hit <= design.alpha


def test_nested_bounds_at_small_and_large_precision():
    path = [1, -1, -2, -3, 1, 0] * 7
    books = [
        CompositeRaw(Design(len(path), 9, "0.2", "0.3", digits=d), 1, depth=4)
        for d in (1, 80)
    ]
    for z in path:
        x, y = books
        assert (
            0
            <= x.next_stake[0]
            <= y.next_stake[0]
            <= y.next_stake[1]
            <= x.next_stake[1]
            <= F(1, 2)
        )
        low, h = (b.observe(z) for b in books)
        assert low.wealth[0] <= h.wealth[0] <= h.wealth[1] <= low.wealth[1]
        if h.done or low.done:
            break


def test_invalid_inputs_are_terminal():
    d = Design(10, 7, "0.1", "0.1")
    with pytest.raises(ValueError):
        CompositeRaw(d, 1, weights=(1, 1, 1))
    b = CompositeRaw(d, 1)
    with pytest.raises(ValueError):
        b.observe(2)
    with pytest.raises(RuntimeError):
        b.observe(-5)
