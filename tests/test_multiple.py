"""Boundary cases and exact joint laws for the locked family protocols."""

from fractions import Fraction as F
from itertools import product

import pytest

from strategic_rc.multiple_test import bonferroni, fallback, fixed_sequence, holm


ALPHA = F(1, 4)


def test_ambiguous_family_order_is_rejected():
    with pytest.raises(ValueError):
        fixed_sequence({0: 1, 1: 0}, ALPHA)
    with pytest.raises(ValueError):
        fallback([0, 0], ALPHA, {1, 0}, [(0, 1), (0, 0)])
    with pytest.raises(ValueError):
        fallback([0, 0], ALPHA, [1, 0], [bytes([0, 1]), (0, 0)])

WEIGHTS = (F(1, 2), F(1, 4), F(1, 4))
GRAPH = ((0, F(1, 2), F(1, 2)), (0, 0, 1), (0, 0, 0))


def _graph(p, alpha):
    return fallback(p, alpha, WEIGHTS, GRAPH)


def test_boundary_equality_and_locked_order():
    p = [F(1, 4), 1, F(1, 16), F(1, 12)]
    assert fixed_sequence(iter(p), ALPHA) == (0,)
    assert bonferroni(iter(p), ALPHA) == (2,)
    assert holm(iter(p), ALPHA) == (2, 3)
    # A failed step blocks any later larger cutoff.
    assert holm([F(1, 8), F(1, 8), F(1, 8)], ALPHA) == ()
    assert holm([F(1, 4), 0, F(1, 8)], ALPHA) == (0, 1, 2)


def test_only_rejections_forward_level_and_failed_nodes_do_not_block_others():
    assert _graph([F(1, 8), F(1, 8), F(1, 4)], ALPHA) == (0, 1, 2)
    assert _graph([1, F(1, 8), F(1, 8)], ALPHA) == ()
    assert _graph([1, F(1, 16), F(1, 8)], ALPHA) == (1, 2)
    assert _graph([0, 1, F(1, 8)], ALPHA) == (0, 2)
    assert _graph([0, 1, F(1, 8) + F(1, 10**30)], ALPHA) == (0,)
    assert fallback([0, 0], ALPHA, [0, 0], [[0, 1], [0, 0]]) == ()


def test_unallocated_mass_expires_and_chain_reproduces_fixed_sequence():
    assert fallback([0, F(1, 8)], ALPHA, [F(1, 2), 0],
                    [[0, F(1, 2)], [0, 0]]) == (0,)
    chain = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]
    for p in product((0, ALPHA, 1), repeat=3):
        assert fallback(p, ALPHA, [1, 0, 0], chain) == fixed_sequence(p, ALPHA)


@pytest.mark.parametrize("rule", [fixed_sequence, bonferroni, holm, _graph])
def test_exact_fwer_with_shared_discrete_randomness_and_three_looks(rule):
    # These 24 equiprobable atoms exhaust the joint law. Each true-null
    # running minimum is a permutation of 1/24,...,1. False nulls can have
    # p = 0. The reveal times are shared, dependent functions of the atom.
    for truth in product((False, True), repeat=3):
        errors = 0
        for atom in range(24):
            ranks = (atom + 1, 24 - atom, 1 + (7 * atom + 1) % 24)
            ever = set()
            for t in range(3):
                p = [F(ranks[i], 24) if truth[i] else 0 for i in range(3)]
                for i in range(3):
                    if t < (i + atom) % 3:
                        p[i] = 1
                ever.update(rule(p, ALPHA))
            errors += any(truth[i] for i in ever)
        assert F(errors, 24) <= ALPHA


@pytest.mark.parametrize("rule", [fixed_sequence, bonferroni, holm, _graph])
def test_validate_complete_inputs_and_reject_implicit_floats(rule):
    for bad in (True, 0.5, "1/2", float("nan")):
        with pytest.raises(TypeError):
            rule([1, 1, bad], ALPHA)
        with pytest.raises(TypeError):
            rule([1, 1, 1], bad)
    for bad in (0, 1, -1, F(3, 2)):
        with pytest.raises(ValueError):
            rule([1, 1, 1], bad)
    with pytest.raises(ValueError):
        rule([], ALPHA)
    with pytest.raises(ValueError):
        rule([1, 1, -1], ALPHA)


def test_invalid_graph_is_rejected_even_if_no_node_would_pass():
    for weights, transfers in (
        ([1], [[0, 1], [0, 0]]),
        ([1, 1], [[0, 1], [0, 0]]),
        ([-1, 1], [[0, 1], [0, 0]]),
        ([1, 0], [[0, 1]]),
        ([1, 0], [[0, 1], [0]]),
        ([1, 0], [[1, 0], [0, 0]]),
        ([1, 0], [[0, 1], [1, 0]]),
        ([1, 0], [[0, -1], [0, 0]]),
    ):
        with pytest.raises(ValueError):
            fallback([1, 1], ALPHA, weights, transfers)
    with pytest.raises(ValueError):
        fallback([1, 1, 1], ALPHA, WEIGHTS, [[0, 1, 1], *GRAPH[1:]])
    with pytest.raises(TypeError):
        fallback([1], ALPHA, [1.0], [[0]])
    with pytest.raises(TypeError):
        fallback([1], ALPHA, [1], [[0.0]])
