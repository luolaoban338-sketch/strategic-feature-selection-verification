"""Deterministic linear algebra checks for the proposal stage."""

from dataclasses import FrozenInstanceError
from itertools import combinations

import numpy as np
import pytest

from strategic_rc.search import RidgePath


def test_known_diagonal_system_and_input_copy():
    X = np.diag([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    path = RidgePath(X, y)
    X.fill(0)
    y.fill(0)
    # The diagonal normal equations are (x_j^2 + 3*penalty) b_j = x_j*y_j.
    expected = [1.0, 0.0, 1.5]
    for solve in (path.direct, path.schur):
        np.testing.assert_allclose(solve([2, 0], 1), expected, atol=1e-13)
        np.testing.assert_array_equal(solve([], 1), np.zeros(3))
    got = path.schur(range(3), 1)
    got[:] = -10
    np.testing.assert_allclose(path.schur(range(3), 1), [1, 10 / 7, 1.5])


@pytest.mark.parametrize("d", [1, 3, 5])
def test_schur_equals_independent_augmented_solve(d):
    # The four-row design includes repeated columns, a zero column and d > n.
    X = np.array([[1, -2, 1, 0, 3], [0, 1, 0, 0, -1],
                  [2, 0, 2, 0, 4], [1, 1, 1, 0, -2]], dtype=float)[:, :d]
    y = np.array([-2.5, 1.5, 1.0, 0.0])
    path = RidgePath(X, y)
    for penalty in (0.05, 1.0, 3.5):
        for k in range(d + 1):
            for cols in combinations(range(d), k):
                candidate = path.schur(cols, penalty)
                np.testing.assert_allclose(candidate, path.direct(cols, penalty),
                                           rtol=1e-10, atol=1e-12)
                gradient = X.T @ (X @ candidate - y) / len(y) + penalty * candidate
                np.testing.assert_allclose(gradient[list(cols)], 0, atol=1e-11)
                assert all(candidate[j] == 0 for j in range(d) if j not in cols)


def test_zero_penalty_uses_minimum_norm_and_no_hidden_jitter():
    path = RidgePath([[1, 1], [2, 2]], [2, 4])
    np.testing.assert_allclose(path.direct([0, 1], 0), [1, 1])
    with pytest.raises(ValueError):
        path.schur([0, 1], 0)


def test_guarded_boundary_constraint_and_order_independence():
    path = RidgePath(np.eye(3), [1, 1, 1])
    options = [(2, 1), (2, 0), (1, 0)]

    def objective(beta):
        return float(beta @ beta)

    def constraint(beta):
        # With penalty 1, the selected entries are 1/4. Require column 2.
        return 0.25 - beta[2] - 1e-14

    expected = path.select(options, [1.0, 0.5], objective, constraint=constraint,
                           tie_tol=1e-12)
    screened = path.select(reversed(options), iter([0.5, 1.0]), objective,
                           constraint=constraint, screen_tol=1e-12, tie_tol=1e-12)
    assert screened == expected
    assert expected.subset == (0, 2) and expected.penalty == 1
    assert expected.score == pytest.approx(0.125)
    np.testing.assert_allclose(expected.coefficients, (0.25, 0, 0.25), atol=1e-13)
    with pytest.raises(FrozenInstanceError):
        expected.penalty = 0.0


def test_guard_recomputes_survivors_and_rejects_detectable_error(monkeypatch):
    path = RidgePath(np.eye(3), [1, 1, 1])
    monkeypatch.setattr(path, "schur", lambda keep, penalty: np.ones(3))
    with pytest.raises(ArithmeticError, match="guard"):
        path.select([(1, 2)], [1.0], np.sum, screen_tol=1e-6)
    # Default mode is independent of the fast implementation.
    assert path.select([(1, 2)], [1.0], np.sum).score == pytest.approx(0.5)


def test_tie_tolerance_is_measured_from_global_minimum():
    path = RidgePath(np.eye(3), [1, 1, 1])
    objective = lambda b: (2, 1, 0)[np.argmax(b)]
    for subsets in ([(0,), (1,), (2,)], [(2,), (0,), (1,)]):
        winner = path.select(subsets, [1], objective, tie_tol=1.01)
        assert winner.subset == (1,)
        assert winner.score == 1


def test_greedy_and_swap_neighborhoods():
    path = RidgePath(np.eye(4), [1, 4, 2, 3])
    winner = path.forward(2, iter([0.25, 0.5]), lambda b: -b.sum())
    assert winner.subset == (1, 3)
    assert winner.penalty == 0.25
    assert path.forward(2, [1], lambda b: -b.sum(), initial=[0]).subset == (0, 1)
    assert path.forward(0, [1], np.sum).subset == ()
    neighborhood = list(path.neighbors([1, 2]))
    assert neighborhood == [(1, 2), (0, 2), (2, 3), (0, 1), (1, 3)]
    assert path.select(iter(neighborhood), [0.25], lambda b: -b.sum()) == winner


@pytest.mark.parametrize("keep", [[1, 1], [2], [-1], [1.0], [True], [np.bool_(False)]])
def test_reject_bad_indices(keep):
    path = RidgePath(np.eye(2), [1, 2])
    with pytest.raises(ValueError):
        path.direct(keep, 1.0)


def test_reject_invalid_inputs_before_selection():
    for X, y in ((np.eye(2), [1]), ([[0]], [np.inf]), ([[1j]], [1]),
                 ([[np.nan]], [1]), (np.empty((0, 2)), [])):
        with pytest.raises(ValueError):
            RidgePath(X, y)
    path = RidgePath(np.eye(2), [1, 2])
    for bad in (-1, np.nan, np.inf, True, 1 + 2j):
        with pytest.raises(ValueError):
            path.direct([0], bad)
    with pytest.raises(ValueError):
        path.select([[1]], [], np.sum)
    with pytest.raises(ValueError):
        path.select([[1]], [1], lambda b: np.nan)
    with pytest.raises(ValueError, match="no feasible"):
        path.select([[0], [1]], [1], np.sum, constraint=lambda b: 1)
    with pytest.raises(ValueError):
        path.forward(3, [1], np.sum)


@pytest.mark.parametrize("n", [7, 24])
def test_batched_grid_matches_augmented_svd_on_full_search(n):
    # Duplicate and zero columns exercise singular zero-penalty supports.
    t = np.arange(n, dtype=float)
    x = np.cos(np.outer(t, np.arange(10)))
    x[:, 2] = x[:, 3]
    x[:, 4] = 0
    path = RidgePath(x, np.sin(t))
    subsets = sorted((0, 1) + cols for size in range(1, 9)
                     for cols in combinations(range(2, 10), size))
    penalties = (0., .02, .1, .25, .5, 1., 2.)
    actual = path.grid(subsets, penalties)
    expected = [path.direct(cols, p) for cols in subsets for p in penalties]
    assert actual.shape == (255*7, 10)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
