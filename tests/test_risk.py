"""Deterministic identities for shared costs and a locked score domain."""
import numpy as np
import pytest

from strategic_rc.risk import (
    FiniteRisk,
    SegmentRisk,
    paired_loss,
    strategic_prediction,
    worst_ball_risk,
    worst_segment_risk,
)


def test_batch_loss_includes_reference_variance_and_residual_shift():
    X = [[2, -1], [3, -2]]
    y = np.array([5, -18])
    b, b0 = [2, -1], [1, 1]
    cost = np.diag([1, 0])
    candidate = strategic_prediction(X, b, cost)
    baseline = strategic_prediction(X, b0, cost)
    direct = (candidate - y) ** 2 - 1.5 * (baseline - y) ** 2
    np.testing.assert_allclose(direct, [2.5, 300.0])
    np.testing.assert_allclose(paired_loss(X, y, b, b0, 0.5, cost), direct)


def test_box_extremum_and_completed_square_agree_for_all_costs():
    costs = [np.diag([1, 0]), np.diag([0, 2])]
    model = FiniteRisk([2, -1], [1, 1], 0.5, [-1, -2], [3, 1], costs)
    # Difference x1-2*x2 has range [-3,7]. Cost adds either 3 or 0.
    assert model.U == 3 * 10**2
    scores = model.scores([2, -1], 5)
    np.testing.assert_allclose(scores, [-2.5 / 300, 2 / 300])
    u, v = model.coordinates([2, -1], 5)
    np.testing.assert_allclose(u**2 - v**2, scores)
    assert model.scores([3, -2], -18)[0] == -1
    with pytest.raises(ValueError):
        model.score([2, -1], 5)


def test_input_mutation_does_not_change_locked_predictions_or_scale():
    b = np.array([1.0])
    cost = np.array([[0.0]])
    model = FiniteRisk(b, [0], 1, [0], [1], cost)
    b[0] = 9
    cost[0, 0] = 9
    assert model.U == 2
    assert model.score([1], 0) == -0.5
    assert model.score([1], 1e100) > 1e199
    with pytest.raises(ValueError):
        model.candidate[0] = 2
    with pytest.raises(ValueError):
        model.score([1.01], 0)
    with pytest.raises(ValueError):
        model.score([1], np.nan)


def test_identical_predictions_have_nonnegative_normalized_score():
    model = FiniteRisk([1], [1], 0.25, [-1], [2], [[1]])
    assert model.U == 1
    assert model.score([1], 4) == 1
    assert model.score([1], 2) == 0


def test_continuous_curve_can_have_adverse_interior_despite_safe_endpoints():
    start = np.zeros((2, 2))
    end = np.diag([0.0, 4.0])
    model = SegmentRisk([2, 1], [1, 1], 1, [1, 0], [1, 0], start, end)
    x, y = [1, 0], 2
    # d=1 and r=4t-1. Hence S=8(t-1/2)^2-1 on the entire segment.
    assert model.U == 2
    np.testing.assert_allclose(model.score_coefficients(x, y), [1, -8, 8])
    assert model.score(x, y, 0) == model.score(x, y, 1) == 1
    assert model.minimum_score(x, y) == -1
    np.testing.assert_allclose(
        model.interval_scores(x, y, [0, 0.25, 0.75, 1]), [-0.5, -1, -0.5]
    )
    for t in (0, 0.25, 0.5, 1):
        raw = paired_loss(x, y, [2, 1], [1, 1], 1, start + t * (end - start))
        assert model.score(x, y, t) == -raw / model.U
    for edges in ([0, 0.5], [0, 0.5, 0.5, 1], [0, 1, 0]):
        with pytest.raises(ValueError):
            model.interval_scores(x, y, edges)
    with pytest.raises(ValueError):
        model.score(x, y, -1)


def test_concave_curve_and_constant_curve():
    concave = SegmentRisk([1], [0], 1, [0], [0], [[0]], [[1]])
    assert concave.minimum_score([0], 0.5) == 0.125
    fixed = SegmentRisk([1], [0], 1, [0], [0], [[1]], [[1]])
    assert fixed.minimum_score([0], 0.5) == fixed.score([0], 0.5, 0.6)


def test_common_cost_maximizes_the_mean_and_not_each_rows_loss():
    X, y = [[0], [0]], [-1, 3]
    # Rowwise maximization would give 9. A common shift in [0,2] gives 5.
    assert worst_segment_risk(X, y, [1], [[0]], [[2]]) == 5
    assert worst_ball_risk(X, y, [1], [[1]], 1) == 5
    assert worst_ball_risk(X, y, [0], [[1]], 1) == 5
    with pytest.raises(ValueError):
        worst_ball_risk(X, y, [1], [[1]], 1.01)


@pytest.mark.parametrize("cost", [[], [[-1]], [[np.inf]], [[1, 0]], [[[1]], [[-2]]]])
def test_cost_set_checks(cost):
    with pytest.raises(ValueError):
        FiniteRisk([1], [0], 1, [0], [1], cost)


def test_shape_and_domain_guards():
    with pytest.raises(ValueError):
        paired_loss([[1], [2]], [[1], [2]], [1], [0], 1, [[0]])
    with pytest.raises(ValueError):
        strategic_prediction([0, 0], [1, 0], [[1, 2], [0, 1]])
    with pytest.raises(ValueError):
        FiniteRisk([1], [0], 0, [0], [1], [[1]])
    with pytest.raises(ValueError):
        FiniteRisk([1], [0], 1, [2], [1], [[1]])
