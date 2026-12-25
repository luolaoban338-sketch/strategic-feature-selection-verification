"""Proposed scoring extension for Kaur et al., independent of their source tree.

No data access, feature search, fitting, or file writes. Running the module only
checks arithmetic on fixed constants. Requires NumPy. G denotes inverse cost.
For each row of the returned score vector use the same beta, support, intercept
and alpha. Never use a test set to select the policy.
"""
from __future__ import annotations
import numpy as np


def _square_matrix(A, d, *, pd):
    A = np.asarray(A, dtype=float)
    if A.shape != (d, d) or not np.isfinite(A).all() or not np.allclose(A, A.T):
        raise ValueError("Expected a finite symmetric d by d matrix.")
    A = (A + A.T) / 2
    if pd:
        np.linalg.cholesky(A)
    elif np.linalg.eigvalsh(A)[0] < -1e-10:
        raise ValueError("Covariance must be positive semidefinite.")
    return A


def _vec(x):
    v = np.asarray(x, dtype=float)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected a finite nonempty vector.")
    return v


def inverse_cost_scenarios(G0, u, v, delta):
    """Return nominal G0 and two directional stress scenarios.

    Fix u and v independently of validation and test outcomes. Normalize both.
    For delta > 0 require non-collinear directions so neither shock dominates
    the other in every direction. delta is a design choice, not measured data.
    """
    u, v = _vec(u), _vec(v)
    if len(u) != len(v) or not np.isfinite(delta) or delta < 0:
        raise ValueError("Invalid directions or stress size.")
    if np.linalg.matrix_rank(np.stack((u, v))) != 2:
        raise ValueError("Use two linearly independent directions.")
    G0 = _square_matrix(G0, len(u), pd=True)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    return np.stack([G0, G0 + delta * np.outer(u, u), G0 + delta * np.outer(v, v)])


def _shifts(beta, Gs, alpha):
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Expected a finite nonnegative response scale.")
    Gs = [_square_matrix(G, len(beta), pd=True) for G in Gs]
    if not Gs:
        raise ValueError("Provide at least one scenario.")
    return np.array([alpha * (beta @ G @ beta) for G in Gs])


def plugin_risks(beta, theta, Sigma, sigma2, Gs, alpha=1.0):
    """Centered, zero-intercept plug-in benchmark. Analog of Figure 4 mse().

    Pass a full-length beta padded with zeros outside the selected support.
    Sigma, theta and sigma2 describe one common reference population.
    """
    beta, theta = _vec(beta), _vec(theta)
    if len(beta) != len(theta) or not np.isfinite(sigma2) or sigma2 < 0:
        raise ValueError("Incompatible signal or noise variance.")
    Sigma = _square_matrix(Sigma, len(beta), pd=False)
    diff = beta - theta
    return float(diff @ Sigma @ diff + sigma2) + _shifts(beta, Gs, alpha)**2


def heldout_risks(beta, intercept, X, y, Gs, alpha=1.0):
    """Finite-sample score for a fixed predictor in the raw feature units.

    X and y are paired baseline observations from a validation OR test pool.
    y remains fixed under response. Keep the empirical mean residual term.
    Intercept is fixed by fitting, never corrected from the evaluation pool.
    """
    beta, y = _vec(beta), _vec(y)
    X = np.asarray(X, dtype=float)
    if X.shape != (len(y), len(beta)) or not np.isfinite(X).all() or not np.isfinite(intercept):
        raise ValueError("Invalid design, response, or intercept.")
    residual = X @ beta + intercept - y
    shifts = _shifts(beta, Gs, alpha)
    return np.mean((residual[:, None] + shifts[None, :])**2, axis=0)


def _check():
    # Fixed arithmetic examples only. These are not results on a benchmark.
    Gs = inverse_cost_scenarios(np.eye(2), [1, 0], [0, 1], 1.)
    a = plugin_risks([1., 0], [1., 0], np.eye(2), 0., Gs)
    np.testing.assert_allclose(a, [1., 4., 1.])
    np.testing.assert_allclose(plugin_risks([1., 0], [1., 0], np.eye(2), 0., Gs, 0.), 0.)
    Gsame = inverse_cost_scenarios(np.eye(2), [1, 0], [0, 1], 0.)
    np.testing.assert_allclose(plugin_risks([1., 0], [1., 0], np.eye(2), 0., Gsame), 1.)
    # Constant residual of +1 gives (1 + shift)^2, not 1 + shift^2.
    b = heldout_risks([1., 0], 1., [[0., 0.]], [0.], Gs)
    np.testing.assert_allclose(b, [4., 9., 4.])
    # One policy evaluated at a mixture never exceeds the worse endpoint.
    mid = (Gs[1] + Gs[2]) / 2
    z = heldout_risks([1., 0], 1., [[0., 0.]], [0.], [mid])
    assert z[0] <= b.max()
    print("Five arithmetic checks passed. No fitting or benchmark execution.")


if __name__ == "__main__":
    _check()
