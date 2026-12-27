"""Strategic square loss with a single shared inverse cost matrix G.

All features here participate in the linear score. An intercept can be included
as a constant column with zero cost row and column. The box is a precommitted
domain of legal features, never an empirical range of the verification rows.

The extrema below are analytic in real arithmetic. NumPy evaluates them in
binary64 without directed rounding. Use these routines for screening and
algebraic cross-checks, not as rigorous numerical certificates at a boundary.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import frexp, sqrt

import numpy as np


def _array(value, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numeric data")
    a = raw.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _scalar(value, name):
    a = _array(value, name)
    if a.ndim:
        raise ValueError(f"{name} must be a scalar")
    return float(a)


def _vector(value, name, d=None):
    a = _array(value, name)
    if a.ndim != 1 or a.size == 0 or (d is not None and a.size != d):
        raise ValueError(f"invalid vector length for {name}")
    return a


def _frozen(a):
    """Own an immutable snapshot, including when the caller revises an array."""
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(a.shape)


def _positive_eps(epsilon):
    eps = _scalar(epsilon, "epsilon")
    if eps <= 0:
        raise ValueError("the completed-square bound requires epsilon > 0")
    return eps


def _matrix(value, d, radius=0.0):
    cost = _array(value, "cost")
    if cost.shape != (d, d) or not np.array_equal(cost, cost.T):
        raise ValueError("expected a symmetric d by d cost matrix")
    # Fail closed on a negative eigenvalue. Singular matrices near the
    # numerical boundary can require exact verification by a separate method.
    smallest = np.linalg.eigvalsh(cost)[0]
    if not np.isfinite(smallest) or smallest < radius:
        raise ValueError("the entire specified cost set must be PSD")
    return cost


def _design(X, d):
    X = _array(X, "X")
    if X.ndim not in (1, 2) or not X.size or X.shape[-1] != d:
        raise ValueError("expected one d-vector or a nonempty n by d design")
    return X


def _observations(X, y, d):
    X = _design(X, d)
    y = _array(y, "y")
    if X.shape[:-1] != y.shape:
        raise ValueError("each feature vector needs exactly one scalar outcome")
    return X, y


def _finite(value):
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite strategic arithmetic, check scaling")
    return value


def strategic_prediction(X, b, cost):
    """Return X b + b' G b for one row or a batch."""
    b = _vector(b, "b")
    G = _matrix(cost, b.size)
    return _finite(_design(X, b.size) @ b + b @ G @ b)


def paired_loss(X, y, candidate, baseline, epsilon, cost):
    """Candidate squared error minus (1+epsilon) times reference squared error."""
    b = _vector(candidate, "candidate")
    b0 = _vector(baseline, "baseline", b.size)
    eps = _positive_eps(epsilon)
    X, y = _observations(X, y, b.size)
    G = _matrix(cost, b.size)
    p0 = b0 @ G @ b0
    r = X @ b0 + p0 - y
    d = X @ (b - b0) + (b @ G @ b - p0)
    return _finite(d * d + (2 * d - eps * r) * r)


def _worst_mse(X, y, b, p, q):
    X, y = _observations(X, y, b.size)
    residual = X @ b - y
    # Maximize the mean of the squared residual over a common shift.
    # Maximizing each row before averaging would change the estimand.
    ends = np.array([np.mean((residual + shift) ** 2) for shift in (p, q)])
    return float(_finite(ends).max())


def worst_segment_risk(X, y, b, start, end):
    """Worst empirical MSE for G(t)=(1-t)start+t end, 0 <= t <= 1."""
    b = _vector(b, "b")
    p, q = (b @ _matrix(G, b.size) @ b for G in (start, end))
    return _worst_mse(X, y, b, p, q)


def worst_ball_risk(X, y, b, center, radius):
    """Worst empirical MSE for a full symmetric spectral or Frobenius ball.

    Both support values are attained by rank-one shifts parallel to b.
    A ball crossing the PSD boundary needs a constrained support calculation
    and is deliberately rejected here.
    """
    b = _vector(b, "b")
    radius = _scalar(radius, "radius")
    if radius < 0:
        raise ValueError("negative cost radius")
    center = _matrix(center, b.size, radius)
    p = b @ center @ b
    delta = radius * (b @ b)
    return _worst_mse(X, y, b, p - delta, p + delta)


def _scores(values):
    """Fail on substantial range violations, allowing tiny rounding at -1."""
    if np.any(_finite(values) < -1 - 32 * np.finfo(float).eps):
        raise FloatingPointError("normalized score outside its legal range")
    return np.maximum(-1.0, values)


def _rescale(values, numerator, divisor, second_divisor=1.0):
    """Evaluate values * numerator / divisor / second_divisor by exponents.

    The three scalar factors are finite and positive. Forming their product
    or ratio first can overflow or underflow even for unit coordinates.
    """
    x, ex = np.frexp(values)
    a, ea = frexp(numerator)
    b, eb = frexp(divisor)
    c, ec = frexp(second_divisor)
    return np.ldexp(x * a / b / c, ex + (ea - eb - ec))


@dataclass(frozen=True, eq=False)
class FiniteRisk:
    """Lock a predictor pair, legal feature box and one or more fixed costs.

    Accept G of shape (d,d) or (m,d,d). Use the same U at every cost and
    for every row. Cost position is fixed by the supplied order.
    """

    candidate: np.ndarray
    baseline: np.ndarray
    epsilon: float
    lower: np.ndarray
    upper: np.ndarray
    costs: np.ndarray
    U: float = field(init=False)
    _p0: np.ndarray = field(init=False, repr=False)
    _dp: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        b = _vector(self.candidate, "candidate")
        b0 = _vector(self.baseline, "baseline", b.size)
        eps = _positive_eps(self.epsilon)
        lo = _vector(self.lower, "lower", b.size)
        hi = _vector(self.upper, "upper", b.size)
        if np.any(lo > hi):
            raise ValueError("empty feature box")
        costs = _array(self.costs, "costs")
        if costs.ndim == 2:
            costs = costs[None, ...]
        if costs.ndim != 3 or costs.shape[0] == 0:
            raise ValueError("supply at least one inverse cost matrix")
        for matrix in costs:
            _matrix(matrix, b.size)
        p0 = _finite((costs @ b0) @ b0)
        dp = _finite((costs @ b) @ b - p0)
        # The signed difference is affine in x and G. The same bound also
        # covers their convex hull without separating candidate and baseline.
        diff = b - b0
        left = np.minimum(lo * diff, hi * diff).sum() + dp.min()
        right = np.maximum(lo * diff, hi * diff).sum() + dp.max()
        bound = np.abs(_finite(np.array([left, right]))).max()
        if eps < np.finfo(float).tiny:
            # 1/eps may overflow although the normalized scale is finite.
            ratio = bound / sqrt(eps)
            scale = _finite(bound * bound + ratio * ratio)
        else:
            scale = _finite((1 + eps) / eps * bound * bound)
        if bound > 0 and scale == 0:
            raise FloatingPointError("underflow in loss normalization")
        # If every legal prediction difference is zero, any positive U works.
        object.__setattr__(self, "U", float(scale) if bound else 1.0)
        object.__setattr__(self, "epsilon", eps)
        for name, a in (("candidate", b), ("baseline", b0), ("lower", lo),
                        ("upper", hi), ("costs", costs), ("_p0", p0), ("_dp", dp)):
            object.__setattr__(self, name, _frozen(a))

    def _residuals(self, x, y):
        x = _vector(x, "x", self.candidate.size)
        if np.any(x < self.lower) or np.any(x > self.upper):
            raise ValueError("feature outside locked domain")
        r = x @ self.baseline + self._p0 - _scalar(y, "y")
        d = x @ (self.candidate - self.baseline) + self._dp
        return _finite(r), _finite(d)

    def coordinates(self, x, y):
        """Completed-square coordinates (u,v) at every cost, S=u²-v²."""
        r, d = self._residuals(x, y)
        root_eps, root_u = sqrt(self.epsilon), sqrt(self.U)
        u = _rescale(r, root_eps, root_u) - _rescale(d, 1.0, root_u, root_eps)
        v = _rescale(d, sqrt(1 + self.epsilon), root_u, root_eps)
        return _finite(u), _finite(v)

    def scores(self, x, y):
        """Legacy normalized gains S = -Z/U, not raw verification contrasts."""
        r, d = self._residuals(x, y)
        return _scores(((self.epsilon * r - 2 * d) * r - d * d) / self.U)

    def score(self, x, y):
        """Legacy floating S = -Z/U for a singleton cost."""
        if self.costs.shape[0] != 1:
            raise ValueError("use scores for multiple costs")
        return float(self.scores(x, y)[0])


@dataclass(frozen=True, eq=False, init=False)
class SegmentRisk:
    """Continuous shared PSD segment indexed by a single t in [0,1]."""

    endpoints: FiniteRisk

    def __init__(self, candidate, baseline, epsilon, lower, upper, start, end):
        model = FiniteRisk(candidate, baseline, epsilon, lower, upper,
                           np.stack([start, end]))
        object.__setattr__(self, "endpoints", model)

    @property
    def U(self):
        return self.endpoints.U

    def score_coefficients(self, x, y):
        """Return c0,c1,c2 for S(t)=c0+t(c1+t c2) on this row."""
        model = self.endpoints
        r, d = model._residuals(x, y)
        # Differences of the locked shifts avoid subtracting large labels.
        dr = model._p0[1] - model._p0[0]
        dd = model._dp[1] - model._dp[0]
        eps = model.epsilon
        c0 = (eps * r[0] - 2 * d[0]) * r[0] - d[0] * d[0]
        c1 = 2 * ((eps * r[0] - d[0]) * dr - (r[0] + d[0]) * dd)
        c2 = (eps * dr - 2 * dd) * dr - dd * dd
        return _finite(np.array([c0, c1, c2]) / self.U)

    def score(self, x, y, t):
        """Legacy floating S = -Z/U at a specified point of the segment."""
        t = _scalar(t, "t")
        if not 0 <= t <= 1:
            raise ValueError("t must be in [0,1]")
        c0, c1, c2 = self.score_coefficients(x, y)
        return float(_scores(c0 + t * (c1 + t * c2)))

    def interval_scores(self, x, y, edges):
        """Per-cell analytic minima for an ordered partition of [0,1].

        Include an interior vertex when present. The minimum of every row
        can be conservative relative to minimizing the accumulated wealth
        at a single shared cost. Keep the same partition across rows.
        """
        edges = _vector(edges, "edges")
        if (edges.size < 2 or edges[0] != 0 or edges[-1] != 1
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("ordered edges must cover [0,1] exactly")
        c0, c1, c2 = self.score_coefficients(x, y)
        values = _finite(c0 + edges * (c1 + edges * c2))
        minima = np.minimum(values[:-1], values[1:])
        if c2 > 0 and -c2 < 0.5 * c1 < 0:
            vertex = (-0.5 * c1) / c2
            mask = (edges[:-1] <= vertex) & (vertex <= edges[1:])
            minima[mask] = np.minimum(minima[mask], c0 + 0.5 * vertex * c1)
        return _scores(minima)

    def minimum_score(self, x, y):
        """Return the worst score of this row over the full segment."""
        return float(self.interval_scores(x, y, [0, 1])[0])
