"""Select on held-out strategic loss and lock the deployed coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
from math import isfinite, log
from numbers import Integral

import numpy as np

from .exact import ExactSegment, _psd, _vector, as_fraction
from .history import ordered
from .power import _ratio, sufficient_budget
from .risk import worst_segment_risk
from .search import Proposal, RidgePath, _array, _nonnegative


@dataclass(frozen=True)
class Selection:
    proposal: Proposal
    model: ExactSegment


def pareto_proposals(proposals):
    """Lock the validation-loss versus feature-count Pareto front.

    Minimize both coordinates. Keep distinct equal optima and sort by
    loss, feature count, subset, penalty and coefficients, in that order.
    Feed only training/validation proposals, before any verification row.
    """
    pool = tuple(ordered(proposals))
    if not pool or any(not isinstance(p, Proposal) for p in pool):
        raise ValueError("expected a nonempty proposal sequence")
    d = len(pool[0].coefficients)
    for p in pool:
        if (
            len(p.coefficients) != d
            or not d
            or len(set(p.subset)) != len(p.subset)
            or any(type(i) is not int or not 0 <= i < d for i in p.subset)
            or p.penalty < 0
            or not all(map(isfinite, (p.score, p.penalty, *p.coefficients)))
        ):
            raise ValueError("incompatible validation proposals")

    def size(p):
        return len(p.subset)

    keep = []
    best = float("inf")
    for _, group in groupby(sorted(pool, key=size), size):
        items = tuple(group)
        score = min(p.score for p in items)
        if score < best:
            keep.extend(p for p in items if p.score == score)
            best = score
    return tuple(
        sorted(
            dict.fromkeys(keep),
            key=lambda p: (p.score, size(p), p.subset, p.penalty, p.coefficients),
        )
    )


def deployed_candidates(proposals):
    """Freeze the stored binary coefficients in the Pareto order for either family."""
    return tuple(
        tuple(Fraction.from_float(float(v)) for v in proposal.coefficients)
        for proposal in pareto_proposals(proposals)
    )


def select_segment(
    train_x,
    train_y,
    validation_x,
    validation_y,
    *,
    subsets,
    penalties,
    baseline,
    epsilon,
    lower,
    upper,
    start,
    end,
):
    """Choose a proposal without access to verification pairs.

    The deployed coefficients here are the exact values of the stored
    binary64 coefficients, without decimal truncation. The validation
    objective uses binary64. Verification uses rational arithmetic.
    """
    b0 = _vector(baseline)
    start, end = (_psd(matrix, len(b0)) for matrix in (start, end))
    matrices = tuple(
        [[float(q) for q in row] for row in matrix] for matrix in (start, end)
    )

    def objective(b):
        return worst_segment_risk(validation_x, validation_y, b, *matrices)

    path = RidgePath(train_x, train_y)
    proposal = path.select(subsets, penalties, objective)
    b = tuple(Fraction.from_float(float(value)) for value in proposal.coefficients)
    model = ExactSegment(b, b0, epsilon, lower, upper, start, end)
    return Selection(proposal, model)


@dataclass(frozen=True)
class CertifiableSelection(Selection):
    """Validation diagnostics for a locked proposal. Only a fresh test can approve."""

    tau: Fraction
    D: Fraction
    U: Fraction
    gap: float
    paired_gap: float
    score_std: float
    score_rms: float
    n_req: float
    n_eff: float


KAPPA = .85


def rank_for_budget(choices, budget):
    """Rank validation winners for a fixed horizon before observing its stream."""
    if budget is not None and (isinstance(budget, bool) or
                               not isinstance(budget, Integral) or budget < 1):
        raise ValueError("budget must be a positive integer or None")

    def key(w):
        if budget is not None and w.n_eff <= KAPPA * budget:
            return 0, w.proposal.score, w.n_eff, w.tau
        return 1, w.n_eff, w.proposal.score, w.tau

    return tuple(sorted(choices, key=key))


def _box_lower_bound(fits, b0, lo, hi):
    """Directed lower bound for max_box |x @ (b - b0)|, at zero shift.

    All operands here must be stored binary64. A rounded-up radius and
    downward rounding at every stage keep exact boundary ties in the pool.
    """
    if any(Fraction(float(v)) != v for row in (b0, lo, hi) for v in row):
        return np.zeros(len(fits))
    diff = fits - np.array(b0, float)
    lower = np.nextafter(diff, -np.inf)
    upper = np.nextafter(diff, np.inf)

    def support(left, right):
        v = np.zeros(len(fits))
        for i, (a, b) in enumerate(zip(map(float, lo), map(float, hi))):
            low = a * (left if a >= 0 else right)[:, i]
            high = b * (left if b >= 0 else right)[:, i]
            term = np.nextafter(np.maximum(low, high), -np.inf)
            v = np.nextafter(v + term, -np.inf)
        return v

    return np.maximum(support(lower, upper), support(-upper, -lower))


class _RadiusPath(RidgePath):
    """Share direct solves across the radii in one selection call."""

    def __init__(self, x, y):
        super().__init__(x, y)
        self._fits = {}

    def direct(self, keep, penalty):
        key = tuple(keep), penalty
        if key not in self._fits:
            if len(self._fits) >= 2048:
                self._fits.clear()
            self._fits[key] = super().direct(*key)
        return self._fits[key]


def _score_profile(r, slope, r0, slope0, eps):
    """Extrema over one common t, with Z(t) = a + b*t + c*t^2."""
    a = r**2 - (1 + eps) * r0**2
    b = 2 * (slope * r - (1 + eps) * slope0 * r0)
    c = slope**2 - (1 + eps) * slope0**2
    A, B = a.mean(), b.mean()
    ts = [0, 1]
    if c < 0 and 0 < B < -2 * c:
        ts.append(-B / (2 * c))
    gap = -max(A + t * (B + t * c) for t in ts)
    # Scale before squaring to avoid overflow for large validation scores.
    scale = max(abs(a).max(), abs(b).max(), abs(c))
    if not scale:
        return float(gap), 0., 0.
    a, b, c = a / scale, b / scale, c / scale
    # Centering removes the common quadratic. The remaining norm is convex.
    std = scale * max(a.std(), (a + b).std())
    # The derivative of mean(Z^2) / 2 is cubic. Include both boundaries.
    roots = np.roots([2 * c**2, 3 * b.mean() * c,
                      (b*b).mean() + 2 * a.mean() * c, (a*b).mean()])
    # Including the real parts of nonreal roots only adds feasible points.
    ts.extend(t for t in roots.real if 0 < t < 1)
    rms = scale * max(np.sqrt(np.mean((a + t * (b + t * c))**2)) for t in ts)
    return float(gap), float(std), float(rms)


def certifiable_candidates(
    train_x, train_y, validation_x, validation_y, *, subsets, penalties,
    baseline, epsilon, lower, upper, start, end, taus,
    alpha=0.05, beta=0.2, c=0.5, rho=0.5, budget: int | None = None, _grid=None,
):
    """Select the least worst-risk feasible fit per radius, then rank by budget.

    Supply the already transformed training and validation designs and the
    locked box. D uses the exact endpoint shift *differences* on that box.
    gap = (1+epsilon) min_t R0(t) - max_t R(t) is a conservative validation
    screen. paired_gap uses the same t on both models, including any
    interior maximizer. They coincide for a cost-invariant reference.

    n_eff uses the raw validation RMS and the gap to screen for the
    specified horizon. n_req records the historical p=2 sufficient-budget
    formula evaluated on the same proxy quantities. Neither estimates
    a guaranteed sample size. _grid is the worker's shared training fit
    and validation-score cache, ordered by subset and then penalty.
    At D=0 the theoretical U is zero and the operational model uses U=1.
    Empty results mean abstention. No verification rows enter this search.
    """
    for name, val in (("alpha", alpha), ("beta", beta), ("c", c)):
        if not 0 < _ratio(val, name) < 1:
            raise ValueError(f"{name} must lie in (0, 1)")
    if not 0 < _ratio(rho, "rho") <= Fraction(1, 2):
        raise ValueError("rho must lie in (0, 1/2]")
    path = _RadiusPath(train_x, train_y)
    d = path.d
    b0, lo, hi = (_vector(x, d) for x in (baseline, lower, upper))
    eps = as_fraction(epsilon)
    grid = tuple(ordered(penalties))
    choices = tuple(tuple(s) for s in ordered(subsets))
    radii = sorted({
        Fraction.from_float(_nonnegative(t, "tau"))
        if isinstance(t, (float, np.floating)) else as_fraction(t)
        for t in ordered(taus)
    })
    if not choices or not grid or not radii or radii[0] < 0 or eps <= 0:
        raise ValueError("expected nonempty grids, nonnegative radii and positive epsilon")
    if any(l > h for l, h in zip(lo, hi)):
        raise ValueError("empty feature domain")
    x = _array(validation_x, "validation_x", 2)
    y = _array(validation_y, "validation_y", 1)
    if not y.size or x.shape != (y.size, d):
        raise ValueError("invalid validation dimensions")
    for design in (_array(train_x, "train_x", 2), x):
        # Converting the box to float first could round a boundary outward.
        small = map(Fraction.from_float, design.min(axis=0).tolist())
        large = map(Fraction.from_float, design.max(axis=0).tolist())
        if any(a < l or b > h for a, b, l, h in zip(small, large, lo, hi)):
            raise ValueError("apply the locked feature map before selection")
    start, end = (_psd(matrix, d) for matrix in (start, end))
    sparse = [tuple((i, j, v) for i, row in enumerate(g) for j, v in enumerate(row) if v)
              for g in (start, end)]

    def shifts(b):
        return tuple(sum(v*b[i]*b[j] for i, j, v in entries) for entries in sparse)

    s0, s1 = shifts(b0)
    residual = x @ np.array(b0, float) - y
    best_shift = np.clip(-residual.mean(), float(min(s0, s1)), float(max(s0, s1)))
    reference = (1 + float(eps)) * np.mean((residual + best_shift)**2)

    @lru_cache(maxsize=2048)
    def metrics(coefs):
        b = tuple(map(Fraction.from_float, coefs))
        u, v = shifts(b)
        diff = tuple(x - y for x, y in zip(b, b0))
        left, right = sorted((u - s0, v - s1))
        for a, h, w in zip(lo, hi, diff):
            left += min(a*w, h*w)
            right += max(a*w, h*w)
        r = x @ coefs - y
        risk = max(np.mean((r + float(offset))**2) for offset in (u, v))
        return max(abs(left), abs(right)), float(risk), float(reference - risk), b, u, v

    def direct_winner(tau):
        def constraint(b):
            D, _, gap, *_ = metrics(tuple(map(float, b)))
            return int(D > tau or gap <= 0)

        try:
            return path.select(choices, grid, lambda b: metrics(tuple(map(float, b)))[1],
                               constraint=constraint)
        except ValueError as exc:
            if str(exc) != "no feasible proposal in candidate set":
                raise
            return None

    if _grid is not None:
        fits, scores = _grid
        if (fits.shape != (len(grid)*len(choices), d) or scores.shape != (len(fits),)
                or not np.isfinite(fits).all() or not np.isfinite(scores).all()
                or choices != tuple(sorted(choices)) or grid != tuple(sorted(grid))):
            raise ValueError("invalid shared grid")
        order = np.argsort(scores, kind="stable")
        order = order[scores[order] < reference]
        bound = (_box_lower_bound(fits, b0, lo, hi) if not sparse[0]
                 else np.zeros(len(fits)))[order]

        def cached_winner(tau):
            for j in order[bound <= np.nextafter(float(tau), np.inf)]:
                coefs = tuple(fits[j].tolist())
                D, *_ = metrics(coefs)
                if D <= tau:
                    a, p = divmod(int(j), len(grid))
                    return Proposal(choices[a], grid[p], coefs, float(scores[j]))
            return None

    winners = {}
    for tau in radii:
        proposal = direct_winner(tau) if _grid is None else cached_winner(tau)
        if proposal is None:
            continue
        coefs = proposal.coefficients
        if coefs in winners:
            continue
        D, _, gap, b, u, v = metrics(coefs)
        if _grid is not None:
            gap = float(reference - proposal.score)
        model = ExactSegment(b, b0, eps, lo, hi, start, end)
        U = (1 + eps) * D**2 / eps
        if D > tau or gap <= 0 or (U or 1) != model.U:
            raise ArithmeticError("inconsistent direct solution")
        paired, std, rms = _score_profile(
            x @ coefs - y + float(u), float(v-u), residual + float(s0), float(s1-s0), float(eps)
        )
        need = sufficient_budget(alpha=alpha, beta=beta, U=model.U, c=c, p=2,
                                 sigma=max(gap, rms), delta=gap, rho=rho)
        log_cost = -log(float(alpha)) - log(float(beta))
        effective = log_cost * max(float(model.U) / (float(c) * gap), 2 * (rms / gap)**2)
        winners[coefs] = CertifiableSelection(
            proposal, model, tau, D, U, gap, paired, std, rms, float(need), effective
        )
    return rank_for_budget(winners.values(), budget)


def select_certifiable_segment(train_x, train_y, validation_x, validation_y, *, tau, **kwargs):
    """Single-radius variant. Raise when no positive-gap proposal fits the box."""
    results = certifiable_candidates(train_x, train_y, validation_x, validation_y,
                                     taus=(tau,), **kwargs)
    if not results:
        raise ValueError("no feasible positive-gap proposal")
    return results[0]
