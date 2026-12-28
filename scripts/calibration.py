"""Figure 1. Two single-candidate calibration studies and a paired shift scan.

The controlled families use constrained ridge intercepts. Each feasible
intercept is unsafe somewhere on its own cost set. The two studies have
different responses and baselines. They are separate calibration questions.
The shift scan reuses the location verification sample for diagnostics only.

All four splits in a study follow one law. X has a 20-dimensional Gaussian
copula with uniform [-1,1] marginals. The controlled predictors depend only
on X_0 and the intercept, so their exact score models omit 19 zero columns.
The account tuning level is fixed at .05. Each path is replayed once and
compared to all five thresholds 1/alpha. Historical stakes wait n/2 steps.
"""
from fractions import Fraction as F
from math import comb, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_hermitenorm, stdtrit

from strategic_rc.cover import CoverAccount
from strategic_rc.exact import ExactSegment
from strategic_rc.history import Design
from strategic_rc.stream_batch import MODES, score_cover


SEED = 730519
NOISES = ("t2.2", "Lognormal")
N_TRAIN, N_VAL, N_VER, N_TEST = 512, 512, 2000, 512
VAL = slice(N_TRAIN, N_TRAIN + N_VAL)
VER = slice(VAL.stop, VAL.stop + N_VER)
TEST = slice(VER.stop, VER.stop + N_TEST)
RECIPROCALS = (200, 100, 40, 20, 10)
ALPHAS = tuple(1 / k for k in RECIPROCALS)
Q_NORMAL = ndtri(1 - np.array(ALPHAS))
Q_T = stdtrit(N_VER - 1, 1 - np.array(ALPHAS))
EPS = .01
SIGMA = 1.2
DESIGN = Design(N_VER, N_VER // 2, F(1, 20), F(1, 5), c=F(19, 20), digits=16)
ZERO = ((0, 0), (0, 0))
END = ((0, 0), (0, 20000))


def _lognormal_bias():
    """h = -E[median of three centered, standardized lognormal draws].

    The middle normal order statistic has density 6 phi(z) Phi(z) Phi(-z).
    Exponential tilting moves phi to N(SIGMA,1), avoiding exponentiation in
    the quadrature. This constant is used for plotting only.
    """
    z, w = roots_hermitenorm(96)
    mid = 6 * np.average(ndtr(z + SIGMA) * ndtr(-z - SIGMA), weights=w)
    return float((1 - mid) / sqrt(np.expm1(SIGMA ** 2)))


BIAS = {"t2.2": 0., "Lognormal": _lognormal_bias()}


def _draw(rep, noise, study, seed=SEED):
    rng = np.random.default_rng([seed, rep, NOISES.index(noise), study])
    n = TEST.stop
    x = rng.standard_normal((n, 20))
    x *= sqrt(.75)
    x += .5 * rng.standard_normal((n, 1))
    ndtr(x, out=x)
    x *= 2
    x -= 1
    if noise == "t2.2":
        e = rng.standard_t(2.2, n) / sqrt(11)
    else:
        e = np.expm1(SIGMA * rng.standard_normal(n) - .5 * SIGMA ** 2)
        e /= sqrt(np.expm1(SIGMA ** 2))
    return x, e


def _ridge(target, penalties, bounds):
    """Minimize training MSE + lambda * intercept^2 on a locked interval.

    Select the validation MSE minimizer, breaking ties by grid order.
    """
    fits = np.clip(target[:N_TRAIN].mean() / (1 + np.array(penalties)), *bounds)
    losses = ((target[VAL, None] - fits) ** 2).mean(axis=0)
    j = int(losses.argmin())
    return float(fits[j]), penalties[j]


def _triple(sample):
    """All-triples U statistic and delete-one jackknife standard error.

    For deletion k the weights to the left lose one larger observation,
    and the weights to the right lose one smaller observation.
    """
    x = np.sort(sample)
    n = len(x)
    if n < 4:
        raise ValueError("jackknife requires at least four observations")
    i = np.arange(n, dtype=float)
    center = (x * i * (n - 1 - i)).sum() / comb(n, 3)
    left = np.cumsum(x[:-1] * i[:-1] * (n - 2 - i[:-1]))
    right = np.cumsum((x[1:] * (i[1:] - 1) * (n - 1 - i[1:]))[::-1])[::-1]
    sums = np.zeros(n)
    sums[1:] = left
    sums[:-1] += right
    deletions = sums / comb(n - 1, 3)
    return float(center), sqrt((n - 1) * deletions.var())


def _huber(x, cutoff=1.345):
    """Fixed unit scale, symmetric Huber location and sandwich standard error."""
    def score(t):
        return np.clip(x - t, -cutoff, cutoff).sum()

    loc = brentq(score, float(x.min()), float(x.max()))
    active = np.count_nonzero(np.abs(x - loc) < cutoff)
    psi = np.clip(x - loc, -cutoff, cutoff)
    return loc, sqrt(float(psi @ psi)) / active if active else np.inf


def _location_bound(v, estimate, quantile):
    # With residual e = Y - baseline and d = -v, Z = v^2 + 2ve - eps e^2.
    # The location heuristic replaces E[e] by T and uses the true s = S = 1.
    center, se = estimate
    return v * v + 2 * v * (center + quantile * se) - EPS


def _model(a, segment):
    cand, base, end = ((F(a), 0), (0, F(1, 100)), END) if segment else (
        (F(a), 1), (1, 1), ZERO)
    return ExactSegment(cand, base, F(1, 100), (1, -1), (1, 1), ZERO, end)


def _accounts(model, x0, y, parts, *, points=None, proxy_sd=None):
    x = np.column_stack((np.ones(N_VER), x0[VER]))
    cells = score_cover(model, x, y[VER], parts, points=points)
    _, peaks = CoverAccount.replay(DESIGN, cells, proxy_sd=proxy_sd)
    return peaks[:, -1, None] >= np.array(RECIPROCALS)


def _location(rep, noise, seed=SEED):
    x, e = _draw(rep, noise, 0, seed)
    x0 = x[:, 0]
    y = x0 + 1 + e
    a, penalty = _ridge(y - x0, (.115, .14, .165, .19), (.84, .899))
    shift = 1 - a
    model = _model(a, False)
    val = y[VAL] - (1 + x0[VAL])
    val_score = (val + shift) ** 2 - (1 + EPS) * val ** 2
    proxy = max(1e-12, float(val_score.std()) / float(model.U))
    residual = y[VER] - (1 + x0[VER])
    z = (residual + shift) ** 2 - (1 + EPS) * residual ** 2
    triple = _triple(residual)
    huber = _huber(residual)
    decisions = {
        "Unverified": np.ones(len(ALPHAS), dtype=bool),
        "Student-t": z.mean() + Q_T * z.std(ddof=1) / sqrt(N_VER) < 0,
        "Triple-Median": _location_bound(shift, triple, Q_NORMAL) < 0,
        "Huber": _location_bound(shift, huber, Q_NORMAL) < 0,
    }
    paths = _accounts(model, x0, y, 1, proxy_sd=proxy)
    decisions.update(zip(("ONS", *MODES[1:]), paths, strict=True))
    # Test risk at each counterfactual shift uses the same held-out labels.
    r = y[TEST] - (1 + x0[TEST])
    linear, base = float(2 * r.mean()), float(np.mean(r ** 2))
    common = dict(rep=rep, noise=noise, scenario="location", h=BIAS[noise],
                  selected_shift=shift, penalty=penalty, selected_intercept=a)
    for method, approvals in decisions.items():
        for alpha, ok in zip(ALPHAS, approvals):
            yield dict(**common, block="calibration", method=method, alpha=alpha,
                       v=0., approved=int(ok), error=int(ok), unsafe=1,
                       theta=shift ** 2 - EPS, test_mse=base + shift * (linear + shift))
    alpha = .05
    q = Q_NORMAL[ALPHAS.index(alpha)]
    for j in range(101):
        v = j / 100
        ok = _location_bound(v, triple, q) < 0
        # Evaluate the exact integer sign at v = sqrt(epsilon).
        theta = (j * j - 100) / 10000
        yield dict(**common, block="shift", method="Triple-Median", alpha=alpha,
                   v=v, approved=int(ok), error=int(ok and theta > 0),
                   unsafe=int(theta > 0), theta=theta, test_mse=base + v * (linear + v))


def _segment(rep, noise, seed=SEED):
    x, e = _draw(rep, noise, 1, seed)
    x0 = x[:, 0]
    y = 1 + .4 * e
    a, penalty = _ridge(y, (.32, .36, .40), (.72, .78))
    model = _model(a, True)
    # theta(t) = theta(1/2) - (1+eps)(2t-1)^2. The uniform marginal
    # has mean zero and second moment 1/3. Only the interior is unsafe.
    theta = (a - 1) ** 2 - EPS * .4 ** 2 - (1 + EPS) * .01 ** 2 / 3
    loss = float(np.mean((a - y[TEST]) ** 2))
    # Both tests use the same validation-only scale and first stake.
    loss_val = (a - y[VAL]) ** 2
    baseline = .01 * x0[VAL] - y[VAL]
    proxy = max(1e-12, *(float((loss_val - (1 + EPS) * (baseline + shift) ** 2).std())
                         / float(model.U) for shift in (0, 2)))
    decisions = {
        "Endpoint-Only": _accounts(model, x0, y, 1, points=(0, 1), proxy_sd=proxy)[0],
        "Continuum-ONS": _accounts(model, x0, y, 4, proxy_sd=proxy)[0],
    }
    for method, approvals in decisions.items():
        for alpha, ok in zip(ALPHAS, approvals):
            yield dict(rep=rep, noise=noise, scenario="segment", h=BIAS[noise],
                       selected_shift=0., penalty=penalty, selected_intercept=a,
                       block="calibration", method=method, alpha=alpha, v=0.,
                       approved=int(ok), error=int(ok), unsafe=1, theta=theta,
                       test_mse=loss)


def run(rep, *, seed=SEED):
    """Return flat rows for one independent repetition.

    Each error is approval and strict population unsafety. theta is the
    supremum population contrast, test_mse is held-out candidate MSE, and
    h always describes the unit-scale noise law. The scan's selected_*
    fields record the original fit, while v identifies the prediction tested.
    """
    if type(rep) is not int or rep < 0:
        raise ValueError("nonnegative integer replicate required")
    rows = []
    for noise in NOISES:
        rows.extend(_location(rep, noise, seed))
        rows.extend(_segment(rep, noise, seed))
    return rows
