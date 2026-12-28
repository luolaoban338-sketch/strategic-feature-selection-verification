"""Prefix-causal CoverAccount backend for the Stage 2 benchmark.

The inputs are binary64 dyadics. Use outward arithmetic and no fastmath.
The default rational online accounts remain independent references.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import sqrt

import numpy as np
from numba import njit

from .baselines import direct_plan
from .continuum import OffsetRectangle, _partition
from .exact import ExactSegment
from .history import Design, _radius

MODES = ("ONS-Raw", "EB-Raw", "Historical", "Historical-Raw", "CompositeRaw", "Naive-E")


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def offsets(model, parts, points=None):
    if type(parts) is not int or parts < 1:
        raise ValueError("positive number of parts required")
    if isinstance(model, OffsetRectangle):
        if points is not None:
            raise ValueError("no segment parameter on a rectangle")
        return [(a, b) for a in _partition(model.candidate_offsets, parts)
                for b in _partition(model.baseline_offsets, parts)]
    if not isinstance(model, ExactSegment):
        raise TypeError("expected a locked segment or rectangle")

    def pair(t):
        base = model._r0 + t * model._dr
        return base + model._d0 + t * model._dd, base

    if points is None:
        slices = [(F(i, parts), F(i+1, parts)) for i in range(parts)]
    else:
        slices = [(F(i), F(i)) for i in points]
        if not slices or any(not 0 <= a <= 1 for a, _ in slices):
            raise ValueError("invalid discrete diagnostic")
    return [tuple(tuple(sorted(p)) for p in zip(pair(l), pair(h))) for l, h in slices]


def _residuals(x, y, coefs):
    lo = hi = -y
    for j, q in enumerate(coefs):
        if q:
            p, r = x[:, j] * down(float(q)), x[:, j] * up(float(q))
            lo = down(lo + down(np.minimum(p, r)))
            hi = up(hi + up(np.maximum(p, r)))
    return lo, hi


def _squares(bounds, shifts):
    a, b = bounds
    x = down(a + down(float(shifts[0])))
    y = up(b + up(float(shifts[1])))
    low = np.where((x <= 0) & (y >= 0), 0., np.minimum(x*x, y*y))
    return np.maximum(0., down(low)), up(np.maximum(x*x, y*y))


def score_cover(model, x, y, parts, *, points=None):
    """Enclose Z/U on each whole cell. Explicit points are a diagnostic only."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if y.ndim != 1 or x.shape != (len(y), len(model.lower)) or not len(y):
        raise ValueError("incompatible stream")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite stream")
    for a, lo, hi in zip(x.T, model.lower, model.upper):
        if F(float(a.min())) < lo or F(float(a.max())) > hi:
            raise ValueError("feature outside locked domain")
    u = float(model.U)
    if not np.isfinite(up(u)) or down(u) <= 0:
        raise ArithmeticError("use rational verification for this scale")
    g = float(1 + model.epsilon)
    cand, base = (_residuals(x, y, v) for v in (model.candidate, model.baseline))
    bounds = []
    for p, q in offsets(model, parts, points):
        a, b = _squares(cand, p)
        c, d = _squares(base, q)
        l, h = down(a - up(up(g)*d)), up(b - down(down(g)*c))
        lo = down(l / np.where(l > 0, up(u), down(u)))
        hi = up(h / np.where(h > 0, down(u), up(u)))
        bounds.append((lo, np.minimum(1., hi)))
    a = np.asarray(bounds)
    if not np.isfinite(a).all() or np.any(a[:, 0] > a[:, 1]):
        raise ArithmeticError("invalid cost enclosure")
    return a


@njit(cache=True)
def _step(x, high):
    return np.nextafter(x, np.inf if high else -np.inf)


@njit(cache=True)
def _grow(w, a, x, clipped):
    ax = _step(a*x, True)
    if clipped:
        ax = max(-1., ax)
    # Discard wealth far above all cutoffs to keep long replay paths finite.
    return min(1e100, max(0., _step(w * _step(1.-ax, False), False)))


@njit(cache=True)
def _stake(tail, largest, r, upper):
    """Bound the stake using residual norms after discarding j squares.

    Removing j largest scores leaves the tail plus largest[j:]. Add from
    the small end so a saturated outlier cannot erase the residual norm.
    A lower stake needs upper norms and conversely.
    """
    # Cheap sufficient cap check when every stored square is small.
    if _step(tail + _step(len(largest)*largest[0], True), True) <= 4*r:
        return .5
    total = tail
    best = 0.
    for j in range(len(largest)-1, -1, -1):
        if largest[j] > 0.:
            total = max(0., _step(total+largest[j], not upper))
        if j <= r and total == 0.:
            return .5
        if j >= r:
            continue
        remaining = _step(r-j, upper)
        # Avoid overflow on subnormal residuals. Multiplying by 4 is exact.
        if total <= 4*remaining:
            return .5
        ratio = _step(remaining/total, upper)
        best = max(best,ratio)
    return min(.5,max(0.,_step(sqrt(best),upper)))


@njit(cache=True)
def _update(tail, largest, value, high):
    """Maintain the top K directed squares and the sum outside that set."""
    if value == 0.:
        return tail
    val = max(0., _step(value*value, high))
    i = len(largest)-1
    outside = val
    if val > largest[i]:
        outside = largest[i]
        while i > 0 and val > largest[i-1]:
            largest[i] = largest[i-1]
            i -= 1
        largest[i] = val
    return max(0., _step(tail+outside, high)) if outside > 0. else tail


@njit(cache=True)
def _cell(lo, hi, m, radii, level, naive, full):
    n = len(hi)
    out = np.ones((6 if full else 1, n))
    curvature = 1.
    a = .25
    total = small = large = 0.
    resid = ons = eb = clipped = matched = static = funded = 1.
    top_lo = np.zeros(int(radii[3])+1)
    top_hi = np.zeros_like(top_lo)
    depth = int(np.floor(np.log2(n))) + 1
    dyadic = np.ones(depth)
    constant = 1.
    s = _step(.5/_step(sqrt(n), True), False)
    t = _step(.5/_step(sqrt(n), False), True)
    for i in range(n):
        x = hi[i]
        # The feedback signal is the cell upper score, only after settlement.
        ons = _grow(ons, a, x, False)
        out[0, i] = ons
        grad = -x/(1-a*x)
        curvature += grad*grad
        a = max(0., min(.5, a+grad/curvature))
        if not full:
            continue
        rate = min(.5, sqrt(2*level*(1+i)/(n*resid)))
        eb = _grow(eb, rate, x, False)
        resid += (x-(total/i if i else 0.))**2
        total += x
        static = _grow(static, naive, x, False)
        if i >= m:
            if x >= 0:
                stake = _stake(small, top_lo, radii[1], True)
                hedge = _stake(small, top_lo, radii[3], True)
            else:
                stake = _stake(large, top_hi, radii[0], False)
                hedge = _stake(large, top_hi, radii[2], False)
            clipped = _grow(clipped, stake, x, True)
            matched = _grow(matched, stake, x, False)
            funded = _grow(funded, hedge, x, False)
        mag = 0. if lo[i] <= 0 <= x else min(abs(lo[i]), abs(x))
        small = _update(small, top_lo, mag, False)
        large = _update(large, top_hi, max(abs(lo[i]), abs(x)), True)
        constant = _grow(constant, t if x >= 0 else s, x, False)
        mass = 1.
        pool = _step(funded + constant, False)
        for j in range(depth):
            mass *= .5
            dyadic[j] = _grow(dyadic[j], .5*mass, x, False)
            pool = _step(pool + _step(dyadic[j]*mass, False), False)
        pool = max(0., _step(_step(pool+mass, False)/3., False))
        out[1,i], out[2,i], out[3,i] = eb, clipped, matched
        out[4,i], out[5,i] = pool, static
    return out


@lru_cache(maxsize=256)
def _parameters(alpha,beta,digits):
    return np.array([v for r in (_radius(alpha,beta,digits),_radius(alpha/3,beta,digits))
                     for v in (down(float(r[0])), up(float(r[1])))])


def cover_paths(design, cells, *, proxy_sd=None):
    """Simultaneous current minima and minimum of within-cell peaks.

    Supply proxy_sd in normalized contrast units to replay all six accounts.
    Otherwise return only ONS. This retrospective path permits computing
    several first passages without selecting a strategy on the stream.
    """
    if not isinstance(design, Design) or design.c != F(1,2):
        raise ValueError("benchmark backend requires c=1/2")
    a = np.asarray(cells, float)
    if a.ndim!=3 or a.shape[1:]!=(2,design.n) or not len(a):
        raise ValueError("one interval per draw and cell required")
    if not np.isfinite(a).all() or np.any(a[:,0]>a[:,1]) or np.any(a[:,1]>1):
        raise ValueError("invalid normalized scores")
    full = proxy_sd is not None
    naive = float(direct_plan(design.n, F(float(proxy_sd)), alpha=design.alpha).static) if full else 0.
    radii = _parameters(design.alpha,design.beta,design.digits)
    if not design.precision_sufficient:
        raise ArithmeticError("rational design precision insufficient")
    current = peak = None
    for l, h in a:
        val = _cell(l,h,design.m,radii,-np.log(float(design.alpha)),naive,full)
        if not np.isfinite(val).all():
            raise ArithmeticError("use rational account on overflowing streams")
        peak_cell = np.maximum.accumulate(np.maximum(val,1.),axis=1)
        current = val if current is None else np.minimum(current,val)
        peak = peak_cell if peak is None else np.minimum(peak,peak_cell)
    return current, peak

@njit(cache=True)
def _capped(x,cap,static):
    out = np.ones((3,len(x)))
    a = cap/2
    total = 0.
    q = resid = ons = eb = naive = 1.
    for i,z in enumerate(x):
        rate = min(cap,np.sqrt(2*np.log(20.)*(1+i)/(len(x)*resid)))
        ons = _grow(ons,a,z,False)
        eb = _grow(eb,rate,z,False)
        naive = _grow(naive,static,z,False)
        out[0,i],out[1,i],out[2,i] = ons,eb,naive
        grad = -z/(1-a*z)
        q += grad**2
        a = min(cap,max(0.,a+grad/q))
        resid += (z-(total/i if i else 0.))**2
        total += z
    return out


def matched_peaks(cells,cap,proxy_sd):
    """Post hoc paired replay at alpha .05 for ONS, EB and static stakes."""
    a = np.asarray(cells,float)
    if (a.ndim!=3 or a.shape[1]!=2 or not len(a) or not a.shape[2]
            or not np.isfinite(a).all() or np.any(a[:,0]>a[:,1])
            or np.any(a[:,1]>1) or cap not in (.5,.95)):
        raise ValueError("invalid paired replay")
    rate = float(direct_plan(a.shape[2], F(float(proxy_sd)),alpha=F(1,20)).static)
    batch = [_capped(u,cap,min(cap,rate)) for _,u in a]
    return np.minimum.reduce(np.maximum.accumulate(np.maximum(batch,1.),axis=-1))
