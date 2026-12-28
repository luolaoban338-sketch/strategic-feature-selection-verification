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
from .evalues import ONS_PRIOR_WEIGHT
from .exact import ExactSegment
from .history import Design, _radius

MODES = ("ONS-Raw", "EB-Raw", "Historical", "Historical-Raw", "CompositeRaw", "Naive-E")


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def _binary64(values):
    """Reject conversions that could silently tighten a score or change a row."""
    if isinstance(values,np.ndarray) and values.dtype.kind=="f" and values.itemsize<=8:
        return np.asarray(values,float)
    # Inspect mixed Python sequences before NumPy chooses a common dtype.
    a = np.asarray(values,dtype=object)
    for v in a.flat:
        if isinstance(v,(float,np.floating)) and np.asarray(v).itemsize<=8:
            continue
        if (isinstance(v,(int,np.integer)) and not isinstance(v,(bool,np.bool_))
                and abs(int(v))<=2**53):
            continue
        raise TypeError("expected binary64 inputs, use the rational account for exact data")
    return np.asarray(a,float)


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


def _rounded_endpoint(value, upper):
    """Smallest outward adjustment of a rational score in binary64."""
    try:
        result = float(value)
    except OverflowError as exc:
        raise ArithmeticError("score exceeds binary64 range, use rational verification") from exc
    rounded = F(result)
    if upper and rounded < value:
        return up(result)
    if not upper and rounded > value:
        return down(result)
    return result


def _exact_row(model, x, y, parts, points):
    # Restore the observed dyadics, retaining the locked cell order and scale.
    row, target = tuple(F(float(v)) for v in x), F(float(y))
    if points is not None:
        curve = model.curve(row, target)
        bounds = ((z, z) for z in (-curve(t) for t in points))
    elif isinstance(model, ExactSegment):
        bounds = ((-hi, -lo) for lo, hi in model.cells(row, target, parts))
    else:
        bounds = ((lo / model.U, hi / model.U)
                  for lo, hi in model.score_cells(row, target, parts))
    return [(_rounded_endpoint(lo, False), _rounded_endpoint(hi, True))
            for lo, hi in bounds]


def _roundoff_scale(residuals, shift):
    """Estimate sensitivity of the square to arithmetic width alone."""
    lo, hi = residuals
    magnitude = np.maximum(abs(lo), abs(hi)) + float(shift)
    return magnitude * (2 * (hi - lo) + 8 * np.finfo(float).eps * magnitude)


def _checked_cover(output):
    if (not np.isfinite(output).all() or np.any(output[:, 0] > output[:, 1])
            or np.any(output[:, 1] > 1)):
        raise ArithmeticError("invalid cost enclosure")
    return output


def score_cover(model, x, y, parts, *, points=None):
    """Enclose Z/U on each whole cell. Explicit points are a diagnostic only.

    Recompute ill-conditioned rows with rational arithmetic. The sensitivity
    screen only selects which valid enclosure to use, never a decision level.
    """
    x, y = _binary64(x), _binary64(y)
    if y.ndim != 1 or x.shape != (len(y), len(model.lower)) or not len(y):
        raise ValueError("incompatible stream")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite stream")
    for a, lo, hi in zip(x.T, model.lower, model.upper):
        if F(float(a.min())) < lo or F(float(a.max())) > hi:
            raise ValueError("feature outside locked domain")
    points = None if points is None else tuple(F(t) for t in points)
    cells = offsets(model, parts, points)
    output = np.empty((len(cells), 2, len(y)))
    if isinstance(model,ExactSegment) and not model._dr and not model._dd:
        # Every cell has the same constant score, including zero exposure.
        # An outward residual expansion can otherwise erase an exact tie.
        with np.errstate(over="ignore",under="ignore"):
            for i in range(len(y)):
                output[:,:,i] = _exact_row(model,x[i],y[i],1,(F(0),))
        return _checked_cover(output)
    # Check nonfinite intermediates explicitly, including the upper endpoint
    # before it is capped at 1. A bad row must not change any earlier row.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        try:
            u, g = float(model.U), float(1 + model.epsilon)
            if not np.isfinite(up(u)) or u < np.finfo(float).tiny or g == 1.:
                raise OverflowError
            cand, base = (_residuals(x, y, v) for v in (model.candidate, model.baseline))
            error = (_roundoff_scale(cand, max(p[1] for p, _ in cells))
                     + g * _roundoff_scale(base, max(q[1] for _, q in cells)))
            # Request about 32 bits of absolute resolution in normalized units.
            rescue = ~np.isfinite(error) | (error > u * 2.**-32)
            for j, (p, q) in enumerate(cells):
                a, b = _squares(cand, p)
                c, d = _squares(base, q)
                l, h = down(a - up(up(g)*d)), up(b - down(down(g)*c))
                lo = down(l / np.where(l > 0, up(u), down(u)))
                hi = up(h / np.where(h > 0, down(u), up(u)))
                rescue |= ~np.isfinite(lo) | ~np.isfinite(hi) | (lo > hi) | (lo > 1.)
                output[j] = (lo, np.minimum(1., hi))
        except OverflowError:
            # Conversion of a locked model parameter cannot depend on the stream.
            rescue = np.ones(len(y), dtype=bool)
        for i in np.flatnonzero(rescue):
            output[:, :, i] = _exact_row(model, x[i], y[i], parts, points)
    return _checked_cover(output)


@njit(cache=True)
def _step(x, high):
    return np.nextafter(x, np.inf if high else -np.inf)


@njit(cache=True)
def _grow(w, a, x, clipped, upper=False):
    if a == 0. or x == 0.:
        return w
    ax = _step(a*x, not upper)
    if clipped:
        ax = max(-1., ax)
    value = _step(w * _step(1.-ax, upper), upper)
    return max(0., value)


@njit(cache=True)
def _stake(tail, largest, r, upper, cap=.5):
    """Bound the stake using residual norms after discarding j squares.

    Removing j largest scores leaves the tail plus largest[j:]. Add from
    the small end so a saturated outlier cannot erase the residual norm.
    A lower stake needs upper norms and conversely.
    """
    # Cheap sufficient cap check when every stored square is small.
    limit = 4*r if cap == .5 else r
    if _step(tail + _step(len(largest)*largest[0], True), True) <= limit:
        return cap
    total = tail
    best = 0.
    for j in range(len(largest)-1, -1, -1):
        if largest[j] > 0.:
            total = max(0., _step(total+largest[j], not upper))
        if j <= r and total == 0.:
            return cap
        if j >= r:
            continue
        remaining = _step(r-j, upper)
        # Avoid overflow on subnormal residuals. Multiplying by 4 is exact.
        if total <= (4*remaining if cap == .5 else remaining):
            return cap
        ratio = _step(remaining/total, upper)
        best = max(best,ratio)
    return min(cap,max(0.,_step(sqrt(best),upper)))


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
def _cell(lo, hi, m, radii, level, static, full, cap, initial, upper, actions, stakes=None):
    """Two passes enclose one conservative path with the same past feedback."""
    n = len(hi)
    out = np.ones((6 if full else 1, n))
    a, norm_g, norm_r, locked = initial
    mean = small = large = 0.
    ons = eb = clipped = matched = fixed = funded = 1.
    small_top = np.zeros(int(radii[3])+1)
    large_top = np.zeros_like(small_top)
    depth = int(np.floor(np.log2(n))) + 1
    dyadic = np.ones(depth)
    constant = 1.
    for i in range(n):
        x = hi[i]
        high_stake = (x < 0) == upper
        k = 1 if high_stake else 0
        # Both passes settle the exact first target. Later actions are dyadics.
        first = locked and i == 0
        actions[0,i] = a
        ons = _grow(ons,static[k] if first else a,x,False,upper)
        out[0,i] = ons
        grad = -x/(1-a*x)
        norm_g = np.hypot(norm_g,grad)
        a = max(0.,min(cap[0],a+(grad/norm_g)/norm_g))
        if not full:
            continue
        rate = initial[0] if first else min(cap[0],sqrt(2*level*(i+1)/n)/norm_r)
        actions[1,i] = rate
        eb = _grow(eb,static[k] if first else rate,x,False,upper)
        norm_r = np.hypot(norm_r,x-mean)
        mean += (x-mean)/(i+1)
        fixed = _grow(fixed,static[k],x,False,upper)
        if i >= m:
            # Both passes use minimum historical magnitudes on a loss and
            # maximum historical magnitudes on a gain.
            tail,top = (small,small_top) if x >= 0 else (large,large_top)
            stake = _stake(tail,top,radii[k],high_stake,cap[k])
            hedge = _stake(tail,top,radii[2+k],high_stake,cap[k])
            if stakes is not None:
                # In the lower pass small/large bound all possible historical
                # norms. Record both actions before observing the next score.
                for j in range(2):
                    stakes[j,0,i] = _stake(large,large_top,radii[2*j],False,cap[0])
                    stakes[j,1,i] = _stake(small,small_top,radii[2*j+1],True,cap[1])
            clipped = _grow(clipped,stake,x,True,upper)
            matched = _grow(matched,stake,x,False,upper)
            funded = _grow(funded,hedge,x,False,upper)
        mag = 0. if lo[i] <= 0 <= x else min(abs(lo[i]),abs(x))
        small = _update(small,small_top,mag,upper)
        large = _update(large,large_top,max(abs(lo[i]),abs(x)),not upper)
        fixed_rate = _step(cap[k]/_step(sqrt(n),not high_stake),high_stake)
        constant = _grow(constant,fixed_rate,x,False,upper)
        mass = 1.
        pool = _step(funded+constant,upper)
        for j in range(depth):
            mass *= .5
            dyadic[j] = _grow(dyadic[j],cap[k]*mass,x,False,upper)
            pool = _step(pool + _step(dyadic[j]*mass,upper),upper)
        pool = max(0.,_step(_step(pool+mass,upper)/3.,upper))
        out[1,i],out[2,i],out[3,i] = eb,clipped,matched
        out[4,i],out[5,i] = pool,fixed
    return out


@lru_cache(maxsize=256)
def _parameters(alpha,beta,digits):
    return np.array([v for r in (_radius(alpha,beta,digits),_radius(alpha/3,beta,digits))
                     for v in (down(float(r[0])), up(float(r[1])))])


def _bracket(q):
    x = float(q)
    return (down(x) if F(x)>q else x, up(x) if F(x)<q else x)


@lru_cache(maxsize=256)
def _locked_rates(n, alpha, c, sd):
    target = min(c, direct_plan(n, F(sd), alpha=alpha).static)
    # Use a binary64 copy in the optimizer and the exact target in settlement.
    a0 = float(_bracket(target)[0])
    norm_g = max(sd * sqrt(ONS_PRIOR_WEIGHT) / (1. - a0), 1e-6)
    if not np.isfinite(norm_g):
        raise ArithmeticError("prior curvature outside binary64 range")
    return target, (a0, norm_g, sd, True)


def _initial_state(design, proxy_sd):
    if proxy_sd is None:
        return None, (float(_bracket(design.c)[0])/2, 1., 1., False)
    if isinstance(proxy_sd, (bool, np.bool_)):
        raise TypeError("expected a normalized validation SD")
    sd = float(proxy_sd)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("positive finite proxy SD required")
    return _locked_rates(design.n, design.alpha, design.c, sd)


def _floor_balance(q):
    if q >= F.from_float(float(np.finfo(float).max)):
        return np.finfo(float).max
    return _bracket(q)[0]


def _rational_prefixes(design, lo, hi, actions, rate, row, last):
    """Recheck the same prescribed bets and score bounds through last."""
    from .composite import _funding
    from .continuum import _Cell, _factor
    from .history import ZERO, multiply_bounds

    if row in (0,1,5):
        capital = F(1)
        for i in range(last+1):
            stake = rate if row==5 or (i==0 and rate is not None) else F(float(actions[row,i]))
            capital *= 1-stake*F(float(hi[i]))
            yield capital
        return

    local = design
    mass = F(1)
    rates = balances = ()
    if row == 4:
        local,mass,rates,balances = _funding(design,1,(F(1,3),)*3,None)
    cell = _Cell(local.c,local.radius,local.digits)
    for i in range(last+1):
        z = F(float(lo[i])), F(float(hi[i]))
        bet = cell.stake() if i >= design.m else ZERO
        cell.wealth = multiply_bounds(cell.wealth,_factor(bet,z,row!=2),design.digits)
        balances = tuple(multiply_bounds(w,_factor(b,z,True),design.digits)
                         for w,b in zip(balances,rates,strict=True))
        yield mass*cell.wealth[0] + sum(w[0] for w in balances)
        cell.add(*z)


@lru_cache(maxsize=64)
def _cutoffs(alpha):
    # Local, calibration, Holm and forward transfers for up to four candidates.
    levels = {F(v) for v in (10,20,40,100,200)}
    for count in range(1,5):
        levels.add(count/alpha)
        for k in range(1,2*count-1):
            levels.add(F(2*(count-1),k)/alpha)
    return np.array(sorted({float(t) for t in levels}))


def _refine(design,lo,hi,actions,rate,lower,upper):
    """Upper bounds only request more precision. They can never approve."""
    if (np.isnan(lower).any() or np.isnan(upper).any() or np.any(upper<lower)
            or not np.isfinite(actions).all()):
        raise ArithmeticError("invalid path enclosure")
    thresholds = _cutoffs(design.alpha)
    pos = np.searchsorted(thresholds,lower,side="right")
    crossed = (pos<len(thresholds)) & (upper>=thresholds[np.minimum(pos,len(thresholds)-1)])
    for row in np.flatnonzero(np.any(crossed,axis=1)):
        mask = crossed[row]
        last = np.flatnonzero(mask)[-1]
        for i,value in enumerate(_rational_prefixes(design,lo,hi,actions,rate,row,last)):
            if mask[i]:
                lower[row,i] = max(lower[row,i],_floor_balance(value))
    if np.any(lower>upper):
        raise ArithmeticError("rechecked lower bound exceeds the upper screen")
    return crossed


def _factor_intervals(bets,lo,hi,*,clip=False):
    """Enclose per-draw factors over the whole score and stake interval."""
    a,b = bets[...,0,:],bets[...,1,:]
    neutral = (b==0.) | ((lo==0.) & (hi==0.))
    low = down(1.-up(np.where(hi>0,b,a)*hi))
    high = up(1.-down(np.where(lo<0,b,a)*lo))
    factors = np.stack((np.where(neutral,1.,low),np.where(neutral,1.,high)),axis=-2)
    return np.minimum(factors,2.) if clip else factors


def _trace_bets(record,actions,stakes,rate,cap):
    n = actions.shape[1]
    root = sqrt(n)
    fixed = np.array([down(cap[0]/up(root)),up(cap[1]/down(root))])
    levels = np.arange(1,n.bit_length()+1)
    ladder = np.ldexp(np.array(cap),-levels[:,None])
    record.update(eb=actions[1].copy(),static=rate,historical=stakes[0],
                  composite_history=stakes[1],
                  composite_constant=np.broadcast_to(fixed[:,None],(2,n)).copy(),
                  composite_dyadic=np.broadcast_to(ladder[:,:,None],(len(levels),2,n)).copy())
    lo,hi = record["scores"]
    with np.errstate(over="ignore",under="ignore"):
        factors = {key:_factor_intervals(record[key],lo,hi)
                   for key in ("composite_history","composite_constant","composite_dyadic")}
        factors["matched_raw"] = _factor_intervals(stakes[0],lo,hi)
        factors["historical"] = _factor_intervals(stakes[0],lo,hi,clip=True)
    record["factors"] = factors


def cover_paths(design, cells, *, proxy_sd=None, static_cap=None, enclosures=False,
                trace=None, ons_only=False):
    """Current minima and minimum within-cell peaks of certified lower bounds.

    ONS, EB and Static settle the same exact locked rate on the first draw.
    ONS and EB use binary64 for feedback and for subsequent actions.
    Trace arrays show the optimizer states. initial_rate gives the exact
    first action whenever a validation scale is supplied.
    With no locked SD, return just the original ONS path. With a locked SD,
    ons_only skips the other five paths while preserving ONS initialization.
    With enclosures=True append upper screens for the same two lower-bound
    statistics. These screens must never be used as approval evidence.
    trace(record) receives a detached record per cell. Stake and factor
    intervals use the penultimate axis for lower and upper endpoints.
    """
    if not isinstance(design,Design) or design.c not in (F(1,2),F(19,20)):
        raise ValueError("benchmark cap must be 1/2 or 19/20")
    if static_cap is None:
        static_cap = design.c
    if static_cap != design.c:
        raise ValueError("static cap must match the design cap")
    if trace is not None and not callable(trace):
        raise TypeError("trace must be callable")
    a = _binary64(cells)
    if trace is not None:
        a = a.copy()
    if a.ndim!=3 or a.shape[1:]!=(2,design.n) or not len(a):
        raise ValueError("one interval per draw and cell required")
    if not np.isfinite(a).all() or np.any(a[:,0]>a[:,1]) or np.any(a[:,1]>1):
        raise ValueError("invalid normalized scores")
    full = proxy_sd is not None and not ons_only
    if not design.precision_sufficient:
        raise ArithmeticError("rational design precision insufficient")
    if not 0 < float(design.alpha) < 1:
        raise ArithmeticError("level outside binary64 range")
    rate, initial = _initial_state(design, proxy_sd)
    radii = _parameters(design.alpha,design.beta,design.digits)
    cap,static = _bracket(design.c),_bracket(rate if rate is not None else F(0))
    current = peak = upper_current = upper_peak = None
    actions = np.empty((2 if full else 1,design.n))
    level = -np.log(float(design.alpha))
    for cell,(l,h) in enumerate(a):
        args = (l,h,design.m,radii,level,static,full,cap,initial)
        stakes = np.zeros((2,2,design.n)) if trace is not None and full else None
        with np.errstate(over="ignore",under="ignore"):
            val = (_cell(*args,False,actions) if stakes is None
                   else _cell(*args,False,actions,stakes))
            upper = _cell(*args,True,actions)
            before = val.copy() if trace is not None else None
            refined = _refine(design,l,h,actions,rate,val,upper)
        if not np.isfinite(val).all():
            raise ArithmeticError("use rational account on overflowing streams")
        peak_cell = np.maximum.accumulate(np.maximum(val,1.),axis=1)
        current = val if current is None else np.minimum(current,val)
        peak = peak_cell if peak is None else np.minimum(peak,peak_cell)
        if enclosures or trace is not None:
            high = np.maximum.accumulate(np.maximum(upper,1.),axis=1)
        if enclosures:
            upper_current = upper if upper_current is None else np.minimum(upper_current,upper)
            upper_peak = high if upper_peak is None else np.minimum(upper_peak,high)
        if trace is not None:
            record = dict(cell=cell,modes=MODES[:len(val)],scores=np.stack((l,h)),
                          lower_before=before,lower=val.copy(),upper=upper.copy(),
                          refined=refined,peak_lower=peak_cell.copy(),peak_upper=high.copy(),
                          ons=actions[0].copy())
            if rate is not None:
                record["initial_rate"] = rate
            if full:
                _trace_bets(record,actions,stakes,rate,cap)
            trace(record)
    if enclosures:
        return current,peak,upper_current,upper_peak
    return current,peak


def resolve_family_value(design, cells, row, look, *, peaks, proxy_sd=None):
    """Recheck a disputed family look on the original normalized cells.

    Supply the original candidate's locked normalized proxy_sd. Keep the full
    design horizon for EB and use only the prefix ending at the zero-based look.
    """
    if row not in (0,1,2,4) or not 0 <= look < design.n:
        raise ValueError("invalid family account or look")
    rate, initial = _initial_state(design, proxy_sd)
    values = []
    for lo,hi in cells:
        actions = None
        if row in (0,1):
            actions = np.empty((2,design.n))
            # Pad unseen observations with zeros to retain the EB horizon.
            prefix = np.zeros(design.n)
            prefix[:look+1] = hi[:look+1]
            with np.errstate(over="ignore",under="ignore"):
                _cell(prefix,prefix,design.m,_parameters(design.alpha,design.beta,design.digits),
                      -np.log(float(design.alpha)),(0.,0.),True,_bracket(design.c),
                      initial,False,actions)
        path = _rational_prefixes(design,lo,hi,actions,rate,row,look)
        if peaks:
            values.append(max(F(1),max(path)))
        else:
            values.append(next(value for i,value in enumerate(path) if i==look))
    return min(values)


def matched_peaks(cells,cap,proxy_sd,*,trace=None):
    """Same settlement, pilot and feedback rules as the full shared-cap arm."""
    a = _binary64(cells)
    if a.ndim!=3 or a.shape[1]!=2 or a.shape[2]<2 or cap not in (.5,.95) or proxy_sd is None:
        raise ValueError("invalid paired replay")
    n = a.shape[2]
    c = F(str(cap))
    plan = Design(n,n//2,F(1,20),F(1,5),c=c,digits=16)
    return cover_paths(plan,a,proxy_sd=proxy_sd,static_cap=c,trace=trace)[1][[0,1,5]]
