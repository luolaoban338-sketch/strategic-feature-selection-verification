"""End-to-end Stage II experiments. All tables are computed from split-level rows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import lru_cache, partial
from itertools import combinations
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from run_benchmark import SEED, SPLITS, TOTAL, add_options, validate_options

import numpy as np
from scipy.special import ndtr, stdtrit
from scipy.optimize import brentq

from strategic_rc import multiple_test as mt
from strategic_rc.cover import CoverAccount
from strategic_rc.history import Design
from strategic_rc.continuum import OffsetRectangle
from strategic_rc.exact import ExactSegment
from strategic_rc.search import RidgePath
from strategic_rc.preprocessing import LockedClip
from strategic_rc.selection import KAPPA, certifiable_candidates, rank_for_budget, _score_profile as score_profile
from strategic_rc.stream_batch import score_cover, resolve_family_value, MODES

NOISE = ["Gaussian", "t2.2", "t3", "t5", "Lognormal", "Pareto"]
REAL = ["hcc", "credit", "acs"]
CAP = F(19,20)
PUBLIC_4K = ["credit","acs"]
PUBLIC_BUDGETS = [2000,4000]
BUDGET = [250, 500, 1000, 2000, 4000, 8000]
RADII = [.125, .25, .375, .5, .75, 1, 1.5, 2, 3, 4, 8, 16, 32]
GRID = [0., .02, .1, .25, .5, 1., 2.]
EPS, ALPHA, N, NT = F(1,100), F(1,20), 2000, 512
PROCS = ("fixed_sequence", "fallback", "holm", "e_holm")


def copula(rng, n, d):
    return 2 * ndtr(.5*rng.normal(size=(n,1)) + np.sqrt(.75)*rng.normal(size=(n,d))) - 1


def sample(rng, n, d, noise):
    x = copula(rng, n, d)
    if noise[0] == "t":
        nu = float(noise[1:])
        z = rng.standard_t(nu,n)*np.sqrt(1-2/nu)
    elif noise == "Lognormal":
        a = np.exp(1.2**2)
        z = (rng.lognormal(0,1.2,n)-np.sqrt(a))/np.sqrt(a*(a-1))
    elif noise == "Pareto":
        p = 2.5
        z = (rng.pareto(p,n)-1/(p-1))*(p-1)*np.sqrt((p-2)/p)
    else:
        assert noise == "Gaussian"
        z = rng.normal(size=n)
    truth = np.zeros(d)
    truth[:4] = [.8, 1.2, -.42, .2]
    return x, x@truth + .45*z, truth


@lru_cache(None)
def public(path, name):
    with np.load(Path(path)/(name+".npz"), allow_pickle=False) as a:
        return dict(a)


@lru_cache(None)
def design(n,digits=16,cap=CAP):
    return Design(n,n//2,ALPHA,F(1,5),c=cap,digits=digits)


def fingerprint(*arrays):
    """Stable order-sensitive ID for a model or the paid-stream design."""
    h = hashlib.sha256()
    for a in arrays:
        v = np.asarray(a,dtype="<f8")
        h.update(str(v.shape).encode("ascii"))
        h.update(v.tobytes(order="C"))
    return h.hexdigest()


def matched_arms(n, cells, sd, *, native_peaks=None):
    """Settle both caps on one precomputed cover. No validation or fitting here."""
    for cap in (F(1,2), CAP):
        if cap == CAP and native_peaks is not None:
            peaks = native_peaks
        elif cells is not None:
            _, peaks = CoverAccount.replay(design(n,cap=cap),cells[:,:,:n],
                                           proxy_sd=sd,static_cap=cap)
        for j,method in enumerate(MODES):
            hit = first(peaks[j]>=20) if cells is not None else None
            yield float(cap),method,bool(hit),(hit or n) if cells is not None else 0


def first(signal):
    return int(signal.argmax())+1 if signal.any() else None


def family(curr, peaks, proc, *, screens=None, resolve=None):
    """First nonempty decision, including all simultaneous rejections.

    All four rules are monotone in the evidence. Upper screens can request
    a prefix recheck but only certified lower bounds enter the decision.
    """
    curr, peaks = np.asarray(curr), np.asarray(peaks)
    if (curr.ndim!=2 or not all(curr.shape) or curr.shape!=peaks.shape or
            not np.isfinite(curr).all() or not np.isfinite(peaks).all() or
            np.any(curr<0) or np.any(peaks<1) or np.any(peaks<curr)):
        raise ValueError("invalid current or peak evidence")
    m = len(curr)
    if (screens is None) != (resolve is None):
        raise ValueError("upper screens require a lower-bound resolver")
    use_peaks = proc!="e_holm"
    observed = peaks if use_peaks else curr
    high = observed if screens is None else np.asarray(screens[int(use_peaks)])
    if high.shape!=observed.shape or not np.all(high>=observed):
        raise ValueError("upper screen must enclose every reported lower bound")
    if proc == "fixed_sequence":
        possible = high[0] >= 20
    elif proc == "holm":
        possible = high.max(0) >= 20*m
    elif proc == "fallback":
        # Initial weights 1/2 at head, rest split equally. Forward to next.
        weights = [F(1)] if m == 1 else [F(1,2)] + [F(1,2*(m-1))]*(m-1)
        graph = [[int(j==i+1) for j in range(m)] for i in range(m)]
        possible = (high >= np.array([float(20/w) for w in weights])[:,None]).any(0)
    elif proc=="e_holm":
        possible = high.max(0) >= 20
    else:
        raise ValueError("unknown procedure")

    def decide(values):
        if not use_peaks:
            return mt.e_holm(values,ALPHA)
        opts = (weights,graph) if proc == "fallback" else ()
        return getattr(mt,proc)(tuple(1/z for z in values),ALPHA,*opts)

    for i in np.flatnonzero(possible):
        lower = tuple(map(F,observed[:,i]))
        take = decide(lower)
        if screens is not None:
            # Above this value even the smallest initial weight passes.
            # Capping for this comparison also handles an infinite upper screen.
            upper = tuple(F(min(40*m,z)) for z in high[:,i])
            if take != decide(upper):
                revised = tuple(max(z,resolve(k,int(i),use_peaks)) for k,z in enumerate(lower))
                for k,z in enumerate(revised):
                    if np.isfinite(high[k,i]) and z>F(high[k,i]):
                        raise ArithmeticError("rechecked evidence exceeds the upper screen")
                take = decide(revised)
        if take:
            return take, int(i)+1
    return (), curr.shape[1]


def eval_risk(resid, shift, var=0.):
    return max(float(np.mean((resid+t)**2))+var for t in (0,shift))


def reference_diagnostics(pool,b0,van,minimax,test_risk,population=None,endpoint=None,*,oracle=None):
    """Offline references only. The same validation minimizer passes the
    worst-risk constraint iff a feasible fit exists, since b0 is immutable.
    Oracle information never enters the queue, stakes or approval rules.
    """
    ok = minimax(van) < (1+float(EPS))*minimax(b0)
    deployed = van if ok else b0
    target = population if population is not None else test_risk
    record = dict(gated_selected=int(ok),gated_W=test_risk(deployed),
                  gated_error=int(ok and target(deployed)>=(1+float(EPS))*target(b0)),
                  oracle_endpoint=None,oracle_worst=None)
    if oracle is not None:
        record.update(oracle_endpoint=oracle[0],oracle_worst=oracle[1])
    elif population is not None:
        options = [b0,*pool]
        record.update(oracle_endpoint=min(map(endpoint,options)),
                      oracle_worst=min(map(population,options)))
    return record


def location_tests(r, delta):
    """Heuristic: replace the mean cross term in the sample contrast."""
    n = len(r)
    critical = stdtrit(n-1,.95)/np.sqrt(n)
    tests = {k:True for k in ("Student","Triple","Huber")}
    j = np.arange(n)
    for d in delta:
        fixed = d*d-.01*r*r
        cross = 2*r*d
        z = fixed+cross
        triple = np.sort(cross)@(6.*j*(n-1-j))/(n*(n-1)*(n-2))
        h = max(1e-12, .5*cross.std())
        huber = brentq(lambda a: np.clip(cross-a,-h,h).mean(),cross.min(),cross.max())
        for k,v in zip(tests, (cross.mean(),triple,huber)):
            tests[k] &= bool(fixed.mean()+v+critical*z.std(ddof=1)<0)
    return tests


def _grid_risks(x, y, pool, shifts):
    """Endpoint maximum and midpoint risks via a common second-moment matrix."""
    gram = x.T @ x / len(y)
    base = (np.sum((pool @ gram) * pool, axis=1)
            - 2 * (pool @ (x.T @ y / len(y))) + (y @ y) / len(y))
    mean = pool @ x.mean(axis=0) - y.mean()
    return (base + np.maximum(0., shifts*(2*mean + shifts)),
            base + shifts*(mean + .25*shifts))


def _subsets(fixed, d):
    """Keep the reference terms and include each nonempty optional subset."""
    return sorted(tuple(range(fixed)) + s for size in range(1, d-fixed+1)
                  for s in combinations(range(fixed, d), size))


def _proxy_sd(q):
    return max(q.score_std/float(q.model.U), 1e-12)


def one(spec, *, seed=SEED, splits=SPLITS):
    name, noise, d, rep, path = spec
    synth = name == "synthetic"
    extended = synth and d==20 and noise in ("Gaussian","t3","Lognormal")
    budgets = BUDGET if extended else PUBLIC_BUDGETS if name in PUBLIC_4K else [N]
    nmax = max(budgets)
    rng = np.random.default_rng([seed,rep,d,NOISE.index(noise) if synth else 10+REAL.index(name)])
    if synth:
        x,y,truth = sample(rng, NT+512+nmax+1600,d,noise)
        if len(np.unique(x[:,0]))!=len(x):
            raise ArithmeticError("check for duplicate features")
        core = [0]
        g = np.eye(d)
        g[0,0] = 0.
    else:
        data = public(path,name)
        take = rng.permutation(len(data["y"]))
        x,y,groups = (data[k][take] for k in ("X","y","group"))
        d = x.shape[1]
        tr = x[:NT]
        x = (2/np.pi)*np.arctan((x-tr.mean(0))/np.maximum(tr.std(0),1e-12))
        y = (y-y[:NT].mean())/y[:NT].std()
        g = data["G"]
        core = np.flatnonzero(~data["manipulable"])[:2].tolist()
        if len(np.unique(x,axis=0)) != len(x):
            raise ValueError("duplicate transformed row")
    if not core or not np.all(g[core]==0):
        raise ValueError("invalid immutable reference")
    clip = (LockedClip((-1,)*d,(1,)*d) if synth else
            LockedClip.fit(x[:NT], q=(0.,1.), expansion=.05))
    x = clip.transform(x)
    raw = np.column_stack([np.ones(NT),x[:NT,core]])
    ref = RidgePath(raw,y[:NT]).direct(range(len(core)+1),.02)
    corr = abs(x[:NT].T@(y[:NT]-raw@ref))
    order = [int(i) for i in np.argsort(-corr,kind="stable") if i not in core]
    if not synth and not np.any(np.diag(g)[order[:8]]):
        order[7] = next(i for i in order if g[i,i]>0)
    idx = core+order[:8]
    k = len(idx)+1
    g = g[np.ix_(idx,idx)]
    g = np.pad((g+g.T)*.1/max(1e-12,np.diag(g).max()),((1,0),(1,0)))
    x = np.column_stack([np.ones(len(x)),x[:,idx]])
    b0 = np.pad(ref, (0,k-len(ref)))
    lo = (1,)+tuple(clip.lower[i] for i in idx)
    hi = (1,)+tuple(clip.upper[i] for i in idx)
    end = tuple(tuple(map(F,row)) for row in g)
    start = ((0,)*k,)*k
    baseline = tuple(map(F,b0))
    options = dict(baseline=baseline,epsilon=EPS,lower=lo,upper=hi,start=start,end=end)
    subsets = _subsets(len(ref), k)
    pool = RidgePath(x[:NT],y[:NT]).grid(subsets,GRID)
    shifts = np.sum((pool @ g) * pool, axis=1)
    val = slice(NT,NT+512)
    test = slice(val.stop+nmax,None)
    if len(y) <= test.start:
        raise ValueError("insufficient rows for a disjoint test set")
    rows = []
    common = dict(dataset=name,rep=rep,noise=noise,d=d)

    def fit(nval,budget,scores=None):
        selection = slice(NT,NT+nval)
        if scores is None:
            scores,_ = _grid_risks(x[selection],y[selection],pool,shifts)
        return certifiable_candidates(
            x[:NT],y[:NT],x[selection],y[selection],subsets=subsets,
            penalties=GRID,taus=RADII,budget=budget,c=CAP,alpha=ALPHA,
            _grid=(pool,scores),**options)

    scores,mid = _grid_risks(x[val],y[val],pool,shifts)
    nom = pool[mid.argmin()]
    van = pool[scores.argmin()]
    vanilla = ExactSegment(tuple(map(F,van)),**options)
    candidates = fit(512,N,scores)
    queues = {n:rank_for_budget(candidates,n)[:4] for n in budgets}
    split_qs = [(t,fit(t,TOTAL-t)[:4]) for t in splits] if extended else []
    # All fits and orders are now locked, including the split-specific queues.
    if synth:
        cov = 2/np.pi*np.arcsin(.125)

    def risk(b, scale=1., group=None, population=True, *, endpoint=False):
        u = scale*(b@g@b)
        if synth and population:
            e = -truth.copy()
            e[idx] += b[1:]
            variance = .45**2+(1/3-cov)*(e@e)+cov*e.sum()**2
            return (b[0]+u)**2+variance if endpoint else eval_risk(b[0],u,variance)
        v = x[test]@b-y[test]
        return eval_risk(v if group is None else v[groups[test]==group],u)

    def minimax(b):
        return eval_risk(x[val]@b-y[val],b@g@b)
    w0 = risk(b0)
    w0test = risk(b0,population=False)
    test_scores,_ = _grid_risks(x[test],y[test],pool,shifts)
    best = min(w0test,risk(pool[test_scores.argmin()],population=False))
    best_pop = oracle = None
    if synth:
        errors = np.tile(-truth,(len(pool),1))
        errors[:,idx] += pool[:,1:]
        variance = .45**2+(1/3-cov)*np.sum(errors**2,axis=1)+cov*errors.sum(axis=1)**2
        endpoint = (pool[:,0]+shifts)**2 + variance
        worst = np.maximum(endpoint,pool[:,0]**2+variance)
        # Re-evaluate the extremizers with the same arithmetic as reported
        # risks, including Vanilla to preserve the ordering at exact ties.
        best_pop = min(w0,risk(van),risk(pool[worst.argmin()]))
        oracle = min(best_pop,risk(pool[endpoint.argmin()],endpoint=True)),best_pop
    refs = reference_diagnostics(pool,b0,van,minimax,partial(risk,population=False),
                                 risk if synth else None,oracle=oracle)

    @lru_cache(None)
    def stream_id(start,n):
        return fingerprint(x[start:start+n],y[start:start+n])

    def candidate_id(b):
        return fingerprint(idx,g,b0,b)

    def emit(block,method,b,ok,spent,n=N,*,bad=None,**more):
        out = b if ok else b0
        w = risk(out)
        unsafe = bool(w >= 1.01*w0)
        vanilla_arm = method.startswith("Vanilla-") or method in ("Nominal","Minimax")
        cert_queue = more["split_queue"] if block=="split" else len(queues[n])
        count = 1 if vanilla_arm else cert_queue
        start = NT+TOTAL-n if block=="split" else val.stop
        cid = candidate_id(b) if count and (not block.startswith("family") or ok) else None
        test_w = risk(out,population=False)
        row = dict(**common,block=block,method=method,n=n,error=int(ok and unsafe) if bad is None else int(bad),
                   W=test_w,population_W=w if synth else None,
                   candidate_W=test_w if ok else risk(b,population=False),cert_queue=cert_queue,
                   recovery=100*(w0test-test_w)/(w0test-best) if w0test-best>1e-10 else None,
                   pop_recovery=100*(w0-w)/(w0-best_pop) if synth and w0-best_pop>1e-10 else None,
                   reference_test=w0test,
                   valid=100*int(ok and not unsafe),approved=100*int(ok),labels=spent,
                   paid=100*spent/n,reference=w0,best=best,queue=count,
                   candidate_id=cid,stream_id=stream_id(start,n),**more)
        rows.append(row)
        if name=="acs" and block=="main":
            for code in (41,53):
                for factor in (1.,1.1):
                    a = float(np.mean((x[test][groups[test]==code]@out-y[test][groups[test]==code]+factor*(out@g@out))**2))
                    r = risk(b0,factor,code)
                    rows.append(dict(**common,block="state",method=method,group=code,
                                     scale=factor,W=a,error=int(ok and a>=1.01*r),reference=r))
    stream = slice(val.stop,val.stop+nmax)
    xv,yv = x[stream],y[stream]
    vvals = score_cover(vanilla,xv,yv,4)
    vstd = score_profile(x[val]@van-y[val],float(vanilla._dd),
                         x[val]@b0-y[val],0.,float(EPS))[1]
    van_sd = max(vstd/float(vanilla.U),1e-12)
    cache = {}

    def cover(q,n):
        key = q.proposal.coefficients
        if key not in cache:
            cache[key] = score_cover(q.model,xv,yv,4)
        return cache[key][:,:,:n]

    for n in budgets:
        report = n==N or name in PUBLIC_4K
        block = "main" if n==N else "main_4k"
        qs = queues[n]
        plan = design(n)
        _,vp = CoverAccount.replay(plan,vvals[:,:,:n],proxy_sd=van_sd)
        if report:
            emit(block,"Nominal",nom,True,0,n)
            emit(block,"Minimax",van,True,0,n,**refs)
            for j in (0,2):
                hit = first(vp[j]>=20)
                emit(block,"Vanilla-"+MODES[j],van,bool(hit),hit or n,n,U=float(vanilla.U),
                     proxy_sd=van_sd,cap=float(CAP))

        b = np.array(qs[0].proposal.coefficients) if qs else b0
        diagnostic = {}
        cells = cert_sd = peak = None
        if qs:
            q = qs[0]
            cert_sd = _proxy_sd(q)
            diagnostic = dict(U=float(q.model.U),D=float(q.D),tau=float(q.tau),required=q.n_req,
                              n_eff=q.n_eff,gap=q.gap,safe=int(risk(b)<1.01*w0))
            cells = cover(q,n)
            primary = CoverAccount.replay(plan,cells,proxy_sd=cert_sd,enclosures=report)
            peak = primary[1]
        if report:
            checks = (location_tests(xv[:n]@b0-yv[:n],[xv[:n]@(b-b0)+t for t in (0,b@g@b)])
                      if qs else {"Student":False,"Triple":False,"Huber":False})
            for method,ok in checks.items():
                emit(block,method,b,ok,n if qs else 0,n)
        for j,method in enumerate(MODES):
            hit = first(peak[j]>=20) if qs else None
            for target in ([block] if report else [])+(["power"] if extended else []):
                emit(target,method,b,bool(hit),(hit or n) if qs else 0,n,
                     proxy_sd=cert_sd,cap=float(CAP),**diagnostic)
        for prefix,coef,values,sd,U,peaks in (("",b,cells,cert_sd,diagnostic.get("U"),peak),
                                              ("Vanilla-",van,vvals,van_sd,float(vanilla.U),vp)):
            for cap,method,ok,spent in matched_arms(n,values,sd,native_peaks=peaks):
                emit("fair",prefix+method,coef,ok,spent,n,U=U,cap=cap,proxy_sd=sd)
                if extended and n>=2000 and method in ("ONS-Raw","EB-Raw","Naive-E"):
                    rows.append(dict(rows[-1],block="matched"))

        if report or (extended and n==4000):
            for parts in ([0,1,2,4,8,16] if synth else [0]):
                hit = width = None
                if qs:
                    if parts==4:
                        bounds = cells
                        hit = first(peak[0]>=20)
                    else:
                        bounds = score_cover(q.model,xv[:n],yv[:n],parts or 1,
                                             points=None if parts else [0,1])
                        _,p = CoverAccount.replay(plan,bounds,proxy_sd=cert_sd,ons_only=True)
                        hit = first(p[0]>=20)
                    width = float(np.mean(bounds[:,1]-bounds[:,0])*float(q.model.U))
                if not parts and report:
                    emit(block,"Endpoint",b,bool(hit),(hit or n) if qs else 0,n,
                         proxy_sd=cert_sd,cap=float(CAP))
                if synth:
                    emit("parts","Segment",b,bool(hit),(hit or n) if qs else 0,n,
                         parts=parts,width=width,proxy_sd=cert_sd,cap=float(CAP))

            if synth:
                # Embed two independent PSD shifts in an outer rectangle.
                rect_sd = None
                if qs:
                    u = q.model._dd
                    a = q.model.candidate[1]**2/20
                    r = baseline[1]**2/20
                    rect = OffsetRectangle(q.model.candidate,baseline,EPS,lo,hi,(0,u+a),(0,r))
                    rv,rv0 = x[val]@b-y[val],x[val]@b0-y[val]
                    # After centering the contrast is affine in both offsets.
                    std = max(np.std((rv+i)**2-1.01*(rv0+j)**2)
                              for i in (0.,float(u+a)) for j in (0.,float(r)))
                    rect_sd = max(float(std)/float(rect.U),1e-12)

                    def rect_risk(t,s):
                        return (risk(b,0)-b[0]**2+(b[0]+s*float(u)+t*float(a))**2
                                -1.01*(w0-b0[0]**2+(b0[0]+t*float(r))**2))
                    worst = -np.inf
                    for s in (0,1):
                        A = float(a*a-(1+EPS)*r*r)
                        B = rect_risk(1,s)-rect_risk(0,s)-A
                        ts = [0,1]+([-B/(2*A)] if A<0 and 0<B<-2*A else [])
                        worst = max(worst,max(rect_risk(t,s) for t in ts))
                for parts in (1,2,4,8):
                    hit = width = None
                    if qs:
                        z = score_cover(rect,xv[:n],yv[:n],parts)
                        p = CoverAccount.replay(plan,z,proxy_sd=rect_sd,ons_only=True)[1]
                        hit = first(p[0]>=20)
                        width = float(np.mean(z[:,1]-z[:,0])*float(rect.U))
                    rows.append(dict(**common,block="parts",n=n,method="Rectangle",parts=parts,
                                     width=width,error=int(bool(hit) and worst>=0),
                                     approved=100*int(bool(hit)),labels=(hit or n) if qs else 0,
                                     cap=float(CAP),proxy_sd=rect_sd,queue=len(qs),
                                     candidate_id=candidate_id(b) if qs else None,
                                     stream_id=stream_id(val.stop,n)))

        if report:
            family_block = "family" if n==N else "family_4k"
            queue_cells = [cover(alt,n) for alt in qs]
            queue_sd = [_proxy_sd(alt) for alt in qs]
            queue_paths = [primary] if qs else []
            for bounds,sd in zip(queue_cells[1:],queue_sd[1:]):
                queue_paths.append(CoverAccount.replay(plan,bounds,enclosures=True,proxy_sd=sd))
            queue_ids = [candidate_id(q0.proposal.coefficients) for q0 in qs]
            nulls = [i for i,q0 in enumerate(qs) if risk(np.array(q0.proposal.coefficients))>=1.01*w0]
            for j in (0,1,2,4):
                if qs:
                    cs,ps,uc,up = (np.array([z[t][j] for z in queue_paths]) for t in range(4))
                    def resolve(k,i,use_peaks,row=j):
                        return resolve_family_value(plan,queue_cells[k],row,i,
                                                    peaks=use_peaks,proxy_sd=queue_sd[k])
                for method in PROCS:
                    decisions,paid = (family(cs,ps,method,screens=(uc,up),resolve=resolve)
                                      if qs else ((),0))
                    approved = [qs[i].proposal for i in decisions]
                    choice = np.array(min(approved,key=lambda a:a.score).coefficients) if approved else b0
                    emit(family_block,method,choice,bool(approved),paid,n,
                         bad=any(i in nulls for i in decisions),account=MODES[j],
                         queue_ids=json.dumps(queue_ids),null_indices=json.dumps(nulls),
                         rejected_indices=json.dumps(decisions),cap=float(CAP))

    for t,queue in split_qs:
        n = TOTAL-t
        stream2 = slice(NT+t,NT+TOTAL)
        hit = sd = None
        if queue:
            m = queue[0].model
            sd = _proxy_sd(queue[0])
            interval = score_cover(m,x[stream2],y[stream2],4)
            p = CoverAccount.replay(design(n),interval,proxy_sd=sd,ons_only=True)[1]
            hit = first(p[0]>=20)
        emit("split","ONS-Raw",np.array(m.candidate,float) if queue else b0,
             bool(hit),(hit or n) if queue else 0,n,ratio=t/TOTAL,split_queue=len(queue),
             proxy_sd=sd,cap=float(CAP))
    return rows


def scaling(rep, *, seed=SEED):
    rows = []
    for d in (20,50,150,300):
        rng = np.random.default_rng([seed+1,rep,d])
        x,y,_ = sample(rng,2524,d,"Gaussian")
        def objective(b):
            return eval_risk(x[512:1024]@b-y[512:1024],.2*(b[1:]@b[1:]))
        subsets = [tuple(i for i in range(d) if i!=a) for a in range(min(16,d))]
        for engine in ("Schur","Direct"):
            tic = perf_counter()
            path = RidgePath(x[:512],y[:512])
            if engine=="Schur":
                shortlist = []
                for p in (.02,.1,.5):
                    shortlist.append((min(subsets,key=lambda s:objective(path.schur(s,p))),p))
                fit = min((path.select([s],[p],objective) for s,p in shortlist),key=lambda a:a.score)
            else:
                fit = path.select(subsets,[.02,.1,.5],objective)
            ms = 1000*(perf_counter()-tic)
            b = np.array(fit.coefficients)
            w = eval_risk(x[1024:]@b-y[1024:],.2*(b[1:]@b[1:]))
            rows.append(dict(block="scale",method=engine,d=d,rep=rep,ms=ms,W=w,score=fit.score,
                             match=int(fit==reference) if engine=="Direct" else None))
            reference = fit
    return rows



def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def put(path, val):
    path.write_text(json.dumps(val, indent=2, allow_nan=False)+"\n", encoding="utf8")


def speed():
    rows = []
    z = np.linspace(.001,-.002,4000)
    bounds = np.array([[z,z]])
    for digits in (16,20,40):
        plan = design(4000,digits)
        for rep in range(-1,25):
            tic = perf_counter()
            cur,peak = CoverAccount.replay(plan,bounds,proxy_sd=.025)
            ms = (perf_counter()-tic)*1000
            if rep>=0:
                rows.append(dict(block="timing",rep=rep,digits=digits,ms=ms,
                                 sufficient=plan.precision_sufficient,terminal=cur[2,-1]))
        scores = [((F(float(t)),F(float(t))),) for t in z]
        for rep in range(3):
            acc = CoverAccount(plan,1,1)
            tic = perf_counter()
            for row in scores:
                if acc.observe(row).done:
                    break
            rows.append(dict(block="rational",rep=rep,digits=digits,
                             ms=(perf_counter()-tic)*1000,sufficient=plan.precision_sufficient,
                             terminal=float(acc.state.peaks[0]),labels=acc.state.labels))
    return rows


def run(args):
    import calibration
    import numba
    import scipy
    from importlib.metadata import version
    out = args.out.resolve()
    data = args.data.resolve()
    if (out.is_relative_to(ROOT) or out.is_relative_to(data) or
            any((p/k).exists() for p in out.parents
                for k in ("protocol.json","receipt.json","trials.csv","paired.csv"))):
        raise ValueError("use a new run directory outside the repository, inputs and prior runs")
    sources = [*sorted((ROOT/"src"/"strategic_rc").glob("*.py")),Path(__file__).resolve(),
               Path(calibration.__file__).resolve(),ROOT/"scripts"/"download_data.py",
               ROOT/"scripts"/"run_benchmark.py",ROOT/"scripts"/"plot_stage2.py",
               ROOT/"scripts"/"summarize_stage2.py",ROOT/"notebooks"/"Stage_II.ipynb",
               ROOT/"requirements.txt",ROOT/"requirements-advanced.txt",ROOT/"constraints-stage2.txt"]
    inputs = {k:digest(data/(k+".npz")) for k in REAL}
    metadata = {k:digest(data/(k+".json")) for k in REAL}
    for k in REAL:
        if inputs[k] != json.loads((data/(k+".json")).read_text("utf8"))["sha256"]:
            raise ValueError("Input hash mismatch")
    reps = 192
    jobs = [("synthetic",z,d,r,str(data)) for d in (20,50,150) for z in NOISE for r in range(reps)]
    jobs += [(k,"observed",0,r,str(data)) for k in REAL for r in range(reps)]
    plan = dict(seed=args.seed,calibration_seed=args.calibration_seed,split_total=TOTAL,training=NT,
                validation=512,verification=N,eps=float(EPS),alpha=float(ALPHA),
                budgets=BUDGET,split_validation=args.splits,radii=RADII,penalties=GRID,noise=NOISE,
                reps=reps,calibration=4096,scaling=32,jobs=len(jobs),workers=args.workers,
                data=inputs,metadata=metadata,common_caps=[.5,.95],accounts=MODES,
                reference_diagnostics=True,native_cap=float(CAP),kappa=KAPPA,m0=16,
                public_4k=PUBLIC_4K,public_budgets=PUBLIC_BUDGETS,
                public_clipping=dict(q=[0.,1.],expansion=.05),supports=255,
                packages={k:version(k) for k in ("numpy","scipy","numba","llvmlite","pandas","matplotlib")},
                sources={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                versions=[platform.python_version(),np.__version__,scipy.__version__,numba.__version__])
    out.mkdir(exist_ok=False,parents=True)
    put(out/"protocol.json",plan)
    tic = perf_counter()
    times = speed()
    counts = {}
    extra = []
    def save(name,it,fair_file=None):
        fair_writer = None
        with (out/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            writer = None
            for j,batch in enumerate(it):
                if name=="trials":
                    fair_batch = [r for r in batch if r["block"]=="fair"]
                    if fair_batch:
                        if fair_writer is None:
                            fair_writer = csv.DictWriter(fair_file,sorted(fair_batch[0]))
                            fair_writer.writeheader()
                        fair_writer.writerows(fair_batch)
                        counts["fair"] = counts.get("fair",0)+len(fair_batch)
                    extra.extend(row for row in batch if row["block"]=="matched" or
                                 (row["block"]=="parts" and row["n"]==4000))
                    batch = [row for row in batch if row["block"] not in ("matched","fair") and
                             not (row["block"]=="parts" and row["n"]==4000)]
                if writer is None:
                    keys = sorted(set().union(*(r.keys() for r in batch)))
                    if name=="trials":
                        keys = sorted(set(keys)|set("account scale group ratio split_queue parts width safe gap required U D tau n_eff proxy_sd cap cert_queue candidate_W".split()))
                    writer = csv.DictWriter(f,keys)
                    writer.writeheader()
                writer.writerows(batch)
                counts[name] = counts.get(name,0)+len(batch)
                if j%500==0:
                    print(name,j,round(perf_counter()-tic,1),flush=True)
    save("speed",[times])
    with ProcessPoolExecutor(args.workers) as ex:
        trial = partial(one,seed=args.seed,splits=tuple(args.splits))
        calibrate = partial(calibration.run,seed=args.calibration_seed)
        with (out/"fair.csv").open("x",encoding="utf8",newline="") as fair_file:
            save("trials",ex.map(trial,jobs,chunksize=4),fair_file)
        save("calibration",ex.map(calibrate,range(plan["calibration"]),chunksize=8))
    save("paired",[extra])
    save("scaling",map(partial(scaling,seed=args.seed),range(plan["scaling"])))
    if any(digest(ROOT/p)!=h for p,h in plan["sources"].items()):
        raise RuntimeError("source changed during run")
    for ext,ref in ((".npz",inputs),(".json",metadata)):
        if any(digest(data/(k+ext))!=h for k,h in ref.items()):
            raise RuntimeError("input changed during run")
    put(out/"receipt.json",dict(seconds=perf_counter()-tic,rows=counts,
                               sha256={p.name:digest(p) for p in out.iterdir() if p.is_file()}))
    print(counts,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--data",type=Path,required=True)
    add_options(cli)
    args = cli.parse_args()
    validate_options(cli,args)
    run(args)
