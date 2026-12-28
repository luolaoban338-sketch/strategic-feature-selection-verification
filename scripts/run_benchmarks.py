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
from strategic_rc.selection import certifiable_candidates
from strategic_rc.stream_batch import score_cover, MODES

NOISE = ["Gaussian", "t2.2", "t3", "t5", "Lognormal", "Pareto"]
REAL = ["hcc", "credit", "acs"]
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
def design(n,digits=16):
    return Design(n,n//2,ALPHA,F(1,5),digits=digits)


def first(signal):
    return int(signal.argmax())+1 if signal.any() else None


def family(curr, peaks, proc):
    """Stop at the first nonempty decision. Exact arithmetic near the boundary."""
    m = len(curr)
    if proc == "fixed_sequence":
        possible = peaks[0] >= 20
    elif proc == "holm":
        possible = peaks.max(0) >= 20*m
    elif proc == "fallback":
        # Initial weights 1/2 at head, rest split equally. Forward to next.
        weights = [F(1)] if m == 1 else [F(1,2)] + [F(1,2*(m-1))]*(m-1)
        graph = [[int(j==i+1) for j in range(m)] for i in range(m)]
        possible = (peaks >= np.array([float(20/w) for w in weights])[:,None]).any(0)
    else:
        assert proc == "e_holm"
        possible = curr.max(0) >= 20+np.maximum(0,20-curr).sum(0)-1e-10
    for i in np.flatnonzero(possible):
        if proc == "e_holm":
            take = mt.e_holm(tuple(map(F,curr[:,i])), ALPHA)
        else:
            p = tuple(1/F(z) for z in peaks[:,i])
            opts = (weights,graph) if proc == "fallback" else ()
            take = getattr(mt,proc)(p,ALPHA,*opts)
        if take:
            return take, int(i)+1
    return (), curr.shape[1]


def eval_risk(resid, shift, var=0.):
    return max(float(np.mean((resid+t)**2))+var for t in (0,shift))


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


def one(spec, *, seed=SEED, splits=SPLITS):
    name, noise, d, rep, path = spec
    synth = name == "synthetic"
    extended = synth and d==20 and noise in ("Gaussian","t3","Lognormal")
    nmax = 8000 if extended else N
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
    x = LockedClip((-1,)*d,(1,)*d).transform(x)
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
    clip = LockedClip((1,)+(-1,)*(k-1),(1,)*k)
    x = clip.transform(x)
    b0 = np.pad(ref, (0,k-len(ref)))
    lo,hi = clip.lower,clip.upper
    end = tuple(tuple(map(F,row)) for row in g)
    start = ((0,)*k,)*k
    baseline = tuple(map(F,b0))
    options = dict(baseline=baseline,epsilon=EPS,lower=lo,upper=hi,start=start,end=end)
    subsets = [tuple(range(len(ref)+j)) for j in (1,2,4,8) if len(ref)+j<=k]
    path = RidgePath(x[:NT],y[:NT])
    # Order proposals by a positive-ridge Schur pilot. Re-solve every grid point.
    subsets.sort(key=lambda s: np.mean((x[:NT]@path.schur(s,.1)-y[:NT])**2))
    pool = [path.direct(s,p) for s in subsets for p in GRID]
    test = slice(NT+512+nmax,None)
    rows = []
    common = dict(dataset=name,rep=rep,noise=noise,d=d)
    if synth:
        cov = 2/np.pi*np.arcsin(.125)

    def risk(b, scale=1., group=None, population=True):
        u = scale*(b@g@b)
        if synth and population:
            e = -truth.copy()
            e[idx] += b[1:]
            return eval_risk(b[0],u,.45**2+(1/3-cov)*(e@e)+cov*e.sum()**2)
        v = x[test]@b-y[test]
        return eval_risk(v if group is None else v[groups[test]==group],u)

    def fit(nval):
        val = slice(NT,NT+nval)
        queue = certifiable_candidates(x[:NT],y[:NT],x[val],y[val],subsets=subsets,
                                       penalties=GRID,taus=RADII,**options)
        return queue[:4]

    val = slice(NT, NT+512)
    def minimax(b):
        return eval_risk(x[val]@b-y[val],b@g@b)
    nom = min(pool,key=lambda b: np.mean((x[val]@b-y[val]+.5*(b@g@b))**2))
    van = min(pool,key=minimax)
    vanilla = ExactSegment(tuple(map(F,van)),**options)
    qs = fit(512)
    split_qs = [(t,fit(t)) for t in splits] if extended else []
    # All candidates, scores and orders are now fixed for every arm.
    w0 = risk(b0)
    w0test = risk(b0,population=False)
    best = min(w0test,min(risk(b,population=False) for b in pool))
    best_pop = min(w0,min(map(risk,pool)))
    def emit(block,method,b,ok,spent,n=N,*,bad=None,**more):
        out = b if ok else b0
        w = risk(out)
        unsafe = bool(w >= 1.01*w0)
        row = dict(**common,block=block,method=method,n=n,error=int(ok and unsafe) if bad is None else int(bad),
                   W=risk(out,population=False),population_W=w if synth else None,
                   recovery=100*(w0test-risk(out,population=False))/(w0test-best) if w0test-best>1e-10 else None,
                   pop_recovery=100*(w0-w)/(w0-best_pop) if synth and w0-best_pop>1e-10 else None,
                   reference_test=w0test,
                   valid=100*int(ok and not unsafe),approved=100*int(ok),labels=spent,
                   paid=100*spent/n,reference=w0,best=best,queue=more.get("split_queue",len(qs)),**more)
        rows.append(row)
        if name=="acs" and block=="main":
            for code in (41,53):
                for factor in (1.,1.1):
                    a = float(np.mean((x[test][groups[test]==code]@out-y[test][groups[test]==code]+factor*(out@g@out))**2))
                    r = risk(b0,factor,code)
                    rows.append(dict(**common,block="state",method=method,group=code,
                                     scale=factor,W=a,error=int(ok and a>=1.01*r),reference=r))
    emit("main","Nominal",nom,True,0)
    emit("main","Minimax",van,True,0)
    stream = slice(val.stop,val.stop+nmax)
    xv,yv = x[stream],y[stream]
    vvals = score_cover(vanilla,xv[:N],yv[:N],4)
    vstd = max(((x[val]@van-y[val]+t)**2-1.01*(x[val]@b0-y[val])**2).std()
               for t in (0,van@g@van))
    _,vp = CoverAccount.replay(design(N),vvals,proxy_sd=max(vstd/float(vanilla.U),1e-12))
    for j in (0,2):
        hit = first(vp[j]>=20)
        emit("main","Vanilla-"+MODES[j],van,bool(hit),hit or N,U=float(vanilla.U))

    b = np.array(qs[0].proposal.coefficients) if qs else b0
    diagnostic = {}
    if qs:
        q = qs[0]
        diagnostic = dict(U=float(q.model.U),D=float(q.D),tau=float(q.tau),required=q.n_req,gap=q.gap,
                          safe=int(risk(b)<1.01*w0))
        cells = score_cover(q.model,xv,yv,4)
        checks = location_tests(xv[:N]@b0-yv[:N],[xv[:N]@(b-b0)+t for t in (0,b@g@b)])
    else:
        checks = {"Student":False,"Triple":False,"Huber":False}
    for k1,ok in checks.items():
        emit("main",k1,b,ok,N if qs else 0)
    for n in BUDGET if extended else [N]:
        if qs:
            current,peak = CoverAccount.replay(design(n),cells[:,:,:n],
                                               proxy_sd=max(q.score_std/float(q.model.U),1e-12))
            if n==N:
                current0,peak0 = current,peak
        for j,method in enumerate(MODES):
            hit = first(peak[j]>=20) if qs else None
            for block in (["main"] if n==N else [])+(["power"] if extended else []):
                emit(block,method,b,bool(hit),(hit or n) if qs else 0,n,**diagnostic)
    for parts in ([0,1,2,4,8,16] if synth else [0]):
        hit,width = None,None
        if qs:
            bounds = score_cover(q.model,xv[:N],yv[:N],parts or 1,points=None if parts else [0,1])
            _,p = CoverAccount.replay(design(N),bounds)
            hit = first(p[0]>=20)
            width = float(np.mean(bounds[:,1]-bounds[:,0])*float(q.model.U))
        if not parts:
            emit("main","Endpoint",b,bool(hit),(hit or N) if qs else 0)
        if synth:
            emit("parts","Segment",b,bool(hit),(hit or N) if qs else 0,parts=parts,width=width)
    if synth:
        # Independent core and non-core PSD contributions, embedded in an outer box.
        if qs:
            u = q.model._dd
            a = q.model.candidate[1]**2/20
            r = baseline[1]**2/20
            rect = OffsetRectangle(q.model.candidate,baseline,EPS,lo,hi,(0,u+a),(0,r))
            def rect_risk(t,s):
                return (risk(b,0) - b[0]**2 + (b[0]+s*float(u)+t*float(a))**2
                        -1.01*(w0-b0[0]**2+(b0[0]+t*float(r))**2))
            worst = -np.inf
            for s in (0,1):
                A = float(a*a-(1+EPS)*r*r)
                B = rect_risk(1,s)-rect_risk(0,s)-A
                ts = [0,1]+([-B/(2*A)] if A<0 and 0<B<-2*A else [])
                worst = max(worst,max(rect_risk(t,s) for t in ts))
        for parts in (1,2,4,8):
            if qs:
                z = score_cover(rect,xv[:N],yv[:N],parts)
                hit = first(CoverAccount.replay(design(N),z)[1][0]>=20)
                width = float(np.mean(z[:,1]-z[:,0])*float(rect.U))
            rows.append(dict(**common,block="parts",n=N,method="Rectangle",parts=parts,
                             width=width if qs else None,error=int(bool(hit) and worst>=0),
                             approved=100*int(bool(hit)),labels=(hit or N) if qs else 0))

    for t,queue in split_qs:
        n = TOTAL-t
        stream2 = slice(NT+t,NT+TOTAL)
        if queue:
            m = queue[0].model
            interval = score_cover(m,x[stream2],y[stream2],4)
            hit = first(CoverAccount.replay(design(n),interval)[1][0]>=20)
        else:
            hit = None
        emit("split","ONS-Raw",np.array(m.candidate,float) if queue else b0,
             bool(hit),(hit or n) if queue else 0,n,ratio=t/TOTAL,split_queue=len(queue))
    cc,pp = ([current0],[peak0]) if qs else ([],[])
    for alt in qs[1:]:
        c,p = CoverAccount.replay(design(N),score_cover(alt.model,xv[:N],yv[:N],4),
                                 proxy_sd=max(alt.score_std/float(alt.model.U),1e-12))
        cc.append(c)
        pp.append(p)
    for j in (0,1,2,4):
        cs,ps = (np.array([z[j] for z in a0]) for a0 in (cc,pp))
        for method in PROCS:
            decisions,paid = family(cs,ps,method) if qs else ((),0)
            approved = [qs[i].proposal for i in decisions]
            choice = np.array(min(approved,key=lambda a:a.score).coefficients) if approved else b0
            bad = any(risk(np.array(a.coefficients))>=1.01*w0 for a in approved)
            emit("family",method,choice,bool(approved),paid,bad=bad,account=MODES[j])
    if extended:
        # Exploratory common-cap and longer-horizon replay on exactly the same splits.
        for n in (2000,4000,8000):
            models = [(vanilla,van,"Vanilla-",vstd)]
            if qs:
                models.insert(0,(q.model,b,"",q.score_std))
            else:
                for cap in (.5,.95):
                    for method in ("ONS-Raw","EB-Raw","Naive-E"):
                        emit("matched",method,b0,False,0,n,U=None,cap=cap)
            for model,a,prefix,sd in models:
                z = score_cover(model,xv[:n],yv[:n],4)
                for cap in (.5,.95):
                    p = CoverAccount.matched_replay(z,cap=cap,proxy_sd=max(sd/float(model.U),1e-12))
                    for method,path0 in zip(("ONS-Raw","EB-Raw","Naive-E"),p):
                        hit = first(path0>=20)
                        emit("matched",prefix+method,a,bool(hit),hit or n,n,U=float(model.U),cap=cap)
        n = 4000
        for method,model,grid in (("Segment",q.model if qs else None,(0,1,2,4,8,16)),
                                  ("Rectangle",rect if qs else None,(1,2,4,8))):
            for parts in grid:
                if model is None:
                    rows.append(dict(**common,block="parts",n=n,method=method,parts=parts,
                                     width=None,error=0,approved=0,labels=0))
                    continue
                z = score_cover(model,xv[:n],yv[:n],parts or 1,points=None if parts else [0,1])
                hit = first(CoverAccount.replay(design(n),z)[1][0]>=20)
                unsafe = worst>=0 if method=="Rectangle" else risk(b)>=1.01*w0
                rows.append(dict(**common,block="parts",n=n,method=method,parts=parts,
                                 width=float(np.mean(z[:,1]-z[:,0])*float(model.U)),
                                 error=int(bool(hit) and unsafe),
                                 approved=100*int(bool(hit)),labels=hit or n))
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    out = args.out.resolve()
    data = args.data.resolve()
    out.mkdir(exist_ok=False,parents=True)
    sources = [*sorted((ROOT/"src"/"strategic_rc").glob("*.py")),Path(__file__).resolve(),
               Path(calibration.__file__).resolve(),ROOT/"scripts"/"download_data.py",
               ROOT/"scripts"/"run_benchmark.py"]
    inputs = {k:digest(data/(k+".npz")) for k in REAL}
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
                data=inputs,sources={p.relative_to(ROOT).as_posix():digest(p) for p in sources},
                versions=[platform.python_version(),np.__version__,scipy.__version__,numba.__version__])
    put(out/"protocol.json",plan)
    tic = perf_counter()
    times = speed()
    counts = {}
    extra = []
    def save(name,it):
        with (out/(name+".csv")).open("x",encoding="utf8",newline="") as f:
            writer = None
            for j,batch in enumerate(it):
                if name=="trials":
                    extra.extend(row for row in batch if row["block"]=="matched" or
                                 (row["block"]=="parts" and row["n"]==4000))
                    batch = [row for row in batch if row["block"]!="matched" and
                             not (row["block"]=="parts" and row["n"]==4000)]
                if writer is None:
                    keys = sorted(set().union(*(r.keys() for r in batch)))
                    if name=="trials":
                        keys = sorted(set(keys)|set("account scale group ratio split_queue parts width safe gap required U D tau".split()))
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
        save("trials",ex.map(trial,jobs,chunksize=4))
        save("calibration",ex.map(calibrate,range(plan["calibration"]),chunksize=8))
    save("paired",[extra])
    save("scaling",map(partial(scaling,seed=args.seed),range(plan["scaling"])))
    if any(digest(ROOT/p)!=h for p,h in plan["sources"].items()):
        raise RuntimeError("source changed during run")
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
