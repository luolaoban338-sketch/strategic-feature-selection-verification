"""Independent checks of first passage, matched caps and locked grid semantics."""
from fractions import Fraction as F
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from strategic_rc import multiple_test as mt
from strategic_rc.cover import CoverAccount

spec = importlib.util.spec_from_file_location("benchmark",Path(__file__).resolve().parents[1]/"scripts"/"run_benchmarks.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.mark.parametrize("m",[1,2,3,4])
@pytest.mark.parametrize("proc",bench.PROCS)
def test_first_nonempty_decision(m,proc):
    for seed in range(8):
        rng = np.random.default_rng([seed,m])
        cur = rng.integers(0,25,(m,32)).astype(float)
        cur[:,16:] *= m+1
        peak = np.maximum.accumulate(np.maximum(cur,1),axis=1)
        want = (),32
        for i in range(32):
            if proc=="e_holm":
                take = mt.e_holm(tuple(map(F,cur[:,i])),F(1,20))
            else:
                p = tuple(1/F(x) for x in peak[:,i])
                if proc=="fallback":
                    graph = [[int(i+1==j) for j in range(m)] for i in range(m)]
                    weights = [1] if m==1 else [F(1,2)]+[F(1,2*m-2)]*(m-1)
                    take = mt.fallback(p,F(1,20),weights,graph)
                else:
                    take = getattr(mt,proc)(p,F(1,20))
            if take:
                want = take,i+1
                break
        assert bench.family(cur,peak,proc)==want


def test_equal_cap_replay():
    z = np.random.default_rng(141).uniform(-.4,.25,(4,500))
    cells = np.stack([z-.1,z],axis=1)
    _,peak = CoverAccount.replay(bench.design(500),cells,proxy_sd=.3)
    low,high = [CoverAccount.matched_replay(cells,cap=c,proxy_sd=.3) for c in (.5,.95)]
    np.testing.assert_array_equal(low[:2],peak[:2])
    np.testing.assert_array_equal(high[2],peak[5])
    with pytest.raises(ValueError):
        CoverAccount.matched_replay(cells,cap=1,proxy_sd=.3)


def test_protocol_and_worker_arguments_agree(tmp_path, monkeypatch):
    """Check settings at the process boundary without calling a model or sampler."""
    from argparse import Namespace
    import json

    args = Namespace(out=tmp_path / "run", data=tmp_path / "cache", workers=3,
                     seed=17, calibration_seed=38, splits=[200, 1000, 3000])
    dispatched = []

    class FixturePool:
        def __init__(self, workers):
            assert workers == args.workers

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, func, items, chunksize):
            dispatched.append((func.keywords, len(items)))
            if func.func is bench.one:
                return [[{"block": "main"}, {"block": "matched"}, {"block": "fair"}]]
            return [[{"block": "calibration"}]]

    monkeypatch.setattr(bench, "REAL", [])
    monkeypatch.setattr(bench, "ProcessPoolExecutor", FixturePool)
    monkeypatch.setattr(bench, "speed", lambda: [{"block": "timing"}])
    monkeypatch.setattr(bench, "scaling", lambda rep, seed: [dict(seed=seed)])
    bench.run(args)
    plan = json.loads((args.out / "protocol.json").read_text("utf8"))
    assert plan["seed"] == 17 and plan["calibration_seed"] == 38
    assert plan["split_validation"] == args.splits
    assert dispatched == [
        ({"seed": 17, "splits": (200, 1000, 3000)}, plan["jobs"]),
        ({"seed": 38}, plan["calibration"]),
    ]
    values = (args.out / "scaling.csv").read_text("utf8").splitlines()
    assert values == ["seed"] + ["17"] * plan["scaling"]
    receipt = json.loads((args.out/"receipt.json").read_text("utf8"))
    assert receipt["rows"]["fair"]==1
    assert receipt["sha256"]["fair.csv"]==bench.digest(args.out/"fair.csv")
    assert (args.out/"fair.csv").read_text("utf8").splitlines()==["block","fair"]
    assert plan["common_caps"]==[.5,.95] and plan["accounts"]==list(bench.MODES)


def test_common_caps_and_empty_candidate():
    scores = np.array([[[-1.,0.,-38.,-12.]]*2])
    native = CoverAccount.replay(bench.design(4),scores,proxy_sd=.1)[1]
    arms = list(bench.matched_arms(4,scores,.1))
    assert len(arms)==len(set((c,m) for c,m,_,_ in arms))==12
    for cap,method,approved,spent in arms:
        if cap==(.95 if method=="Naive-E" else .5):
            t = bench.first(native[bench.MODES.index(method)]>=20)
            assert (approved,spent)==(bool(t),t or 4)
    assert list(bench.matched_arms(4,None,None))==[(c,m,False,0) for c,m,_,_ in arms]


def joint_decision(streams,proc):
    plan = bench.design(2)
    cells = [np.array([[z,z]],float) for z in streams]
    arms = [CoverAccount.replay(plan,z,proxy_sd=.1,enclosures=True) for z in cells]
    c,p,u,v = (np.stack([a[i][1] for a in arms]) for i in range(4))
    def resolve(k,i,peaks):
        return bench.resolve_family_value(plan,cells[k],1,i,peaks=peaks)
    return bench.family(c,p,proc,screens=(u,v),resolve=resolve)


@pytest.mark.parametrize("direction",[-1,0,1])
def test_joint_e_holm_uses_current_values(direction):
    x = np.nextafter(-52.,-52.+direction)
    # At the first look the EB capitals are 27 and 13, neither an
    # individual threshold. Both then decline.
    result = joint_decision([[x,1.],[-24.,1.]],"e_holm")
    assert result==(((0,),1) if direction<=0 else ((),2))


def test_fallback_non_dyadic_transfer():
    x = -51.33333333333333
    assert (1+F(1,2**53))*(1-F(x)/2)>F(80,3)>1-F(x)/2
    for loss,ids in [(-2.**-52,(0,1)),(0.,(0,))]:
        assert joint_decision([[0.,-78.],[loss,x],[0.,0.]],"fallback")==(ids,2)


@pytest.mark.parametrize("proc",["e_holm","fallback"])
def test_invalid_screens_cannot_suppress_a_family_hit(proc):
    a = np.array([[20.]])
    for b in (np.array([[19.]]),np.array([[np.nan]])):
        with pytest.raises(ValueError,match="upper screen"):
            bench.family(a,a,proc,screens=(b,b),resolve=lambda *_:F(20))
    b = np.array([[19.]])
    with pytest.raises(ArithmeticError,match="upper screen"):
        bench.family(b,b,proc,screens=(a,a),resolve=lambda *_:F(21))
    inf = np.array([[np.inf]])
    assert bench.family(b,b,proc,screens=(inf,inf),resolve=lambda *_:F(19))==((),1)


def test_references_keep_oracles_separate_from_the_validation_gate():
    empirical = {"base":100,"fit":101,"other":110}
    test = {"base":40,"fit":55,"other":60}
    worst = {"base":50,"fit":52,"other":45}
    point = {"base":50,"fit":30,"other":40}
    args = (["fit","other"],"base","fit",empirical.get,test.get)
    refs = bench.reference_diagnostics(*args,worst.get,point.get)
    assert refs==dict(gated_selected=0,gated_W=40,gated_error=0,
                      oracle_endpoint=30,oracle_worst=45)
    empirical["fit"]=100
    public=bench.reference_diagnostics(*args)
    assert public==dict(gated_selected=1,gated_W=55,gated_error=1,
                        oracle_endpoint=None,oracle_worst=None)


def test_worker_to_summary_contract_without_fitting_or_sampling(monkeypatch):
    from types import SimpleNamespace
    import io
    import pandas as pd
    import summarize_stage2 as reports

    class FixedPath:
        def __init__(self,x,y):
            self.size = x.shape[1]
        def direct(self,*_):
            return np.zeros(self.size)
        schur = direct

    def proposal(*_,baseline,epsilon,lower,upper,start,end,**kw):
        if not active:
            return []
        b = (.25,)+(0.,)*(len(baseline)-1)
        model = bench.ExactSegment(tuple(map(F,b)),baseline,epsilon,lower,upper,start,end)
        return [SimpleNamespace(proposal=SimpleNamespace(coefficients=b,score=1.),
                model=model,D=.25,tau=.5,score_std=.1,n_req=10.,gap=.1)]

    def fixed_data(_,n,d,noise):
        x = np.zeros((n,d))
        x[:,0] = np.linspace(-.5,.5,n)
        return x,np.ones(n),np.zeros(d)

    def fixed_paths(plan,cells,*,enclosures=False,**kw):
        assert cells.shape[-1]==plan.n
        return (np.ones((6,plan.n)),)*(4 if enclosures else 2)

    monkeypatch.setattr(bench.np.random,"default_rng",lambda *_:None)
    monkeypatch.setattr(bench,"sample",fixed_data)
    monkeypatch.setattr(bench,"RidgePath",FixedPath)
    monkeypatch.setattr(bench,"certifiable_candidates",proposal)
    monkeypatch.setattr(bench,"score_cover",lambda m,x,y,p,**kw:np.zeros((1,2,len(y))))
    monkeypatch.setattr(bench,"location_tests",lambda *_:dict(Triple=False,Huber=False,Student=False))
    monkeypatch.setattr(bench.CoverAccount,"replay",staticmethod(fixed_paths))
    records = []
    for noise in reports.EXTENDED:
        for rep,active in enumerate((False,True)):
            records.extend(bench.one(("synthetic",noise,20,rep,"unused"),splits=(400,)))

    def block(name):
        rows = [v for v in records if v["block"]==name]
        buffer = io.StringIO()
        writer = bench.csv.DictWriter(buffer,sorted(set().union(*(v.keys() for v in rows))))
        writer.writeheader()
        writer.writerows(rows)
        buffer.seek(0)
        return pd.read_csv(buffer,float_precision="round_trip")

    plan = dict(verification=2000,jobs=6,reps=2,budgets=bench.BUDGET,split_validation=[400])
    main,power = block("main"),block("power")
    reports.checked_accounts(main,power,block("matched"),plan,block("fair"))
    reports.check_allocations(power,block("split"),plan)
    reports.check_family(main,block("family"))
    assert len(reports.reference_table(main))==3
