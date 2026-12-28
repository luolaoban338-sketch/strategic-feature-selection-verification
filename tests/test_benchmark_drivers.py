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
                return [[{"block": "main"}, {"block": "matched"}]]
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
