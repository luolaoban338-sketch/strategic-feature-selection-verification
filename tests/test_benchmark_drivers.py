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
