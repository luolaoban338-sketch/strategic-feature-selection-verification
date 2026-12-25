"""Fixed small arithmetic fixtures only, no study outcomes and no random draws."""
from itertools import combinations
import unittest
import numpy as np
from partial import plan,evaluate,nominal

class TestPartial(unittest.TestCase):
    def setUp(self):
        self.ids=tuple(range(5));self.a=[1,1,1,1,1];self.s=[1,4,3,1,1];self.j=[1,1,3,1,5]
    def test_minimizes_surcharge_sum(self):
        for n in (2,3,4,5):
            use=plan(self.ids,self.a,[self.s,self.j],n)
            def loss(idx):
                return sum((c[i]-1)**2 for i in self.ids if i not in idx for c in (self.s,self.j))
            self.assertEqual(loss(use),min(map(loss,combinations(self.ids,n))))
    def test_ties(self):
        self.assertEqual(plan(self.ids,self.a,[self.a],2),(0,1))
        self.assertEqual(plan(self.ids,self.a,[self.s,self.j],3),(1,2,4))
    def test_m_equals_n(self):
        y=[1,2,3,4,5]
        b=nominal(self.ids,self.ids,self.a,self.j,y)
        p=evaluate(self.ids,self.ids,self.ids,self.a,self.j,y)
        self.assertEqual(p.omitted_surcharge,0.)
        self.assertEqual(p.full_upper,b.difference_upper)
    def test_same_observed(self):
        r=evaluate(self.ids,[0,1],[0,1],self.a,self.j,[1,2])
        self.assertTrue(r.inner.identical_nominal_predictions)
        self.assertAlmostEqual(r.full_upper,404.)
        self.assertFalse(r.safe)
    def test_invalid_plan(self):
        for n in [True,0,1,4.2,6]:
            with self.assertRaises(ValueError):plan(self.ids,self.a,[self.j],n)
        with self.assertRaises(ValueError):plan(self.ids,self.a,[],2)
        for sel,obs in [((0,5),(0,5)),((0,1),(1,0)),((2,2),(2,2))]:
            with self.assertRaises(ValueError):evaluate(self.ids,sel,obs,self.a,self.j,[0,1])
    def test_parameter_consistency(self):
        run=lambda e:evaluate([0,1,2],[0,1],[0,1],[0,0,0],[1,0,1],[61.165,1.],epsilon=e)
        e=np.float16(.01)
        self.assertEqual(run(e),run(float(e)))
        self.assertFalse(run(e).safe)
        for p in (np.array(True),np.complex128(.05+.1j)):
            with self.assertRaises(ValueError):nominal([0,1],[0,1],[0,0],[1,0],[1,2],alpha=p)
    def test_invalid_epsilon(self):
        for eps in (0,-.01,float('inf'),True):
            with self.assertRaises(ValueError):evaluate(self.ids,[0,3],[0,3],self.a,self.s,[1,0],epsilon=eps)
    def test_pointwise_identity(self):
        for eps in (.01,.5,2):
            for d in [-3.,0.,1.,10.]:
                for h in [-5.,1.,12.,d/eps]:
                    lhs=d*d+2*d*h-eps*h*h
                    rhs=(1+eps)*d*d/eps-eps*(h-d/eps)**2
                    self.assertAlmostEqual(lhs,rhs)
    def test_ordered_ids(self):
        r=evaluate(self.ids,[1,0],[1,0],self.a,self.s,[3.,0.])
        self.assertEqual((r.n,r.m),(2,5))
        self.assertAlmostEqual(r.omitted_surcharge,80.8)
if __name__=="__main__":unittest.main()
