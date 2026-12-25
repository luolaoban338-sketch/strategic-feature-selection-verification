"""Deterministic arithmetic fixtures. No study records or random inputs."""
from frame import nominal
import math,unittest
from scipy.stats import t

class TestFrame(unittest.TestCase):
    def setUp(self):
        self.ids=("p","q","r","s")
        self.a=(2.,0.,1.,3.)
        self.b=(3.,0.,1.,3.)
        self.y=(1.,1.,3.,2.)
    def check(self,a=None,b=None,y=None,**kw):
        return nominal(self.ids,self.ids,self.a if a is None else a,
                       self.b if b is None else b,self.y if y is None else y,**kw)
    def test_scalar_identity(self):
        x=self.check()
        self.assertEqual(x.projection,1)
        self.assertAlmostEqual(x.scale,math.sqrt(2))
        k=1+math.sqrt(math.log(40))+math.log(40)/2
        self.assertAlmostEqual(x.nominal_lower,7/(4*k))
        self.assertAlmostEqual(x.difference_upper,(3+2*t.ppf(.975,3)*math.sqrt(2))/4-.01*7/(4*k))
        self.assertFalse(x.safe)
    def test_identical_predictions(self):
        x=self.check(b=self.a)
        self.assertTrue(x.safe and x.identical_nominal_predictions)
        self.assertIsNone(x.scale);self.assertEqual(x.difference_upper,0.)
    def test_fail_and_pass(self):
        self.assertFalse(self.check().safe)
        self.assertTrue(self.check(y=[4.,0.,1.,3.]).safe)
        with self.assertRaises(ArithmeticError):self.check(y=[2.5,0.,1.,3.],epsilon=0.)
    def test_translation(self):
        change=[5.,3.,1.,2.]
        add=lambda a:[x+y for x,y in zip(a,change)]
        self.assertEqual(self.check(),self.check(add(self.a),add(self.b),add(self.y)))
    def test_joint_permutation(self):
        self.assertEqual(self.check(),self.check(self.a[::-1],self.b[::-1],self.y[::-1]))
    def test_rescaling(self):
        for f in (-8.,.5,2.):
            x=self.check(*[[f*y for y in z] for z in (self.a,self.b,self.y)])
            self.assertAlmostEqual(x.difference_upper,self.check().difference_upper*f*f)
    def test_equal_rows_distinct_positions(self):
        z=self.check(a=[2.]*4,b=[3.]*4)
        self.assertFalse(z.identical_nominal_predictions)
    def test_dimension(self):
        for a in [(),[0],self.a[:3],list(self.a)+[1],[[1,2],[3,4]]]:
            with self.assertRaises(ValueError): self.check(a=a)
    def test_ids(self):
        for a,b in [("pqrr","pqrr"),("pqrs","pqsr"),("pqr","pqrs"),("",""),("p","p")]:
            with self.assertRaises(ValueError):
                nominal(a,b,self.a,self.b,self.y)
    def test_losses(self):
        for ids in [(True,2,3,4),(1.,2,3,4)]:
            with self.assertRaises(ValueError):nominal(range(1,5),ids,self.a,self.b,self.y)
        for x in [[1,2,3,2**54+1],[1.,2.,3.,2**54+1],[1.,2.,3.,True]]:
            with self.assertRaises(ValueError):self.check(b=x)
    def test_probability(self):
        for z in [0,1,-.1,math.nan,math.inf,True]:
            with self.assertRaises(ValueError):self.check(alpha=z)
        for z in [-1,math.nan,math.inf,False]:
            with self.assertRaises(ValueError):self.check(epsilon=z)
    def test_masked(self):
        import numpy as np
        with self.assertRaises(ValueError):self.check(y=np.ma.array(self.y,mask=[True,False,False,False]))
        with self.assertRaises(ValueError):self.check(b=[1.,np.ma.masked,0.,2.])
    def test_nan(self):
        for y in [math.nan,-math.inf,math.inf,2j,None]:
            with self.assertRaises(ValueError):self.check(y=[0,0,0,y])
    def test_monotonicity(self):
        high=self.check(alpha=.01)
        self.assertGreater(high.difference_upper,self.check().difference_upper)
        self.assertLess(self.check(epsilon=.1).difference_upper,self.check().difference_upper)
if __name__=="__main__":unittest.main()
