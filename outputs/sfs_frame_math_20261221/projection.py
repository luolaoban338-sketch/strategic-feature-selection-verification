"""Independent normal-projection integral, Legendre quadrature at two orders."""
from functools import lru_cache
import math
import numpy as np
from scipy.special import betaincinv
from scipy.stats import chi2, ncx2


@lru_cache(maxsize=None)
def rule(order):
    v,w=np.polynomial.legendre.leggauss(order)
    # Sine mapping gives a zero derivative at both ends of every subinterval.
    return np.sin(.5*np.pi*v),w*(.5*np.pi)*np.cos(.5*np.pi*v)


def projected(m,H,c):
    """Condition on T=Z-a and solve for r=sqrt(V/m)."""
    assert m>=2 and H>=0 and -1<=c<=1
    level=.05
    eps=.01
    nu=m-1
    quantile=betaincinv(nu/2.,.5,level)
    student=math.sqrt(nu*(1-quantile)/quantile)
    ell=math.log(2/level)/m
    rate=eps/(1+2*(math.sqrt(ell)+ell))
    bias=H*c
    nc=m*(H**2-bias**2)
    G=math.sqrt(bias**2+eps*(1+H**2))-bias
    gamma=G*student/math.sqrt(nu)
    assert abs(G*(G+2*bias)-eps*(1+H**2))<1e-13
    assert G>0 and nc>=0

    def conditional(t):
        # Normalized inequality: rate*r^2 - 2*gamma*r - B >= 0, r>=0.
        y=bias+t/math.sqrt(m)
        B=G*(G+2*y)-rate*y**2
        disc=gamma**2+rate*B
        active=disc>0
        ans=np.ones(t.shape,dtype=float)
        plus=gamma+np.sqrt(disc[active])
        low=m*np.maximum(0.,-B[active]/plus)**2
        high=m*(plus/rate)**2
        if nc==0:
            ans[active]=chi2.cdf(low,nu)+chi2.sf(high,nu)
        else:
            ans[active]=ncx2.cdf(low,nu,nc)+ncx2.sf(high,nu,nc)
        assert np.all(np.isfinite(ans)) and np.min(ans)>=0 and np.max(ans)<=1+1e-13
        return ans

    # Break at the two possible discriminant zeros, crossings of r=0,
    # and the radius levels around the high-density part of the distribution.
    edges=set(float(i) for i in range(-12,13))
    offsets={0.,gamma*gamma/rate}
    for j in (-10,-6,-3,0,3,6,10):
        radius=max(0.,math.sqrt(nu+nc)+j)/math.sqrt(m)
        offsets.add(2*gamma*radius-rate*radius**2)
    for d in offsets:
        disc=G**2+rate*(G**2+d)
        if disc>=0:
            plus=G+math.sqrt(disc)
            for y in (-(G**2+d)/plus,plus/rate):
                cut=math.sqrt(m)*(y-bias)
                if -12<cut<12:
                    edges.add(cut)
    edges=np.array(sorted(edges))
    centres=(edges[1:]+edges[:-1])/2
    widths=np.diff(edges)/2

    def integrate(order):
        knots,weights=rule(order)
        t=centres[:,None]+widths[:,None]*knots
        coeff=widths[:,None]*weights
        normal=np.exp(-.5*t**2)/math.sqrt(2*math.pi)
        return float(np.sum(coeff*normal*conditional(t)))

    first,second=integrate(64),integrate(128)
    assert 0<=first<=1 and 0<=second<=1
    return dict(p_normal_64=first,p_normal_128=second,
                normal_order_gap=abs(second-first),normal_tail=math.erfc(12/math.sqrt(2.)),
                t975_beta=student,g_alternative=G*math.sqrt(m))


if __name__=="__main__":
    # This audit path deliberately imports neither the radius code nor the driver.
    import argparse
    import csv
    import json
    from pathlib import Path
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    cli.parse_args()
    here=Path(__file__).resolve().parent
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for directory in (here,here.parent,here.parents[1]):
        assert not any(directory.glob("STOP*")),directory
    spec=json.loads((here/"plan.json").read_text(encoding="utf-8"))
    with (here/"points.csv").open(encoding="utf-8-sig",newline="") as stream:
        records=list(csv.DictReader(stream))
    keys=[(m,H,c) for m in spec["dimensions"] for H,c in spec["bias_direction"]]
    assert len(records)==len(keys)==40
    gap=[]
    for (m,H,c),row in zip(keys,records,strict=True):
        assert (m,H,c)==(int(row["m"]),float(row["H"]),float(row["c"]))
        b=projected(m,H,c)
        gap.append(abs(b["p_normal_128"]-float(row["p_radius"])))
        assert b["normal_order_gap"]<spec["abs_check_tolerance"]
    assert max(gap)<spec["abs_check_tolerance"]
    print("PASS",len(gap),"normal-first checks, maximum absolute gap",max(gap))
