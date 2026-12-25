"""Deterministic radius-first integral. No random generators or data inputs."""
from decimal import Decimal, localcontext
from functools import lru_cache
from math import exp, factorial, fsum, hypot, isfinite, log, log1p, pi, sqrt
import warnings

from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq
from scipy.special import ndtr, stdtr
from scipy.stats import ncx2


@lru_cache(maxsize=None)
def threshold(df):
    value=brentq(lambda y:stdtr(df,y)-.975,0.,20.,xtol=1e-14,rtol=1e-15)
    assert abs(stdtr(df,value)-.975)<=5e-15
    return value



@lru_cache(maxsize=None)
def central_peak(df):
    """Mode and density at mode, avoiding subtraction of large double-precision logs."""
    assert df>1
    with localcontext() as ctx:
        ctx.prec=55
        k=df//2
        if df%2:
            gamma=(Decimal(factorial(2*k))*Decimal.from_float(pi).sqrt() /
                   Decimal((4**k)*factorial(k)))
        else:
            gamma=Decimal(factorial(k-1))
        q=Decimal(df-1)
        log_peak=(1-Decimal(df)/2)*Decimal(2).ln() - gamma.ln() + q*(q.ln()-1)/2
        return sqrt(df-1),float(log_peak.exp())


def tail_bound(radius,df,noncentrality):
    """MGF Chernoff bound for one specified noncentral chi-square tail."""
    if radius==0:
        return 0.
    s=radius**2
    t=2*s/(df+hypot(df,2*sqrt(noncentrality*s)))
    h=t-1.
    log_bound=.5*(df*(log1p(h)-h)-noncentrality*h*h)
    assert log_bound<=0
    return exp(log_bound)


def radial(m, H, c):
    """Integrate the conditional normal tails against a noncentral chi density."""
    assert m>=2 and H>=0 and -1<=c<=1
    df=m-1
    t=threshold(df)
    x=log(40.)
    epsilon=.01
    divisor=1+2*sqrt(x/m)+2*x/m
    k=epsilon/divisor
    a=sqrt(m)*H*c
    noncentrality=m*H**2*(1-c*c)
    rhs=epsilon*m*(1+H*H)
    root=hypot(a,sqrt(rhs))
    # Positive root of g^2+2ag=rhs, avoiding cancellation for a>0.
    g=rhs/(root+a) if a>0 else root-a
    residual=abs((g*g+2*a*g-rhs)/m)
    assert residual<1e-13 and g>0
    b=sqrt(noncentrality)
    coeff=g*t/sqrt(df)
    turning=(coeff+hypot(coeff,g*sqrt(1+k)))/k
    centre=sqrt(df+noncentrality)
    lo,hi=max(0.,centre-12),centre+12
    tail=tail_bound(lo,df,noncentrality)+tail_bound(hi,df,noncentrality)

    def density(r):
        if df==1:
            return (exp(-.5*(r-b)**2)+exp(-.5*(r+b)**2))/sqrt(2*pi)
        if noncentrality==0:
            mode,peak=central_peak(df)
            y=(r-mode)/mode
            return 0. if y<=-1 else peak*exp((df-1)*(log1p(y)-y-.5*y*y))
        return (2*r)*ncx2.pdf(r*r,df,noncentrality)

    def integrand(r):
        # Conditional on R, mU/sigma^2 is concave quadratic in Z.
        constant=g*g+2*coeff*r-k*r*r
        discriminant=g*g+k*constant
        if discriminant<=0:
            conditional=1.
        else:
            divisor_z=g+sqrt(discriminant)
            z_low=-constant/divisor_z
            z_high=divisor_z/k
            conditional=ndtr(z_low-a)+ndtr(a-z_high)
        value=density(r)*conditional
        assert isfinite(value) and value>=0.
        return value

    edges={lo,hi}
    edges.update(r for j in range(-11,12) if lo<(r:=centre+j)<hi)
    if lo<turning<hi:
        edges.add(turning)
    edges=sorted(edges)
    outcomes=[]
    mass=[]
    with warnings.catch_warnings():
        warnings.simplefilter("error",IntegrationWarning)
        for left,right in zip(edges,edges[1:]):
            mass.append(quad(density,left,right,epsabs=1e-16,epsrel=2e-11,limit=150)[0])
            if right==turning:
                # The conditional normal roots coalesce here. Smooth their square root.
                ans=quad(lambda q:2*q*integrand(right-q*q),0.,sqrt(right-left),
                         epsabs=1e-16,epsrel=2e-11,limit=150)
            else:
                ans=quad(integrand,left,right,epsabs=1e-16,epsrel=2e-11,limit=150)
            outcomes.append(ans)
    prob=fsum(v for v,e in outcomes)
    error=fsum(e for v,e in outcomes)
    mass_error=abs(1-fsum(mass))
    assert 0<=prob<=1 and isfinite(error) and mass_error<5e-11
    return dict(m=m,H=H,c=c,df=df,a=a,b_squared=noncentrality,g=g,
                t975=t,denominator=divisor,boundary_residual=residual,
                p_radius=prob,density_mass_error=mass_error,quad_error_estimate=error,radius_tail_bound=tail)
