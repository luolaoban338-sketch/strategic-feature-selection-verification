"""Additional polar-coordinate checksum at H=0. No sample generation."""
from math import atan, cos, exp, hypot, log, pi, sin, sqrt, tan
from scipy.integrate import quad
from scipy.special import gammaincc
from scipy.stats import t


def polar(m):
    """Direction integrated on [0,pi]. The radial survival function is analytical."""
    assert m>=2
    tcrit=1/tan(pi/40) if m==2 else float(t.isf(1/40,m-1))
    g=sqrt(m/100)
    k=.01/(1+2*sqrt(log(40)/m)+2*log(40)/m)
    slope=tcrit/sqrt(m-1)

    def mass(theta):
        return sin(theta)**(m-2)

    def integrand(theta):
        a=cos(theta)+slope*sin(theta)
        ell=hypot(a,sqrt(k))
        threshold=g/(ell-a) if a<0 else g*(ell+a)/k
        y=.5*threshold**2
        surv=exp(-y) if m==2 else gammaincc(.5*m,y)
        return mass(theta)*surv

    cut={pi-atan(1/slope)}
    cut.update(x for j in range(-15,16) if 0<(x:=pi/2+j/sqrt(m))<pi)
    norm,e0=quad(mass,0.,pi,points=sorted(cut),epsabs=2e-16,epsrel=1e-12,limit=250)
    num,e1=quad(integrand,0.,pi,points=sorted(cut),epsabs=2e-16,epsrel=1e-12,limit=250)
    assert 0<num<norm
    ratio=num/norm
    return dict(m=m,p_polar=ratio,polar_quad_estimate=(e1+ratio*e0)/norm)
