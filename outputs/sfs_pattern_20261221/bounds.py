"""Proposed stratified verification arithmetic. No active data path, sampling or fitting.

The user of this reference supplies model-specific nominal predictions in frame
pattern order and a COMPLETE fresh group of independent outcomes per design
pattern. Independence and prior locking are assumptions, not testable here.
"""
from dataclasses import dataclass
from math import sqrt,fsum,isfinite,ulp
from numbers import Real,Integral
from collections.abc import Mapping,Set
from scipy.stats import chi2,t

def vector(values):
    ans=[]
    for v in values:
        if type(v) is bool or not isinstance(v,Real):raise ValueError("Expected real scalars")
        if isinstance(v,Integral):v=int(v)
        h=float(v)
        if not isfinite(h) or h!=v:raise ValueError("Input outside finite binary64")
        ans.append(h)
    return tuple(ans)

@dataclass(frozen=True)
class Result:
    observations:int
    degrees:int
    energy:float
    contrast_estimate:float
    direction_sd_per_noise:float
    pooled_variance:float
    noise_lower:float
    projection_upper:float
    basic_upper:float
    refined_upper:float
    def decision(self,*,variant):
        # Choose one variant before acquiring labels. Never use the observed
        # result to select a variant, reorder checks or relabel a diagnostic.
        if variant not in ("basic","refined"):raise ValueError("Unknown variant")
        if self.energy==0:return True
        u=self.basic_upper if variant=="basic" else self.refined_upper
        if abs(u)<=128*ulp(max(1.,abs(self.basic_upper),self.energy,abs(self.projection_upper))):
            raise ArithmeticError("Unresolved near-zero result")
        return u<=0

def bound(frame_counts,allocation,anchor,proposal,labels,*,alpha=.05,epsilon=.01):
    """Mappings from canonical integer pattern number to value(s), with no silent reordering."""
    # New labels must be generated outside this module, after a separate freeze.
    for mapping in (frame_counts,allocation,anchor,proposal,labels):
        if not isinstance(mapping,Mapping):raise TypeError("Explicit mapping keyed by pattern required")
    if any(isinstance(group,(Mapping,Set,str,bytes)) for group in labels.values()):
        raise TypeError("Expected sequences of observations, not identifiers")
    m=len(frame_counts)
    keys=set(range(m))
    for data in (frame_counts,allocation,anchor,proposal,labels):
        if not m or set(data)!=keys or any(type(q)!=int for q in data):raise ValueError("Incomplete identifiers")
    if any(type(z)!=int or z<=0 for mapping in (frame_counts,allocation) for z in mapping.values()):
        raise ValueError("Require positive integer sizes")
    a,e=vector([alpha,epsilon])
    if not 0<a<1 or not e>0:raise ValueError("Invalid budget or error probability")
    ids=range(m);M=sum(frame_counts.values());n=sum(allocation.values());nu=n-m
    if nu<1:raise ValueError("No within-pattern degrees of freedom")
    p=[frame_counts[i]/M for i in ids]
    base=vector(anchor[i] for i in ids);new=vector(proposal[i] for i in ids)
    d=[new[i]-base[i] for i in ids]
    q=fsum(p[i]*d[i]**2 for i in ids)
    v=sqrt(fsum((p[i]*d[i])**2/allocation[i] for i in ids))
    if (q==0 or v==0) and any(d):raise ArithmeticError("Underflow in prediction contrast")
    obs=[vector(labels[i]) for i in ids]
    if any(len(obs[i])!=allocation[i] for i in ids):raise ValueError("Actual allocation differs from plan")
    # Centre before averaging. Large common offsets must not bury a small group contrast.
    centered=[tuple(y-obs[i][0] for y in obs[i]) for i in ids]
    offsets=[fsum(centered[i])/allocation[i] for i in ids]
    s2=fsum((z-offsets[i])**2 for i in ids for z in centered[i])/nu
    if s2<=0:raise ArithmeticError("Degenerate within-pattern dispersion, check data")
    ell=fsum(p[i]*d[i]*fsum((base[i],-obs[i][0],-offsets[i])) for i in ids)
    tc=float(t.isf(a/2,nu));cv=float(chi2.isf(a/2,nu))
    lo=nu*s2/cv; B=fsum((ell,tc*v*sqrt(s2)))
    basic=fsum((q,2*B,-e*lo))
    w=min(B,q/e)
    refined=fsum((q,2*w,-e*lo,-e*(w/q)*w)) if q else basic
    if not all(map(isfinite,(q,v,s2,ell,tc,cv,lo,B,basic,refined))):
        raise ArithmeticError("Nonfinite intermediate value")
    if refined>basic+128*ulp(max(1.,abs(basic),abs(refined))):raise ArithmeticError("Order check failed")
    return Result(n,nu,q,ell,v,s2,lo,B,basic,refined)
