"""Design and arithmetic for a fixed subset of positions. Research draft only."""
from dataclasses import dataclass
import math
import numpy as np
from frame import nominal,_vector,Certificate

@dataclass(frozen=True)
class SubsetCertificate:
    inner: Certificate
    m: int
    n: int
    omitted_surcharge: float
    full_upper: float
    safe: bool

def _fixed(frame,models):
    ids=tuple(frame)
    if len(ids)<2 or len(set(ids))!=len(ids):raise ValueError("Unique complete frame IDs required")
    if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(str,int,np.integer)) for i in ids):
        raise ValueError("Use position IDs")
    rows=tuple(_vector(v) for v in models)
    if not rows or any(v.size!=len(ids) for v in rows):raise ValueError("Incomplete prediction rows")
    return ids,rows

def plan(frame,anchor,proposals,n):
    """Equal proposal weights. Choose positions before reading labels. Keep anchor order."""
    ids,(a,*p)=_fixed(frame,[anchor,*proposals])
    if not p or isinstance(n,(bool,np.bool_)) or not isinstance(n,(int,np.integer)) or not 2<=n<=len(ids):
        raise ValueError("Expected at least one proposal and 2..m design positions")
    with np.errstate(all="raise"):
        score=np.sum([(v-a)**2 for v in p],axis=0)
        if not np.isfinite(score).all():raise ArithmeticError("Unusable design score")
        use=np.sort(np.argsort(-score,kind="stable")[:n])
    return tuple(ids[k] for k in use)

def evaluate(frame,planned,observed_ids,anchor,proposal,labels,*,epsilon=.01,alpha=.05):
    """'planned' is an immutable input from a preceding design step, never derived from labels."""
    ids,(a,b)=_fixed(frame,[anchor,proposal])
    if isinstance(epsilon,(bool,np.bool_)) or not math.isfinite(epsilon) or epsilon<=0:
        raise ValueError("Strictly positive finite margin required")
    order={x:i for i,x in enumerate(ids)}
    planned=tuple(planned)
    if not set(planned).issubset(order):raise ValueError("Off-frame position")
    loc=np.asarray([order[j] for j in planned],dtype=int)
    part=nominal(planned,observed_ids,a[loc],b[loc],labels,epsilon=epsilon,alpha=alpha)
    m=len(ids);n=len(loc)
    omit=np.ones(m,bool);omit[loc]=False
    with np.errstate(all="raise"):
        delta=b[omit]-a[omit]
        extra=float(np.sum(delta**2))*((1+part.epsilon)/part.epsilon)/m
    if not math.isfinite(extra):raise ArithmeticError("Overflow in omitted discrepancy")
    upper=math.fsum([part.difference_upper*(n/m),extra])
    if not np.array_equal(a,b) and (abs(upper)<=64*np.finfo(float).eps*max(1.,extra,abs(part.difference_upper))):
        # Identical observed predictions + nonzero unobserved discrepancy also
        # receives no certificate when the bound would round to zero.
        raise ArithmeticError("Near zero, high-precision verification required")
    return SubsetCertificate(part,m,n,extra,upper,upper<=0)
