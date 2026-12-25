"""An arithmetic reference, not an experiment launcher.

Each vector represents a COMPLETE, equally weighted fixed frame. Positions must
align and have independent fresh labels. The wrapper cannot verify independence,
homoskedasticity, prior data access or precommitment. No fitting, disk I/O,
sampling, model selection or protocol changes are performed here.
"""
from dataclasses import dataclass
import math
from numbers import Real
import numpy as np
from scipy.stats import t

@dataclass(frozen=True)
class Certificate:
    m: int
    epsilon: float
    alpha: float
    projection: float | None
    scale: float | None
    t_critical: float
    inflation: float
    nominal_lower: float
    difference_upper: float
    safe: bool
    identical_nominal_predictions: bool

def _vector(x):
    if np.ma.isMaskedArray(x):raise ValueError("Masked vectors are unsupported")
    if not isinstance(x,np.ndarray) and any(np.ma.isMaskedArray(v) for v in x):
        raise ValueError("Masked elements are unsupported")
    y=np.asarray(x)
    if y.ndim!=1 or y.dtype.kind not in "uif": raise ValueError("Expected real vectors")
    if y.dtype.kind in "ui" and any(abs(int(v))>2**53 for v in y):
        raise ValueError("Large integer, unsafe conversion")
    if y.dtype.kind=="f" and y.dtype.itemsize>8:raise ValueError("Use float64 predictions")
    z=y.astype(np.float64)
    if not np.isfinite(z).all(): raise ValueError("Nonfinite input")
    if not isinstance(x,np.ndarray) and any(isinstance(v,(bool,np.bool_)) or
        (isinstance(v,(int,np.integer)) and abs(int(v))>2**53) for v in x):
        raise ValueError("Incompatible numeric sequence")
    return z

def nominal(frame_ids,observed_ids,anchor,proposal,observed,*,epsilon=0.01,alpha=0.05):
    """One proposal only. Identical feature rows still have distinct position IDs.

    Bound is for N(proposal) - (1+epsilon) N(anchor), with model-specific
    nominal shifts already included. An exact zero contrast is safe. Upper
    bounds for tiny nonzero contrasts are never rounded or compared to a
    positive tolerance. No inference for worst-case loss follows.
    """
    frame_ids=tuple(frame_ids); observed_ids=tuple(observed_ids)
    if len(frame_ids)<2 or frame_ids!=observed_ids or len(set(frame_ids))!=len(frame_ids):
        raise ValueError("Complete ordered position identifiers required")
    if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(str,int,np.integer)) for i in frame_ids+observed_ids):
        raise ValueError("Use integer or string position identifiers")
    m=len(frame_ids)
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Real) for v in (alpha,epsilon)):
        raise ValueError("Invalid probability or budget")
    alpha=float(alpha);epsilon=float(epsilon)
    if not 0.<alpha<1. or not math.isfinite(epsilon) or epsilon<0:
        raise ValueError("Invalid probability or budget")
    a,b,y=map(_vector,[anchor,proposal,observed])
    if any(v.shape!=(m,) for v in (a,b,y)):raise ValueError("Incomplete or incompatible frame")
    with np.errstate(over="raise",invalid="raise",divide="raise",under="raise"):
        h1=float(t.isf(alpha/2,m-1))
        if not math.isfinite(h1) or h1<=0: raise ArithmeticError("Unusable t threshold")
        x=-math.log(alpha/2)
        k=1+2*math.sqrt(x/m)+2*x/m
        r=a-y; d=b-a
        ss=float(np.sum(r*r))
        lower=ss/m/k
        same=np.array_equal(b,a)
        if same:
            # D = -epsilon N0. A deterministic upper bound of zero suffices.
            return Certificate(m,epsilon,alpha,None,None,h1,k,lower,0.,True,True)
        mag=math.hypot(*d)
        if not math.isfinite(mag) or mag<=0: raise ArithmeticError("Invalid direction")
        u=d/mag
        z=float(np.sum(u*r))
        resid=r-z*u
        s=math.sqrt(float(np.sum(resid*resid))/(m-1))
        terms=(mag*mag/m,2*mag*z/m,2*mag*h1*s/m,-epsilon*lower)
        if not all(math.isfinite(v) for v in (*terms,z,s,lower)): raise ArithmeticError("Nonfinite diagnostic")
        upper=math.fsum(terms)
        # Raise rather than silently approving a sign determined by roundoff.
        margin=64*np.finfo(float).eps*max(1.,math.fsum(abs(v) for v in terms))
        if abs(upper)<=margin:raise ArithmeticError("Near zero, high-precision verification required")
        return Certificate(m,epsilon,alpha,z,s,h1,k,lower,upper,upper<=0,False)
