"""Deterministic quadrature for a separate skew alarm. No new simulation or fitted models."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import sys,itertools,json,hashlib,math
import numpy as np
from fractions import Fraction as F
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss,legvander,legint,legval
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prior=here.parent/'sfs_b10_20261224/tables/results.json'
assert sha(prior)=='83ea5c1d53770413e20ef980be4bf1816c67a85ee1d65dface8bf96faa85148e'
old=json.loads(prior.read_bytes())['diagnostic']
def phi(z):
    return np.exp(-.5*z*z)/math.sqrt(2*math.pi)
def density(t,direction,q,normal=False):
    """D=w+u-2v, u<=v<=w. Condition on the linear contrast and middle value v."""
    x,wt=leggauss(q)
    result=np.zeros_like(t)
    for a,b,c in itertools.product([1.] if normal else [1.,12.],repeat=3):
        # A truncated component is twice its Gaussian density on one half-line.
        fac=1. if normal else math.prod(.995 if z==1 else .01 for z in (a,b,c))
        ac=a*a+c*c
        var=ac+4*b*b
        zsd=math.sqrt(var)
        vm=-2*b*b*t/var
        vs=b*math.sqrt(ac/var)
        # In standardized v-coordinates insert both breakpoints, 0 and -t.
        split=np.broadcast_to(np.arange(-12.,12.1,2.),(len(t),13))
        edges=np.sort(np.column_stack((split,np.clip(-vm/vs,-12,12),np.clip((-t-vm)/vs,-12,12))),axis=1)
        rad=np.diff(edges,axis=1)/2
        z=edges[:,:-1,None]+rad[:,:,None]*(x+1)
        v=vm[:,None,None]+vs*z
        # Conditional on v, u+w = 2v+t.  w>=v is then automatic if u<=v.
        s=2*v+t[:,None,None]
        um=a*a*s/ac
        us=a*c/math.sqrt(ac)
        lo=np.full_like(v,-np.inf)
        hi=v
        if a==12:
            if direction>0:lo=np.maximum(lo,0)
            else:hi=np.minimum(hi,0)
        if c==12:
            if direction>0:hi=np.minimum(hi,s)
            else:lo=np.maximum(lo,s)
        left=(lo-um)/us;right=(hi-um)/us
        prob=np.where(left>0,ndtr(-left)-ndtr(-right),ndtr(right)-ndtr(left))
        prob=np.maximum(prob,0)
        if b==12:prob=np.where(v*direction>0,prob,0.)
        result+=6*fac*phi(t/zsd)/zsd*np.sum(prob*phi(z)*wt*rad[:,:,None],axis=(1,2))
    return result
def grid(k):
    edges=np.r_[np.arange(0.,13.),14.,16.,18.,20.,23.,26.,29.,32.,36.,40.,46.,52.,60.,70.,80.,95.,110.,135.,160.,195.,240.,300.,360.]
    x,weights=leggauss(k)
    half=np.diff(edges)/2
    t=edges[:-1,None]+half[:,None]*(x+1)
    weights=half[:,None]*weights
    # Integrate each local Legendre interpolant from a Gauss node to the right endpoint.
    V=legvander(x,k-1)
    coef=legint(np.eye(k),axis=0)
    mat=(legval(1.,coef)[:,None]-legval(x,coef)).T @ np.linalg.inv(V)
    def survival(y):
        mass=np.sum(y*weights,axis=1)
        rest=np.r_[np.cumsum(mass[::-1])[-2::-1],0.]
        sf=rest[:,None]+half[:,None]*(y@mat.T)
        assert np.min(sf)>-1e-13
        return np.maximum(0,sf)
    return t,weights,survival
def power(k,q):
    t,wt,survive=grid(k)
    p,n=[density(t.ravel(),direction,q).reshape(t.shape) for direction in [1,-1]]
    sp,sn=survive(p),survive(n)
    common=1-sp-sn
    assert np.min(common)>0 and np.max(common)<=1
    p0,n0=[float(np.sum(d*wt)) for d in [p,n]]
    actual=float(np.sum(wt*t*(p-n)))
    expected=3*(.06*math.sqrt(2/math.pi)-old['median_before_centering'])
    y=np.linspace(0,14,50)
    pure=np.max(np.abs(density(y,1,q,True)-math.sqrt(6)*phi(y/math.sqrt(6))*ndtr(-y/math.sqrt(2))))
    rows=[];gaps=[];first={};last=0.
    for num in range(6,1025):
        f=6*math.comb(num,6)*wt*common**(num-6)
        a=float(np.sum(f*sp**5*p))
        b=float(np.sum(f*sn**5*n))
        ctrl=float(np.sum(f*(sp+sn)**5*(p+n)))
        if num>=7:
            alt=7*math.comb(num,7)*wt*common**(num-7)*(p+n)*(sp**6+sn**6)
            gaps.append(abs(a+b-np.sum(alt)))
        for percent in [50,80,90]:
            if a+b>=percent/100 and str(percent) not in first:
                first[str(percent)]=dict(labels=3*num,remaining=3840-3*num,previous=last,achieved=a+b)
        last=a+b
        if num in [6,85,160,256,320,344,345,384,448,512,640,768,896,960,1024]:
            rows.append(dict(triples=num,labels=3*num,remaining=3840-3*num,positive=a,negative=b,power=a+b,unit=ctrl))
    diag=dict(mass=p0+n0,positive_mass=p0,moment=actual,expected=expected,
              n6_gap=abs(p0**6+n0**6-rows[0]['power']),
              normalization_error=max(abs(x['unit']-1) for x in rows),normal_error=float(pure),
              seventh_error=float(max(gaps)),cutoffs=first)
    print(k,q,diag,flush=True)
    print([(r['labels'],round(r['power'],7)) for r in rows],flush=True)
    return diag,rows
def ideal(m):
    den=400**m
    null=2*399**m-398**m;alt=den
    if 32*null<=den:return 1.
    for k in range(m+1):
        mass=math.comb(m,k)*398**(m-k)*(2 if k else 1)
        ratio=2**max(0,k-1)
        null-=mass;alt-=mass*ratio
        if 32*null<=den:return float(F(32*alt+ratio*(den-32*null),32*den))
    raise AssertionError()
def main():
    a,low=power(18,20)
    b,high=power(26,32)
    c,out=power(36,48)
    gap=max(abs(x['power']-y['power']) for x,y in zip(high,out))
    print('convergence',gap)
    assert max(gap,abs(c['mass']-1),abs(c['moment']-c['expected']),c['n6_gap'],c['normalization_error'])<1e-8
    assert max(c['normal_error'],c['seventh_error'])<1e-9
    assert all(1/32<=t['power']<=ideal(t['labels']) for t in out)
    assert all(b['cutoffs'][i]['labels']==c['cutoffs'][i]['labels'] for i in ['50','80','90'])
    result=dict(script=sha(Path(__file__)),basis=sha(prior),method='Deterministic Gaussian quadrature. Fixed sample size. No Monte Carlo or refit.',
                null=1/32,ideal_960=ideal(960),diagnostics=[a,b,c],change=gap,rows=out)
    p=here/'spacing.json'
    if sys.argv[1:]==['--create']:
        with p.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2,allow_nan=False)
    elif sys.argv[1:]==['--check']:
        stored=json.loads(p.read_bytes())
        assert stored['script']==result['script'] and stored['basis']==result['basis']
        for r,s in zip(stored['rows'],result['rows'],strict=True):
            for field in s:assert abs(s[field]-r[field])<1e-10
    else:assert sys.argv[1:]==['--preview']
if __name__=='__main__':
    assert __debug__ and sys.dont_write_bytecode
    main()
