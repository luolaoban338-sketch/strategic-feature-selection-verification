"""Supplemental numerical check. The gap-density and quadrature grid are taken verbatim from the pinned December 24 spacing.py."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import sys,itertools,json,hashlib,math
import numpy as np
from fractions import Fraction as F
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss,legvander,legint,legval
here=Path(__file__).resolve().parent
import io,csv
here=Path(__file__).resolve().parent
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
def quadrature(k,q):
    t,w,sf=grid(k)
    pos,neg=[density(t.ravel(),s,q).reshape(t.shape) for s in [1,-1]]
    a,b=sf(pos),sf(neg)
    other=1-a-b
    assert abs(np.sum(w*(pos+neg))-1)<1e-10
    assert np.all((other>0)&(other<=1))
    ans={}
    for labels in [960,1536,2178]:
        n=labels//3
        f=6*math.comb(n,6)*w*other**(n-6)
        correct=float(np.sum(f*a**5*pos))
        wrong=float(np.sum(f*b**5*neg))
        assert abs(np.sum(f*(a+b)**5*(pos+neg))-1)<1e-9
        # Equivalent expression conditioning instead on the seventh largest gap.
        check=7*math.comb(n,7)*w*other**(n-7)*(pos+neg)
        for p,r in [(correct,a),(wrong,b)]:assert abs(np.sum(check*r**6)-p)<1e-10
        ans[labels]=[correct,wrong]
    return ans
def evaluate():
    coarse=quadrature(24,32)
    precise=quadrature(36,48)
    assert max(abs(coarse[m][j]-precise[m][j]) for m in precise for j in [0,1])<1e-10
    return precise
def load(name):
    with (here/'tables'/(name+'.csv')).open(encoding='utf8',newline='') as fp:return list(csv.DictReader(fp))
def actual(precise):
    alarms=load('alarms')
    info={(r['mode'],r['rule'],r['metric']):r for r in load('information')}
    effects={(r['mode'],r['rule']):r for r in load('contrasts') if r['control']=='A90'}
    out=[]
    for x in alarms:
        d=x['mode'];m=int(x['pilot']);rule='S'+str(m)
        if d not in 'OPN':continue
        pos,neg=precise[m]
        if d=='N':pos,neg=neg,pos
        if d=='O':pos=neg=1/64
        assert abs(pos+neg-float(x['theory']))<1e-10
        row=dict(mode=d,pilot=m)
        for k,p0 in [('positive',pos),('negative',neg)]:
            row[k+'_probability']=p0
            row[k+'_count']=int(x['pos_count' if k=='positive' else 'neg_count'])
            row[k+'_expected']=p0*1048576
            row[k+'_observed']=float(x[k])
        for k in ('gain','risk','net'):
            free=pos*float(effects[d,'R80'][k])+neg*float(effects[d,'M80'][k])
            ref=info[d,rule,k]
            crossed=float(ref['perfect'])+float(ref['imperfect_minus_perfect'])
            paid=float(ref['observed'])
            row['free_'+k]=free
            row['paid_'+k]=paid
            row['cross_check_'+k]=crossed-free
        out.append(row)
    return out
def main():
    assert __debug__ and sys.dont_write_bytecode
    precise=evaluate()
    if sys.argv[1:]==['--theory']:
        print(precise);return
    rows=actual(precise)
    assert len(rows)==9
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    p=here/'tables'/'alarm_model.csv'
    if sys.argv[1:]==['--create']:
        with p.open('xb') as f:f.write(stream.getvalue().encode())
    else:assert sys.argv[1:]==['--check']
    assert p.read_bytes()==stream.getvalue().encode()
    print('Verified signs and free-signal expectation',len(rows))
if __name__=='__main__':main()