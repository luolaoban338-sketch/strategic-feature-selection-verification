"""Paired B13 estimators and decision checks. Inputs are in-memory arrays."""
from pathlib import Path
import math
import json
import numpy as np
from limits import upper

P=json.loads(Path(__file__).with_name('protocol.json').read_text('utf8'))
modes=P['modes'];methods=P['methods']
n=P['blocks'];m=P['nested'];p=P['reps']
assert (n,m,p)==(4096,256,16384)

def se(x):return float(np.std(x,ddof=1)/math.sqrt(n))
def mean(x):return float(np.mean(x))
from scipy.stats import t as student
from functools import lru_cache
sc=P["scenarios"]; ms=P["pilots"]
primary_rules=['S'+str(v) for v in ms]
@lru_cache(None)
def critical(family):
    return float(student.isf(.025/family,n-1))
def ci(x,family):
    assert x.shape==(n,) and np.isfinite(x).all()
    v=mean(x);s=se(x);nz=int(np.count_nonzero(abs(x)>1e-15))
    width=critical(family)*s
    ok=nz>=30 and s>0
    return dict(estimate=v,se=s,lo=v-width,hi=v+width,nonzero=nz,eligible=ok,family=family,
                sign=(1 if v>width else -1 if v< -width else 0) if ok else None,
                first=mean(x[:n//2]),second=mean(x[n//2:]),drop_max=float(max(abs(x-v))/(n-1)))
def flags(code,bad):
    return ((code&2!=0)&bad[:,1:2])|((code&8!=0)&bad[:,2:3])
def choice(x,sel):
    return x[np.arange(x.shape[0])[:,None],sel]
def average(x,s,j):
    return x[:,0]+((x[:,1]-x[:,0])*s+(x[:,2]-x[:,0])*j)/m
def metrics(alt,ref):
    gain=ref['W']-alt['W']
    risk=alt['any']-ref['any']
    return dict(gain=gain,risk=risk,net=gain-risk)
def fetch(data,d,rule):
    if d=='MIX':
        return {k:sum(data[b,rule][k] for b in 'OPN')/3 for k in data['O',rule]}
    return data[d,rule]
def comparisons(data):
    tests={'primary':[], 'd80':[], 'decomposition':[]}
    desc=[]; cost=[]; misc=[]
    for d in ['MIX',*sc]:
        models={rule:fetch(data,d,rule) for rule in methods}
        for rule,a in models.items():
            desc.append(dict(mode=d,rule=rule,**{k:mean(v) for k,v in a.items()}))
            for c in P['costs']:
                cost.append(dict(mode=d,rule=rule,cost=c,loss=mean(a['W']+c*a['any']),
                                  net=mean(models['A90']['W']-a['W']-c*(a['any']-models['A90']['any']))))
            for ref in ['A90','D80','R80']:
                b=models[ref]
                Y=metrics(a,b)
                g,r=mean(Y['gain']),mean(Y['risk'])
                misc.append(dict(mode=d,rule=rule,control=ref,gain=g,risk=r,net=g-r,
                                 test_gain=mean(b['test_W']-a['test_W']),final_change=mean(a['final']-b['final']),
                                 adoption_change=mean(a['adopted']-b['adopted']),
                                 break_even=g/r if r and g/r>0 else None))
        if d not in ['MIX','O','P','N']:continue
        def contrast(key,rule,ref,family):
            vals=metrics(models[rule],models[ref])
            for metric,x in vals.items():
                tests[key].append(dict(mode=d,rule=rule,control=ref,metric=metric,**ci(x,family)))
            return vals
        for v in ms:
            a='S'+str(v);short='A'+str(v)
            effect=contrast('primary',a,'A90',36)
            contrast('d80',a,'D80',36)
            shrink=contrast('decomposition',short,'A90',72)
            route=contrast('decomposition',a,short,72)
            for key,x in effect.items():assert max(abs(x-shrink[key]-route[key]))<1e-14
    assert [len(z) for z in tests.values()]==[36,36,72]
    return dict(**tests,estimates=desc,costs=cost,contrasts=misc)
def audit_code(c,e,w):
    assert c.dtype==np.uint8 and (c<48).all()
    approveS=c&2!=0;approveJ=c&8!=0; submitS=c&1!=0;submitJ=c&4!=0
    assert np.array_equal(submitS,np.broadcast_to(e[:,0:1],c.shape))
    assert np.array_equal(submitJ,e[:,1:2]&(~submitS|approveS))
    assert not ((approveS&~submitS)|(approveJ&~submitJ)).any()
    expected=np.where(approveJ&(~approveS|(w[:,2:3]<w[:,1:2])),2,approveS.astype(int))
    assert np.array_equal(c>>4,expected)
def paired(d,a,b,c,old,bad,W):
    choice0,choice1=old>>4,c>>4
    u,v=flags(old,bad),flags(c,bad)
    gain=choice(W,choice0)-choice(W,choice1)
    masks={'prevented':u&~v,'added':~u&v,'shared':u&v,'neither':~u&~v}
    ans=dict(mode=d,rule=a,control=b,changed=int((choice0!=choice1).sum()),gain=mean(gain),risk=mean(v)-mean(u))
    for name,mask in masks.items():
        ans[name]=int(mask.sum())
        ans[name+'_gain']=float(gain[mask].sum()/gain.size)
    assert sum(ans[x] for x in masks)==gain.size
    assert abs(sum(ans[x+'_gain'] for x in masks)-ans['gain'])<1e-13
    return ans
def diagnose(d,v,alarm,c,old,bad,W):
    delta=flags(c,bad).astype(int)-flags(old,bad)
    gain=choice(W,old>>4)-choice(W,c>>4)
    assert np.all(c[alarm==0]==old[alarm==0])
    out=[]
    for value in [1,0,-1]:
        mask=alarm==value
        out.append(dict(mode=d,pilot=v,signal=value,count=int(mask.sum()),
            changed=int(((c!=old)&mask).sum()),switched=int((((c>>4)!=(old>>4))&mask).sum()),
            gain_contribution=mean(gain*mask),risk_contribution=mean(delta*mask),
            net_contribution=mean((gain-delta)*mask)))
    return out

