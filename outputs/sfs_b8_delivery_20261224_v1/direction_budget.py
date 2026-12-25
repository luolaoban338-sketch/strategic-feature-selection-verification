"""Exact upper bounds for a pilot alarm. No fitting or simulated data.
Check the one-direction and unknown-direction cases by rational arithmetic.
"""
from pathlib import Path
from math import comb
from fractions import Fraction as F
import json,sys,csv,io,hashlib
H=Path(__file__).resolve().parent
K=H.parent/'sfs_b12_20261224'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bound(m,two=False):
    # The joint distribution includes the otherwise hidden flag positions.
    den=400**m
    total=(2*399**m-398**m if two else 399**m)
    # Null probability of all potentially useful observations <= alpha.
    if total*20<=den:return F(1),None
    # Remove complete low-ratio layers until the alpha boundary is reached.
    null=total
    alt=den
    for k in range(m+1):
        a=comb(m,k)*398**(m-k)*2**k
        ratio=2**max(0,k-int(two))
        b=a//ratio
        assert b*ratio==a
        null-=b;alt-=a
        if 20*null<=den:
            assert 0<=den-20*null<=20*b
            return F(20*alt+ratio*(den-20*null),20*den),k
    raise AssertionError()
def independent(m,two):
    # Direct allocation from the largest likelihood ratios to the smallest.
    den=400**m
    left=den
    accepted=0
    prob=1
    for k in range(m,-1,-1):
        cost=prob*(2 if two and k else 1)
        use=min(left,20*cost)
        accepted+=use*2**max(0,k-int(two))
        left-=use
        if left==0:break
        prob=prob*398*k//(m-k+1)
    return F(accepted,20*den)
def first(target,two):
    a,b=-1,3840
    while a+1<b:
        q=(a+b)//2
        if bound(q,two)[0]<target:a=q
        else:b=q
    lo,hi=bound(a,two)[0],bound(b,two)[0]
    assert lo<target<=hi
    assert lo==independent(a,two) and hi==independent(b,two)
    return dict(target=float(target),labels=b,remaining=3840-b,before=float(lo),at=float(hi))
def run():
    c=K/'protocol.json'
    assert sha(c)=='d993bac52c391e29407ffca6b3172007405df834822f13eff4d2e8b922e1da2d'
    assert '.005' in json.loads(c.read_bytes())['design']
    result=dict(protocol=sha(c),script=sha(Path(__file__)),alpha=.05,flag_probability=.005,
        scope='Analytic ideal upper bound only. Fixed independent pilot size. Translation within each group and common positive rescaling leave the alarm unchanged. Unknown direction uses equal mixture and bounds worst-direction detection, not correct sign classification.')
    for two,tag in [(False,'positive'),(True,'either')]:
        cutoffs=[first(t,two) for t in [F(1,2),F(4,5),F(9,10),F(19,20),F(1)]]
        grid=[]
        for m in [0,1,2,64,128,256,384,480,512,640,768,816,960,1024,1152,1280,1440,1536,1920,3840]:
            v,k=bound(m,two)
            assert v==independent(m,two) and v>=bound(max(0,m-1),two)[0] and v<=1
            if not two and k==2:
                assert v==F(6,5)-4*F(399,400)**m+3*F(199,200)**m+F(m,200)*F(199,200)**(m-1)
            grid.append(dict(labels=m,remaining=3840-m,power_limit=float(v),boundary=k))
        result[tag]=dict(cutoffs=cutoffs,grid=grid)
        print(tag,[(x['labels'],round(x['power_limit']*100,3)) for x in grid])
        print(cutoffs)
    assert all(x['power_limit']>=y['power_limit'] for x,y in zip(result['positive']['grid'],result['either']['grid']))
    out=H/'direction_budget.json'
    payload=(json.dumps(result,allow_nan=False,indent=2)+'\n').encode()
    if sys.argv[1:]==['--create']:
        with out.open('xb') as f:f.write(payload)
    else:assert sys.argv[1:]==['--check'] and out.read_bytes()==payload
    print('PASS',sha(out))
if __name__=='__main__':
    assert __debug__ and sys.dont_write_bytecode
    run()
