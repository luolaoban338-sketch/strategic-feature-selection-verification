"""Pre-outcome validation. All observations here are deterministic fixtures."""
import sys,math,itertools
import model as q
import numpy as np
import analysis as a
from fractions import Fraction
from scipy.special import rel_entr
def check_design():
    import csv
    with (q.PAT/'tables/design.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    x = {key: np.array([int(row[field]) for row in rows])
         for key,field in [('count','count'), ('k','minimax')]}
    assert q.P['verify']==3840 and q.P['nested']==256
    used=set()
    for sub,pilot,keep,ix,owners in q.allocations(x):
        k=sub['k']
        assert set(keep).isdisjoint(set(pilot)) and set(pilot)>=used
        assert set(pilot)|set(keep)==set(range(3840))
        g=np.repeat(np.arange(80),x['k'])
        assert (g[keep]==owners).all()
        assert (np.ptp(g[pilot].reshape(-1,3),axis=1)==0).all()
        assert np.array_equal(np.bincount(g[keep]),k)
        assert k.min()>=4
        used=set(pilot)
        exact=x['k'].copy()
        for j in range(len(used)//3):
            pos=min((Fraction(int(x['count'][i]),int(t)-3),i) for i,t in enumerate(exact) if t>=7)[1]
            exact[pos]-=3
        assert np.array_equal(k,exact)
        if not len(pilot):continue
        y=np.sin(np.arange(3840*16).reshape(16,-1)*.853)
        y+=np.arange(3840)%5
        gap=np.diff(np.sort(y[:,pilot].reshape(len(y),-1,3),axis=2),n=2,axis=2)[:,:,0]
        top=np.take_along_axis(gap,np.argsort(-abs(gap),axis=1,kind='stable')[:,:6],axis=1)
        signal=np.where((top>0).all(1),1,np.where((top<0).all(1),-1,0))
        assert np.array_equal(signal,q.direction(y,pilot))
        assert np.array_equal(-signal,q.direction(-y,pilot))
        z=y.copy();z[:,keep]=-123456.78
        assert np.array_equal(signal,q.direction(z,pilot))
        z[:]=0
        z[:,pilot[2:18:3]]=3.
        z[:,pilot[18]]=-3.
        assert (q.direction(z,pilot)==1).all()
        z[:,pilot[18]]=-3.1
        assert (q.direction(z,pilot)==0).all()
        z[:]=1
        assert (q.direction(z,pilot)==0).all()
def check_triples():
    def center(z):return np.mean([sorted(t)[1] for t in itertools.combinations(z,3)])
    for k in range(4,15):
        for y in [np.cos(np.arange(k)),np.arange(k)%3,np.ones(k)]:
            y=np.asarray(y,dtype=float)
            v,j,r=q.triples(y[None,:],np.array([k]),np.array([-1.4]),4.)
            mu=center(y)
            assert abs(v[0,0]-mu)<1e-12
            wanted=(k-1)/k*sum((center(np.delete(y,i))-mu)**2 for i in range(k))
            assert abs(j[0,0]-wanted)<1e-12
            assert abs(r[0,0]-np.minimum((y+1.4)**2,4).mean())<1e-12
def check_decisions():
    # Rejecting S stops J. Approval of S remains a release even if J replaces it.
    c=np.array([[1,23,47,47],[4,44,4,44],[0,0,0,0],[1,19,19,1],[31,31,31,31]],dtype=np.uint8)
    e=np.array([[1,1],[0,1],[0,0],[1,0],[1,1]],bool)
    w=np.array([[2,1,0],[2,3,1],[1,2,3],[2,1,3],[2,1,1]])
    a.audit_code(c,e,w)
    for wrong in (0,3,5,15,16,31,63):
        z=c.copy();z[0,0]=wrong
        try:a.audit_code(z,e,w)
        except AssertionError:pass
        else:raise AssertionError('changed path accepted')
    bad=np.array([[0,1,0]]*5,bool)
    assert a.flags(c,bad)[0].tolist()==[False,True,True,True]
    assert a.choice(bad,c>>4)[0].tolist()==[False,True,False,False]
    # S-only vs baseline, then smaller loss with more releases.
    d=a.metrics(dict(W=np.array([2.8]),any=np.array([.05])),dict(W=np.array([3.]),any=np.array([.03])))
    assert abs(d['net'][0]-.18)<1e-12 and d['gain'][0]>0 and d['risk'][0]>0
    z=np.zeros(a.n);z[:29]=1
    assert a.ci(z,36)['sign'] is None
    z[29]=1
    assert a.ci(z,36)['sign']==1 and a.ci(-z,36)['sign']==-1
    assert a.ci(np.ones(a.n),36)['sign'] is None
    for r in (0,3,101,1000):
        p=r/(a.n*a.m)
        u=a.upper(r,a.n,a.m,1,15)
        kl=rel_entr(p,u)+rel_entr(1-p,1-u)
        assert p<u and abs(kl-math.log(300)/a.n)<1e-11
def check_contingencies():
    pop=np.zeros((a.n,3))
    pop[:,1:]=[2,3]
    counts=np.arange(a.n)%128
    assert np.array_equal(a.average(pop,counts,counts),5*counts/256)
    mock={}
    for i,d in enumerate(a.sc):
        for j,h in enumerate(a.methods):
            t=(np.arange(a.n)%(2+j+i))/100000
            mock[d,h]=dict(W=t*2,any=t,final=t,adopted=t,test_W=t)
    out=a.comparisons(mock)
    assert len(out['primary'])==36 and len(out['decomposition'])==72
    for row in out['primary']:
        assert (row['metric']=='risk')==(row['estimate']>0)
if __name__=='__main__':
    assert __debug__ and sys.dont_write_bytecode
    for test in (check_design,check_triples,check_decisions,check_contingencies):
        test();print('PASS',test.__name__)
