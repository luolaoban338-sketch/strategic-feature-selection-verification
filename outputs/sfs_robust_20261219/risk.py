"""Population risk and the 25-out-of-30 search for Figure 4.
enumerate25 accepts a problem with Sigma, theta, G, sigma2 and features,
a 30 by 3 matrix of exposures, and the ten penalty values.
"""
import itertools
import json
from pathlib import Path
import numpy as np

DS = np.asarray(json.loads(Path(__file__).with_name("protocol.json").read_text("utf8"))["delta"], float)

def evaluate(t,policy,lam,support,b,pred,noise,q0,a,b1,c,rho='',k1=''):
    """Evaluate one fixed vector. The fit, S and lambda do not adapt to the shock."""
    clean=pred+noise
    def loss(q):return clean+(q0+t*q)**2
    d=dict(delta=t,rho=rho,k1=k1,policy=policy)
    d['lambda']=lam
    d.update(support=support,base=loss(0),A=loss(a),B=loss(b1),worst=loss(max(a,b1)),clean=clean,
             C=loss(c),AB=loss(a+b1),ABC=loss(a+b1+c),pred=pred,noise=noise,q0=q0,qA=a,qB=b1,qC=c,
             beta='|'.join(str(float(x)) for x in b))
    return d

def enumerate25(prob,W,lams):
    """All C(30,5)=142506 exclusions, at 10 lambdas. Blocked direct 25x25 solves.
    Store only base risk, shift and directional exposure needed for optimization."""
    drops=np.array(list(itertools.combinations(range(30),5)),dtype=np.int16)
    masks=np.ones((len(drops),30),bool)
    masks[np.arange(len(drops))[:,None],drops]=False
    keep=np.nonzero(masks)[1].reshape(-1,25)
    grid=np.empty((len(keep),len(lams),3))
    for off in range(0,len(keep),2048):
        s=keep[off:off+2048]
        ix=np.arange(len(s))[:,None]
        gram=prob.Sigma[s[:,:,None],s[:,None,:]]
        rhs=prob.Sigma[s]@prob.theta
        B=np.zeros((len(s),30))
        for j,lam in enumerate(lams):
            B[ix,s]=np.linalg.solve(gram+(lam+1e-10)*np.eye(25),rhs[:,:,None])[:,:,0]
            diff=B-prob.theta
            pred=np.sum((diff @ prob.Sigma)*diff,axis=1)
            q=np.sum((B@prob.G)*B,axis=1)
            exposure=(B*B)@W
            grid[off:off+len(s),j,:]=np.column_stack((pred+prob.sigma2,q,exposure[:,:2].max(axis=1)))
    assert np.isfinite(grid).all() and grid.shape==(142506,10,3)
    clean,q,u=np.moveaxis(grid,-1,0)
    base=clean+q*q
    results=[];profile=[]
    for t in DS:
        loss=clean+(q+t*u)**2
        valid=np.flatnonzero(loss<=loss.min()+1e-12)
        winner=valid[np.argmin(base.ravel()[valid])]
        i,j=np.unravel_index(winner,loss.shape)
        results.append((tuple(keep[i]),lams[j],float(loss[i,j])))
        for col,l in enumerate(lams):
            m=int(loss[:,col].argmin())
            profile.append(dict(delta=t,lam=l,minimum=loss[m,col],base=base[m,col],global_ties_at_1e_minus12=int(len(valid)),dropped='|'.join(prob.features[j] for j in drops[m])))
    return results,profile

