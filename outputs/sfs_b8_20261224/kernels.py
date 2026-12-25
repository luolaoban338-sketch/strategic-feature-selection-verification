"""B7 matched errors, fixed B6 selector and refinement."""
import numpy as np
import json,hashlib
from pathlib import Path
P=json.loads(Path(__file__).with_name("protocol.json").read_text("utf8"))
LAM=np.array(P["lambdas"])
TIE,GUARD,MULT=P["tie"],P["guard"],1+P["cap"]
DELTAS=P["delta"]

def noisegen(r,split,shape):
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([P['seed'],r,split])))
    ids=None if split==4 else rng.integers(0,5000,size=shape)
    z=rng.standard_normal(shape)
    return ids,z,rng

def shock(z,rng,counts,d):
    if d==0:return z
    if d==1:return z*np.where(counts<=50,4.,1.)/np.sqrt(1+15*1045/5000)
    if d==2:return z/np.sqrt(rng.chisquare(3,size=z.shape))
    assert d==3
    return z*np.where(rng.random(z.shape)<.005,12.,1.)/np.sqrt(1+143*.005)

def draw(law, rep, split):
    _,theta,Z,counts,noise,_,_=law
    r,d=divmod(rep,4)
    ids,z,rng=noisegen(r,split,P["sizes"][split])
    eps=shock(z,rng,counts[ids],d)*np.sqrt(noise)
    X=Z[ids]
    return X,X@theta+eps,hashlib.sha256(ids.astype("<i8").tobytes()+eps.astype("<f8").tobytes()).hexdigest()

def select_rows(X, rep):
    """候选位置与标签分开生成。R 与 C 可以相同，此时联合无额外训练标签。"""
    def cov(A):
        Z = A-A.mean(0)
        return Z.T@Z/len(Z)

    def digest(a):
        return hashlib.sha256(a.astype("<i8").tobytes()).hexdigest()

    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([P["seed"], rep, 3])))
    draws = [np.sort(rng.choice(len(X), P["sample_size"], replace=False)) for _ in range(P["draws"])]
    target = cov(X)
    distances = [np.linalg.norm(cov(X[s])-target, ord="fro") for s in draws]
    winner = int(np.argmin(distances))
    R, C, B = draws[0], draws[winner], draws[1]
    U = np.union1d(R, C)
    selected = dict(F=np.arange(len(X)), R=R, C=C, B=B, U=U)
    rec = dict(rep=rep, C_index=winner, dist_R=distances[0], dist_C=distances[winner],
               dist_B=distances[1], labels_RC=len(U), labels_RB=len(np.union1d(R, B)),
               union_sha=digest(U), distances="|".join(map(str, distances)),
               position_sha="|".join(digest(s) for s in draws))
    return selected, rec


def risks(beta, valid, G, w):
    """N 是基准响应后的均方误差，W 为三种响应下的最大值，保留残差均值。"""
    V, v, yy, xavg, yavg = valid
    clean = ((beta@V)*beta).sum(1) - 2*(beta@v) + yy
    twice = 2*(beta@xavg-yavg)
    q = ((beta@G)*beta).sum(1)
    qa, qb, _ = ((beta*beta)@w).T

    def mse(z):
        return clean + z*(z+twice)
    N = mse(q)
    return np.array([N] + [np.maximum.reduce([N, mse(q+d*qa), mse(q+d*qb)]) for d in DELTAS])


def preselect(rep, stats, valid, G, w):
    """顺序法使用的全列筛选。只保留行方案，λ 留给 25 列阶段重新选。"""
    records = []
    for key in ("R", "C"):
        A, a = stats[key][:2]
        beta = np.array([np.linalg.solve(A+(pen+1e-10)*np.eye(30), a) for pen in LAM])
        for j, n in enumerate(risks(beta, valid, G, w)[0]):
            records.append(dict(rep=rep, sample=key, lam=LAM[j], val_N=n))
    winner = min(records, key=lambda r:r["val_N"])
    return winner["sample"], records


def direct(ids, train, valid, G, w, excluded):
    """原 25 维岭回归方程重解，五个排除位置的系数补零。"""
    A, a = train[:2]
    mask = np.ones((len(ids), 30), dtype=bool)
    mask[np.arange(len(ids))[:,None], excluded[ids//10]] = False
    ii, jj = np.where(mask)
    keep = jj.reshape(len(ids), 25)
    gram = A[keep[:,:,None], keep[:,None,:]] + (LAM[ids%10]+1e-10)[:,None,None]*np.eye(25)
    beta = np.zeros(mask.shape)
    beta[ii, jj] = np.linalg.solve(gram, a[keep][...,None]).ravel()
    return keep, beta, risks(beta, valid, G, w)


def refine(g, approx, limits, train, valid, G, w):
    """可行线由相同候选、另一行方案或两者共同决定，须逐条纳入可行线附近的胜者。"""
    N = approx[0]
    slack = 3*GUARD
    pool = [np.flatnonzero(N <= N.min()+slack)]
    for d in DELTAS:
        W = approx[d]
        pool.append(np.flatnonzero(W <= W.min()+slack))
        for cap in sorted(set(limits)):
            pool.append(g.competitors(N, W, cap+TIE, slack))
    probes = (np.linspace(0, len(g.EX)-1, 16, dtype=np.int64)[:,None]*10 + np.arange(10)).ravel()
    ids = np.unique(np.concatenate([*pool, probes]))
    keep, beta, values = direct(ids, train, valid, G, w, g.EX)
    err = float(np.abs(approx[:,ids]-values).max())
    assert err < GUARD, err
    return (ids, keep, beta, values), err


