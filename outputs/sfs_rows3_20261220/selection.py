"""Figure 3 row sampling, ridge regression and validation choices.
jobs() yields the design keys. draw() keeps the training, validation and
test streams separate. pick() compares fixed and jointly selected proposals.
"""
from pathlib import Path
from itertools import combinations
import json
import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/"protocol.json").read_text("utf8"))
PEN = np.r_[0., np.geomspace(.0001, 50., 240)]
SETS = [s for k in range(1,5) for s in combinations(range(4),k)]
NC = 1 + len(PEN)*len(SETS)
METHODS = [g+"_"+p for g in CONFIG["groups"] for p in CONFIG["policies"]] + ["J_common"]
NTRIAL = len(CONFIG["rho"])*len(CONFIG["k1"])*CONFIG["nrep"]
if not __debug__:
    raise RuntimeError("请保留断言")

def jobs():
    for i,rho in enumerate(CONFIG["rho"]):
        cov = np.array([[1,rho,.1,0],[rho,1,0,.1],[.1,0,1,.2],[0,.1,.2,1.]])
        for j,k in enumerate(CONFIG["k1"]):
            costs = np.array([[k,.6,.5,.5],[2*k,.6,.5,.5],[k,1.2,.5,.5],[2*k,1.2,.5,.5]])
            for r in range(CONFIG["nrep"]):
                yield (i,j,r), cov, costs

def rng(key,s):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([CONFIG["seed"],*key,s])))

def draw(key,s,cov):
    """真系数只用于生成数据和最终评分。"""
    n = [CONFIG["train"],max(CONFIG["val"]),CONFIG["test"]][s]
    z = rng(key,s).standard_normal((n,5))
    x = z[:,:4] @ np.linalg.cholesky(cov).T
    return x, x @ CONFIG["theta"] + CONFIG["sigma"]*z[:,4]

def split_rows(x,gen,match):
    """无标签选行。M 随机匹配 R 与 C 的重叠程度，U 在相同标签并集上直接拟合。"""
    n = len(x)
    ix = np.sort([gen.permutation(n)[:n//2] for _ in range(16)],axis=1)
    sub = x[ix]
    z = sub - sub.mean(axis=1, keepdims=True)
    cov = z.transpose(0,2,1) @ z / (z.shape[1]-1)
    d = np.linalg.norm(cov-np.cov(x.T),axis=(1,2))
    t = int(d.argmin())
    masks = np.zeros((5,n),bool)
    full,rand,near,matched,union = masks
    full[:] = True
    rand[ix[0]] = True
    near[ix[t]] = True
    h = np.count_nonzero(rand & near)
    matched[match.permutation(ix[0])[:h]] = True
    matched[match.permutation(np.flatnonzero(~rand))[:n//2-h]] = True
    union[:] = rand | near
    assert np.all(masks[1:4].sum(axis=1)==n//2)
    assert (rand|matched).sum()==union.sum()==n-h and d[t]<=d[0]
    return masks, d, t

def fit(x,y):
    """子集岭解。各自按拟合行数归一化，同一个 λ 才表示相同的惩罚强度。"""
    gram = x.T@x / len(y)
    rhs = x.T@y / len(y)
    out = np.zeros((NC,4))
    for j,s in enumerate(SETS):
        block = gram[np.ix_(s,s)]
        eig, V = np.linalg.eigh(block)
        assert eig.min()>0
        # 一次特征分解同时得到 241 档岭系数。
        out[1+241*j:1+241*(j+1),list(s)] = ((rhs[list(s)]@V)/(eig+PEN[:,None]))@V.T
    assert np.isfinite(out).all()
    return out

def validation(x,y,b,costs):
    """只用验证数据压缩出的矩，仍保留 2q 乘平均残差。"""
    z = np.column_stack((x,y))
    a = np.column_stack((b,-np.ones(len(b))))
    err2 = np.sum((a@(z.T@z/len(z)))*a,axis=1)
    q = b**2 @ costs[:3].T
    loss = err2[:,None]+q*(q+2*(a @ z.mean(axis=0))[:,None])
    assert np.isfinite(loss).all() and loss.min()>=0
    return loss[:,0].reshape(5,NC),loss.max(axis=1).reshape(5,NC)

def pick(n,w):
    """S 先看全列的最小 N。J 可以在两套完整候选间自由挑选。"""
    seq = int(1+n[1:3,-len(PEN):].min(axis=1).argmin())
    sources = [(0,),(1,),(2,),(3,),(4,),(seq,),(1,2),(1,3)]
    chosen = []
    for group,src in enumerate(sources):
        ids = (np.array(src)[:,None]*NC+np.arange(NC)).ravel()
        a,v = n.ravel()[ids],w.ravel()[ids]
        base,rob = int(a.argmin()),int(v.argmin())
        limit = (1+CONFIG["epsilon"])*a[base]
        cap = np.where(a<=limit,v,np.inf).argmin()
        assert a[cap]<=limit and v[rob]<=v[cap]<=v[base]
        chosen.extend(ids[[base,rob,cap]])
        if group==5:
            common_limit = limit
        if group==6:
            common = ids[np.where(a<=common_limit,v,np.inf).argmin()]
    chosen.append(common)
    sel = np.array(chosen)
    assert n.flat[common]<=common_limit and w.flat[common]<=w.flat[sel[17]]
    assert n.flat[sel[18]]<=n.flat[sel[15]] and w.flat[sel[19]]<=w.flat[sel[16]]
    return seq,sel

