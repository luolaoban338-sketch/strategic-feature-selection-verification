"""一次训练对应的全部验证分数。每个列集都由同一个训练样本单独拟合。

grid 返回 2×3×1425060，前两维分别是验证长度和三种误差(N,W1,W2)。
先以 Schur 补解较小系统，临界候选在 experiment.py 中另解原问题。
"""
from itertools import combinations
import numpy as np
from numba import njit

EX=np.asarray(list(combinations(range(30),5)),dtype=np.int32)
assert EX.shape==(142506,5)

def moments(x,y):
    n=len(y)
    return (x.T@x/n,x.T@y/n,y@y/n,x.mean(axis=0),y.mean())

def prepare(b,V,valid,G,w):
    """记 beta=b−V z。将评分用的二次型表示成 z 的二次项、线性项与常数项。"""
    quad=np.zeros((30,30,7))
    lin=np.empty((30,7))
    base=np.empty(7)
    for i,A in enumerate((G,np.diag(w[:,0]),np.diag(w[:,1]))):
        quad[:,:,i]=V.T@A@V
        lin[:,i]=-2*(V.T@(A@b))
        base[i]=b@A@b
    for j,(A,c,r,mu,avg) in enumerate(valid):
        i=3+2*j
        quad[:,:,i]=V.T@A@V
        lin[:,i]=-2*(V.T@(A@b-c))
        base[i]=b@A@b-2*c@b+r
        lin[:,i+1]=-V.T@mu
        base[i+1]=mu@b-avg
    return quad,lin,base

@njit
def fitall(E,K,rhs,quad,lin,base,output,j):
    """每个 E 是五个排除索引。K 的各主子阵正定，逐一作 5×5 Cholesky 分解。"""
    L=np.empty((5,5))
    z=np.empty(5)
    a=np.empty(7)
    for p in range(E.shape[0]):
        e=E[p]
        for u in range(5):
            for v in range(u+1):
                val=K[e[u],e[v]]
                for t in range(v):
                    val-=L[u,t]*L[v,t]
                if u==v:
                    assert val>0.
                    L[u,u]=np.sqrt(val)
                else:
                    L[u,v]=val/L[v,v]
            h=rhs[e[u]]
            for v in range(u):
                h-=L[u,v]*z[v]
            z[u]=h/L[u,u]
        for u in range(4,-1,-1):
            h=z[u]
            for v in range(u+1,5):
                h-=L[v,u]*z[v]
            z[u]=h/L[u,u]
        for i in range(7):
            a[i]=base[i]
        for u in range(5):
            for i in range(7):
                a[i]+=lin[e[u],i]*z[u]
            for v in range(u+1):
                weight=z[u]*z[v]*(1. if u==v else 2.)
                for i in range(7):
                    a[i]+=quad[e[u],e[v],i]*weight
        q,extra=a[0],max(a[1],a[2])
        for valset in range(2):
            clean=a[3+2*valset]
            cross=2*a[4+2*valset]
            nominal=clean+q*(cross+q)
            output[valset,0,10*p+j]=nominal
            # 凸函数在两个端点之间的值不超过端点最大值。必须保留基准端点。
            for d in (1,2):
                shock=q+d*extra
                output[valset,d,10*p+j]=max(nominal,clean+shock*(cross+shock))

def grid(train,valid,G,w,lams):
    C,c=train[:2]
    output=np.empty((2,3,len(EX)*10))
    for j,lam in enumerate(lams):
        M=np.linalg.inv(C+(lam+1.e-10)*np.eye(30))
        M=(M+M.T)*.5
        b=M@c
        D=np.sqrt(np.diag(M))
        V=M/D
        K=V/D[:,None]
        Q,l,h=prepare(b,V,valid,G,w)
        fitall(EX,K,b/D,Q,l,h,output,j)
    assert np.isfinite(output).all() and output.min()>=-1.e-6
    return output

@njit
def competitors(N,W,limit,guard):
    """只排除已能确定没有获胜机会的候选。对阈值附近的误差留出保护区间。"""
    best=np.inf
    for i in range(len(N)):
        if N[i]<=limit-guard and W[i]<best:
            best=W[i]
    eligible=(N<=limit+guard)&(W<=best+2*guard)
    return np.flatnonzero(eligible)
