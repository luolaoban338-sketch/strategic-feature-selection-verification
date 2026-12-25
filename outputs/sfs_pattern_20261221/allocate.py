"""Fixed, unlabelled design allocations. No observations are drawn or read."""
from fractions import Fraction
import heapq
import math
N=3840
PLANS=["equal","quota","minimax","average"]

def greedy(counts,n,task):
    if task not in ("minimax","average"):raise ValueError(task)
    if n<len(counts) or min(counts)<1:raise ValueError("Invalid allocation")
    k=[1]*len(counts)
    def score(i):
        q=k[i]
        c=counts[i]
        return Fraction(c,q) if task=="minimax" else Fraction(c*c,q*(q+1))
    heap=[(-score(i),i) for i in range(len(k))]
    heapq.heapify(heap)
    for _ in range(n-len(k)):
        _,i=heapq.heappop(heap)
        k[i]+=1
        heapq.heappush(heap,(-score(i),i))
    return k

def designs(c,n):
    if not c or any(type(x)!=int or x<1 for x in c) or type(n)!=int or n<len(c):
        raise ValueError("Positive pattern counts and a sufficient integer budget required")
    m=sum(c)
    a=[n//len(c)+int(i<n%len(c)) for i in range(len(c))]
    q=[v*n//m for v in c]
    for i in sorted(range(len(c)),key=lambda i:(-(n*c[i]%m),i))[:n-sum(q)]:q[i]+=1
    if min(q)<1:raise ValueError("Quota would omit a pattern")
    return {"equal":a,"quota":q,"minimax":greedy(c,n,"minimax"),"average":greedy(c,n,"average")}

def certify(c,k):
    m=sum(c);n=sum(k)
    r=max(Fraction(v,j) for v,j in zip(c,k))
    # To reduce the current maximum strictly, each arm needs floor(count/r)+1.
    need=sum(int(v/r)+1 for v in c)
    next_gain=max(Fraction(v*v,j*(j+1)) for v,j in zip(c,k))
    last_gain=min(Fraction(v*v,j*(j-1)) for v,j in zip(c,k) if j>1)
    avg=sum(Fraction(v*v,j) for v,j in zip(c,k))
    return dict(min_labels=min(k),max_labels=max(k),more_than_original=sum(u>v for u,v in zip(k,c)),
        max_ratio=float(n*r/m),worst_exact=str(n*r/m),required_to_improve=need,optimal_worst=int(need>n),
        constant_ratio=float(n*avg/(m*m)),constant_exact=str(n*avg/(m*m)),optimal_constant=int(last_gain>=next_gain))

