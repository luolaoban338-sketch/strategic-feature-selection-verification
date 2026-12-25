"""Public B13 computational routines.

The historical batch scheduler is omitted. Supply the upstream checkout explicitly
to load_frame(). One block uses four training streams and six verification laws.
The aliasing of streams in the last three laws is part of the design.
"""
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numba
import numpy as np
from scipy.stats import chi2, t

import grid as g
import kernels as f

HERE = Path(__file__).resolve().parent
PAT = HERE.parent / "sfs_pattern_20261221"
P = f.P

def obj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))

def digest(b):return hashlib.sha256(b).hexdigest()
def finger(a):return digest(np.ascontiguousarray(a,dtype="<f8").tobytes())


def problem4(source):
    """Load inputs in memory without extracting files or executing notebook code."""
    for name, expected in obj(HERE / "upstream.json").items():
        actual = digest((source / name).read_bytes())
        if actual != expected:
            raise ValueError(f"Input differs from the recorded upstream file: {name}")
    input_dir = source / "data/upcoding"
    with zipfile.ZipFile(input_dir / "upcoding_v28_top10_ha2025_export.zip") as z:
        def raw(f):
            key, = [s for s in z.namelist() if s.endswith("/"+f)]
            return list(csv.DictReader(io.StringIO(z.read(key).decode("utf-8-sig"))))
        records=raw("baseline_hier.csv")
        mapping=raw("target_mapping_table.csv")
    fields=[f for f in records[0] if f!="person_id"]
    X=np.array([[float(r[k]) for k in fields] for r in records])
    active=X.mean(0)>0
    labels=[k for k,keep in zip(fields,active) if keep]
    X=X[:,active]
    assert len(fields)==115 and X.shape==(5000,30)
    coef={r["feature"]:float(r["cna_coef"]) for r in read(input_dir / "cms_v28_cna_coefficients_export_features.csv")}
    theta=np.array([coef.get(k,0.) for k in labels])
    Z=X-X.mean(0)
    signal=Z@theta
    Sigma=Z.T@Z/len(X)
    noise=np.var(signal)/4
    nb=obj(source / "notebooks/figure4_top10_three_panel.ipynb")
    tree=ast.parse("".join(nb["cells"][2]["source"]))
    defs={s.targets[0].id:ast.literal_eval(s.value) for s in tree.body
          if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name)
          and s.targets[0].id in ("RELATED_EXTRA","SIGNAL_MODERATED","MANUAL_BLOCKS")}
    related=set(defs["RELATED_EXTRA"])
    scores={k:.5 for k in related}
    maxeff=max(float(g["removal_effect_percent"]) for g in mapping)
    groups=set()
    top=set()
    for g in mapping:
        members=tuple(sorted(g["health_affairs_group_hccs"].lower().replace(" ","").split(",")))
        groups.add(members)
        top.update(members)
        for k in members:
            scores[k]=max(scores.get(k,0.),float(g["removal_effect_percent"])/maxeff)
    groups.update(tuple(sorted(b)) for _,b in defs["MANUAL_BLOCKS"])
    D=np.array([.03+scores.get(k,0.)*(.25 if k in defs["SIGNAL_MODERATED"] else 1.) for k in labels])
    V=np.array([[math.sqrt(d) if k in block else 0. for k,d in zip(labels,D)]
                for block in sorted(groups) if len(block)>1])
    B=V.T@V
    B/=max(B.diagonal())
    G=.5*np.diag(D)+.25*B+1e-6*np.eye(len(D))
    masks=np.array([[k in top, k in related, k not in (top|related)] for k in labels])
    assert masks.sum(0).tolist()==[6,8,16] and (masks.sum(1)==1).all()
    W=.5*D[:,None]*masks
    assert np.linalg.eigvalsh(G-np.diag(.5*W.sum(1))).min()>0

    return labels, theta, Z, Sigma, noise, G, W


def load_frame(upstream):
    names,theta,Z,_,noise,G,w=problem4(Path(upstream))
    assert digest(",".join(names).encode())=="6447fe37d4911fe68381cfb514b1dbf228bfe2bd7d8716927112ab13d3ebe4f6"
    assert finger(G)=="a990bef633e92e3fda03f1089870b9d62f1ea2322c132e38a4a46703cb378a21"
    patterns,inverse,count=np.unique(Z,axis=0,return_inverse=True,return_counts=True)
    inverse=inverse.ravel()
    assert patterns.shape==(80,30) and np.array_equal(patterns[inverse],Z)
    assert np.max(abs((patterns@theta)[inverse]-Z@theta))<1e-14 and noise>0
    with (PAT/"tables/design.csv").open("r",encoding="utf-8-sig") as h:table=list(csv.DictReader(h))
    assert [int(r["pattern"]) for r in table]==list(range(80))
    assert [int(r["count"]) for r in table]==count.tolist()
    k=np.array([int(r["minimax"]) for r in table],dtype="<i8")
    assert (k.sum(),k.min(),k.max())==(3840,4,623) and (k<=count).all()
    assert abs((3840/5000)*max(count/k)-1.010851)<1e-6
    return dict(names=np.asarray(names),theta=theta,Z=Z,noise=np.array(noise),G=G,w=w,patterns=patterns,
                inverse=inverse,count=count,k=k)

def design(D):return (D["names"],D["theta"],D["Z"],D["count"][D["inverse"]],float(D["noise"]),D["G"],D["w"])

def routing(X,y,rows,patterns):
    # Disjoint pairs in original training order. No fitted coefficients, mode or verification labels.
    position=np.union1d(rows['R'],rows['C'])
    _,group,counts=np.unique(X[position],axis=0,return_inverse=True,return_counts=True)
    group=group.ravel()
    frame,count=np.unique(patterns,axis=0,return_counts=True)
    assert frame.shape==(80,30)
    bit=1<<np.arange(30,dtype=np.int64)
    lookup={key:j for key,j in zip((frame>0)@bit,count)}
    order=np.argsort(group,kind='stable')
    rank=np.arange(len(group))-np.repeat(counts.cumsum()-counts,counts)
    u=order[(rank%2==0)&(rank+1<np.repeat(counts,counts))]
    v=order[(rank%2==1)]
    assert np.array_equal(group[u],group[v]) and np.all(position[u]<position[v])
    rare=np.array([lookup[key]<=50 for key in ((X[position[u]]>0)@bit)])
    diff=np.abs(y[position[u]]-y[position[v]])
    by=[diff[~rare],diff[rare]]
    assert all(len(t)>0 for t in by)
    return np.array([len(t) for t in by]+[np.count_nonzero(t>4*np.median(t)/.6744897501960817) for t in by],dtype=np.int64)

def fit(rep, frame):
    law = design(frame)
    X,y,tr=f.draw(law,rep,0)
    V,v,va=f.draw(law,rep,1)
    valid=g.moments(V,v)
    rows,info=f.select_rows(X,rep//4)
    route=routing(X,y,rows,law[2])
    stats={key:g.moments(X[rows[key]],y[rows[key]]) for key in "RC"}
    G,w=law[-2:]
    seq,pre=f.preselect(rep,stats,valid,G,w)
    seq=int(seq=="C")
    same=info["C_index"]==0
    assert same==np.array_equal(rows["R"],rows["C"])
    assert not same or seq==0
    def screen(key):
        values=g.grid(stats[key],[valid,valid],G,w,f.LAM)
        assert np.array_equal(values[0],values[1])
        return values[0,:2].copy()
    approx=[screen("R")]
    approx.append(approx[0] if same else screen("C"))
    provisional=1.01*approx[seq][0].min()
    ids=[];betas=[];exact=[];errors=[]
    for i,key in enumerate("RC"):
        if i==1 and same:break
        (idx,keep,beta,val),err=f.refine(g,approx[i],[provisional],stats[key],valid,G,w)
        ids.append(idx)
        betas.append(beta)
        exact.append(val)
        errors.append(err)
    I=np.concatenate(ids)
    B=np.concatenate(betas)
    N,W=np.concatenate(exact,axis=1)
    src=np.concatenate([np.full(len(x),i,dtype=np.int8) for i,x in enumerate(ids)])
    assert np.isfinite(N+W).all() and (W>=N).all() and np.isfinite(B).all()
    def winner(mask,obj):
        near=np.flatnonzero(mask & (obj<=obj[mask].min()+f.TIE))
        return near[np.argmin(N[near])],len(near)
    a,ta=winner(src==seq,N)
    assert abs(N[a]*1.01-provisional)<2*f.GUARD
    ok=N<=N[a]*1.01+f.TIE
    s,ts=winner((src==seq)&ok,W)
    j,tj=winner(ok,W)
    assert W[j]<=W[s]+2*f.TIE and W[s]<=W[a]+2*f.TIE
    sel=[a,s,j]
    return dict(routing=route,beta=B[sel],idx=I[sel],src=src[sel],N=N[sel],W=W[sel],seq=seq,
      pre=np.array([r["val_N"] for r in pre]).reshape(2,10),best=info["C_index"],
      dist=np.array(info["distances"].split("|"),dtype=float),lists=np.stack([rows["R"],rows["C"]]),
      labels=info["labels_RC"],finger=np.array([tr,va],dtype="S64"),refits=len(I),
      max_error=max(errors),grids=len(ids),near=np.array([ta,ts,tj]))

def eligibility(prop):
    e=prop["W"][:,1:]<prop["W"][:,0:1]-f.TIE
    e[:,1]&=~(e[:,0]&np.all(prop["beta"][:,1]==prop["beta"][:,2],axis=1))
    return e

@numba.njit
def triples(y,k,anchor,cut):
    """All triples, all delete-one estimates and the capped anchor loss in a single sort per group."""
    rows=y.shape[0]
    loc=np.empty((rows,len(k)))
    var=np.empty_like(loc)
    cap=np.empty_like(loc)
    for i in range(rows):
        offset=0
        for g,n in enumerate(k):
            a=anchor[g]
            x=np.sort(y[i,offset:offset+n])
            offset+=n
            mid=x[n//2]
            total=0.;right=0.;loss=0.
            for j in range(n):
                z=x[j]-mid
                total+=j*(n-1-j)*z
                if j>0:right+=(j-1)*(n-1-j)*z
                loss+=min((x[j]-a)**2,cut)
            mu=6.*total/(n*(n-1)*(n-2))
            loc[i,g]=mu+mid
            cap[i,g]=loss/n
            left=0.;spread=0.
            scale=6./((n-1)*(n-2)*(n-3))
            for j in range(n):
                z=x[j]-mid
                if j>0:right-=(j-1)*(n-1-j)*z
                delta=(left+right)*scale-mu
                spread+=delta*delta
                left+=j*(n-2-j)*z
            var[i,g]=(n-1)*spread/n
    return loc,var,cap

def grouped(D,beta,W,e,means,ss,tc,cv,y):
    k=D['k']
    p=D['count']/5000
    v=ss.sum(1)/D['df']
    anchor=D['patterns']@beta[0]+beta[0]@D['G']@beta[0]
    residual=anchor-means
    square=(residual**2+ss/k)@p
    centers,J,limited=triples(y,k,anchor,P['clip2'])
    strata=np.empty_like(means)
    rare=D['count']<=50
    for mask in [rare,~rare]:
        strata[:,mask]=(ss[:,mask].sum(1)/sum(k[mask]-1))[:,None]/k[mask]
    coeff=np.asarray(P['rho'])/D['c']
    lower=coeff[0]*square
    clipped=limited@p
    bounds=np.stack([v*D['df']/cv,lower,lower,lower,clipped*coeff[0],clipped*coeff[1]])
    assert np.isfinite(bounds).all() and (bounds>0).all() and np.all(bounds[4]<=bounds[3]+1e-12)
    assert np.isfinite(centers+J).all() and (J>=0).all()
    code=np.zeros_like(bounds,dtype=np.uint8)
    choice=np.zeros_like(code)
    alive=np.ones_like(bounds,bool)
    for i in range(2):
        if not e[i] or not alive.any():continue
        h=beta[i+1]
        diff=D['patterns']@h+h@D['G']@h-anchor
        q=p@(diff**2)
        pd=p*diff
        scale=((pd**2)/k).sum()
        if (q==0 or scale==0) and np.any(diff):raise ArithmeticError('Degenerate contrast')
        L=residual@pd
        common=q+2*(L+tc*np.sqrt(scale*v))
        stratified=q+2*(L+tc*np.sqrt(strata@(pd**2)))
        robust=q+2*((anchor-centers)@pd+tc*np.sqrt(J@(pd**2)))
        C=np.stack([common,common,stratified,robust,robust,robust])
        U=C-P['cap']*bounds
        assert np.isfinite(U).all()
        if q and np.any(abs(U[alive])<=128*np.spacing(np.maximum(1.,np.maximum(q,abs(C[alive]))))):
            raise ArithmeticError('Unresolved inner bound')
        passed=alive&((U<=0)|(q==0))
        code[alive]+=1<<(2*i)
        code[passed]+=2<<(2*i)
        choice[passed&(W[i+1]<W[choice])]=i+1
        alive=passed
    for bit in (1,2,4,8):
        assert np.all((code[4]&bit)<=(code[3]&bit)) and np.all((code[4]&bit)<=(code[5]&bit))
    return code+16*choice

def allocations(data):
    full=data['k']
    block=np.arange(3840)
    starts=np.r_[0,full.cumsum()[:-1]]
    k=full.copy()
    for j in range(1+max(P['pilots'])//3):
        m=3*j
        if m==0 or m in P['pilots']:
            row=P['plan'][str(m)]
            assert k.tolist()==row['k'] and min(k)>=4 and k.sum()+m==3840
            df=int(k.sum()-80)
            c=row['c']
            b=max(data['count']/5000/k)
            x=c-1e-6
            assert row['df']==df and b==row['ratio'] and x-1-math.log(x)<=2*b*math.log(40)<c-1-math.log(c)
            pos=block-np.repeat(starts,full)
            flag=pos<np.repeat(full-k,full)
            assert flag.sum()==m and ((full-k)%3==0).all()
            given={**data,'k':k.copy(),'c':c,'df':df}
            yield (given,block[flag],block[~flag],np.r_[0,k.cumsum()[:-1]],np.repeat(np.arange(80),k))
        ix=np.argmin(np.where(k>=7,data['count']/np.maximum(1,k-3),np.inf))
        k[ix]-=3

@numba.njit
def direction(y,idx):
    out=np.zeros(len(y),dtype=np.int8)
    for row in range(len(y)):
        best=np.zeros(6)
        for j in range(0,len(idx),3):
            a,b,c=y[row,idx[j]],y[row,idx[j+1]],y[row,idx[j+2]]
            if a>b:a,b=b,a
            if b>c:b,c=c,b
            if a>b:a,b=b,a
            gap=(c-b)-(b-a)
            if abs(gap)>abs(best[5]):
                u=5
                while u and abs(gap)>abs(best[u-1]):
                    best[u]=best[u-1]
                    u-=1
                best[u]=gap
        if (best>0).all():out[row]=1
        if (best<0).all():out[row]=-1
    return out

def prepare_plans(frame):
    for item in allocations(frame):
        df = item[0]["df"]
        yield (*item, float(t.isf(.025, df)), float(chi2.isf(.025, df)))


def check_block(arg, frame_obs):
    plans = list(prepare_plans(frame_obs))
    import copy
    r,b,w,e,route=arg
    D=frame_obs
    k=D["k"]
    mu=np.repeat(D["patterns"]@D["theta"],k)
    cnt=np.repeat(D['count'],k)
    sigma=np.sqrt(float(D['noise']))
    _,z,rng=f.noisegen(r,4,(P['nested'],3840))
    flag=copy.deepcopy(rng).random(z.shape)<.005
    a=.06*math.sqrt(2/math.pi)
    answers=[];fingerprints=[];mom=[];alarms=[]
    for u in range(6):
        d=min(u,3)
        if u<4:
            eps=f.shock(z,copy.deepcopy(rng),cnt,d)*sigma
        else:
            sign=1 if u==4 else -1
            eps=(np.where(flag,sign*12*np.abs(z),z)-sign*a)/math.sqrt(1+.005*143-a*a)*sigma
        y=mu+eps
        fingerprints.append(finger(y).encode())
        codes=[];signs=[]
        pick=5 if route[d,2:].sum()>=3 else 2
        for sub,pilot,keep,ix,ssdir,tc,cv in plans:
            use=np.ascontiguousarray(y[:,keep]) if len(pilot) else y
            means=np.add.reduceat(use,ix,axis=1)/sub["k"]
            ss=np.add.reduceat((use-means[:,ssdir])**2,ix,axis=1)
            assert np.isfinite(ss).all() and (ss>0).all()
            fixed=grouped(sub,b[d],w[d],e[d],means,ss,tc,cv,use)
            A=fixed[pick]
            if len(pilot):
                alarm=direction(y,pilot)
                signs.append(alarm)
                D80,M80,R80=fixed[1],fixed[3],fixed[4]
                codes.extend([D80,R80,A,np.where(alarm>0,R80,np.where(alarm<0,M80,A)),
                              np.where(alarm!=0,D80,A),np.where(alarm>0,R80,A)])
            else:codes.extend([*fixed,A])
        answers.append(codes)
        alarms.append(signs)
        mom.append([eps.mean(),(eps**2).mean(),(np.abs(eps)>5*sigma).mean(),np.abs(eps).max()])
    return np.array(answers),fingerprints,mom,np.array(alarms)

def score(rep,D,prop):
    law=design(D)
    X,y,digest=f.draw(law,rep,2)
    b=prop["beta"][rep]
    q=((b@D["G"])*b).sum(1)
    a,c,_=((b*b)@D["w"]).T
    def compute(x,t,sigma2):
        e=b@x.T-t
        def loss(v):return np.mean((e+v[:,None])**2,axis=1)+sigma2
        n,l,r=loss(q),loss(q+a),loss(q+c)
        result=np.stack([np.mean(e*e,axis=1)+sigma2,n,l,r,np.maximum.reduce([n,l,r]),loss(q+a+c)],axis=1)
        assert np.isfinite(result).all()
        return result
    return dict(pop=compute(D["Z"],D["Z"]@D["theta"],float(D["noise"])),
                test=compute(X,y,0.),finger=digest.encode())


def simulate_block(frame, block):
    """Compute one paired block in memory. No I/O, pooling or automatic retries."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    if not 0 <= block < P["blocks"]:
        raise ValueError(block)
    sequence = range(4 * block, 4 * block + 4)
    fits = [fit(index, frame) for index in sequence]
    proposals = {key: np.stack([row[key] for row in fits]) for key in fits[0]}
    arg = (block, proposals["beta"], proposals["W"], eligibility(proposals),
           proposals["routing"])
    codes, fingerprints, moments, alarms = check_block(arg, frame)
    # score() uses the global stream index. Supply a lookup keyed by that index.
    index = {"beta": dict(zip(sequence, proposals["beta"]))}
    scores = [score(rep, frame, index) for rep in sequence]
    return dict(proposals=proposals, decisions=codes, fingerprints=fingerprints,
                moments=moments, alarms=alarms, scores=scores)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check the source frame and allocations only.")
    parser.add_argument("upstream", type=Path, help="Root of the upstream repository")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    frame = load_frame(args.upstream)
    print("Frame shape", frame["Z"].shape)
    for _, pilot, keep, *_ in prepare_plans(frame):
        print(f"Pilot {len(pilot):4d}  Verification {len(keep):4d}")
