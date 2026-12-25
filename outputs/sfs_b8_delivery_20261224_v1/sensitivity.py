"""Post hoc arithmetic for an exogenous mixture of whole verification batches.
No new data, fits, selection, test or assumption of independent contrasts.
"""
from pathlib import Path
import csv,sys,json,hashlib,math
from statistics import NormalDist
from fractions import Fraction as Q
here=Path(__file__).resolve().parent
if not __debug__ or not sys.dont_write_bytecode:raise RuntimeError('Use python -B')
J=here.parent/'sfs_b11_20261224/tables'
K=here.parent/'sfs_b12_20261224/tables'
modes=['symmetric','positive','negative']
n=3072
m=256
N=n*m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def data():
    paths=[J/'blocks.csv',K/'blocks.csv',J/'by_mode.csv',K/'primary.csv',K/'summary.csv']
    for p in paths:
        state=json.loads((here/'sensitivity.json').read_bytes())
        assert state['source'][p.relative_to(here.parent).as_posix()]==sha(p)
    blocks,arms,old,side,summary=map(rows,paths)
    blocks=[x for x in blocks if x['train']==x['verify']=='O']
    assert [int(x['block']) for x in blocks]==list(range(n))
    assert len(arms)==3*n and len(old)==20 and len(side)==12
    records=[]
    for j,d in enumerate(modes):
        sub=arms[j::3]
        assert [int(x['block']) for x in sub if x['mode']==d]==list(range(n))
        def w(rule,i):
            r=sub[i]
            v=blocks[i]
            s=int(r[rule+'_S']);t=int(r[rule+'_J'])
            assert s+t<=m
            return (s*float(v['S_W'])+t*float(v['J_W'])+(m-s-t)*float(v['A_W']))/m
        values={}
        for a in ['D80','A90']:
            y=[w(a,i) for i in range(n)]
            c=[int(r[a+'_any']) for r in sub]
            main,=[x for x in summary if x['mode']==d and x['rule']==a]
            assert sum(c)==int(main['any_count']) and abs(math.fsum(y)/n-float(main['W']))<1e-13
            values[a]=(c,y)
        risk=[(a-b)/m for a,b in zip(values['D80'][0],values['A90'][0])]
        gain=[a-b for a,b in zip(values['D80'][1],values['A90'][1])]
        net=[r+g for r,g in zip(risk,gain)]
        out=dict(mode=d,counts=[sum(values[a][0]) for a in ['D80','A90']],
                 W=[math.fsum(values[a][1])/n for a in ['D80','A90']])
        for key,key2,x in zip(['risk','gain','net'],['any','W','loss'],[risk,gain,net]):
            if j==0:
                source,=[z for z in old if z['mode']=='O' and z['a']=='D80' and z['b']=='A90' and z['metric']==key]
                family=20
                sign=-1 if key=='risk' else 1
            else:
                source,=[z for z in side if z['mode']==d and z['control']=='D80' and z['metric']==key2]
                family=12
                sign=-1
            low,high=sorted(sign*float(source[t])*10000 for t in ['lo','hi'])
            center=math.fsum(x)*10000/n
            se=math.sqrt(math.fsum((u*10000-center)**2 for u in x)/(n*(n-1)))
            width=NormalDist().inv_cdf(1-.05/(2*family))*se
            assert max(abs(center-10000*sign*float(source['mean'])),abs(center-width-low),abs(center+width-high))<1e-10
            out[key]=dict(mean=center,lo=low,hi=high)
        records.append(out)
    def intersect(v):
        # Set s=1-p-q. Each edge is indexed by its second endpoint.
        a,b,c=v
        def root(a,b):
            return a/(a-b) if a*b<0 else None
        return dict(sym_to_positive=root(a,b),sym_to_negative=root(a,c),negative_to_positive=root(c,b))
    edges={}
    for key in ['risk','gain','net']:
        for k in ['mean','lo']:
            edges[key+'_'+k]=intersect([x[key][k] for x in records])
    edges['target']=intersect([2.5-x['counts'][1]*10000/N for x in records])
    assert abs(edges['risk_mean']['sym_to_positive']-79/180)<1e-14
    assert abs(edges['risk_mean']['negative_to_positive']-131/232)<1e-14
    assert abs(edges['target']['sym_to_positive']-float((Q(N,4000)-47)/171))<1e-14
    assert min(x['net']['mean'] for x in records)>0
    zero=[]
    for size in [1,4,24]:
        # Exact rational checks of the two integers adjacent to the real root.
        k=math.ceil(math.log(.05/size)/math.log1p(-1/4000))
        assert (Q(3999,4000)**k)*20*size<=1<(Q(3999,4000)**(k-1))*20*size
        zero.append(dict(family=size,blocks=k,zero_limit_3072=-10000*math.expm1(math.log(.05/size)/3072)))
    return dict(scope="Post hoc. Exogenous mixture of whole batches only. Report point estimates separately from original endpoint sensitivity. No new joint coverage.",
        source={p.relative_to(here.parent).as_posix():sha(p) for p in paths},blocks=n,draws=m,N=N,
        order=['D80','A90'],records=records,edges=edges,zero=zero)
def main():
    assert sys.argv[1:] in (['--check'],['--create'],['--render'])
    res=data()
    encoded=(json.dumps(res,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    template=(here/'mixture.in').read_text('utf8')
    assert template.count('@@MODEL@@')==1
    html=template.replace('@@MODEL@@',json.dumps(res,ensure_ascii=False,allow_nan=False,separators=(',',':'))).encode()
    for name,content in [('sensitivity.json',encoded),('outlier-mix.html',html)]:
        p=here/name
        if sys.argv[1]=='--create':
            with p.open('xb') as f:f.write(content)
        elif name=='outlier-mix.html' and sys.argv[1]=='--render':p.write_bytes(content)
        else:assert p.read_bytes()==content
    print('PASS',sha(here/'outlier-mix.html'),res['edges'])
if __name__=='__main__':main()
