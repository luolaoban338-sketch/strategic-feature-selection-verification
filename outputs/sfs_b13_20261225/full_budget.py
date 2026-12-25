"""Exploratory arithmetic on existing, frozen summaries, performed after seeing the results.
No additional observations. No inference, hypothesis selection or change to the primary family.
"""
import csv,json,hashlib,sys,io
from pathlib import Path
from fractions import Fraction as Q
H=Path(__file__).resolve().parent
T=H/'tables'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(k):
    with (T/(k+'.csv')).open('r',encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def build():
    meta=json.loads((T/'results.json').read_bytes())
    for k in ['summary.csv','estimates.csv','contrasts.csv']:assert sha(T/k)==meta['sha256'][k]
    catalog=json.loads((H/'protocol.json').read_bytes())
    methods=catalog['methods']
    direct=methods[:7]
    pilot=[prefix+str(m) for prefix in 'SMP' for m in catalog['pilots']]
    raw={(r['mode'],r['rule']):r for r in read('summary')}
    effects={(r['mode'],r['rule'],r['control']):r for r in read('contrasts')}
    count=Q(meta['opportunities'])
    def value(d,r,k):
        if d=='MIX':return sum(value(z,r,k) for z in 'OPN')/3
        row=raw[d,r]
        if k in ('any','final'):return int(row[k+'_count'])/count
        return Q(row[k])
    results=[];cut=[];envelope=[]
    for d in [*catalog['scenarios'],'MIX']:
        def delta(x,y,k):return (value(d,x,k)-value(d,y,k))*10000
        for alt in pilot:
            for ctrl in ['R80','A90','D80']:
                dr,dw,dt,df=[delta(alt,ctrl,k) for k in ['any','W','test_W','final']]
                cross=effects[d,alt,ctrl]
                for k,v in [('risk',dr),('gain',-dw),('test_gain',-dt),('final_change',df)]:
                    assert abs(float(v)-float(cross[k])*10000)<1e-10
                results.append(dict(mode=d,pilot=alt,direct=ctrl,extra_unsafe=float(dr),extra_W=float(dw),
                                    extra_test_W=float(dt),extra_final=float(df),both_lower_for_direct=dr>0 and dw>0))
        diff=delta('R80','A90','W')
        risk=delta('A90','R80','any')
        c=diff/risk if risk!=0 else None
        if c is not None:
            assert value(d,'A90','W')+c*value(d,'A90','any')==value(d,'R80','W')+c*value(d,'R80','any')
        cut.append(dict(mode=d,R80_extra_W=float(diff),R80_fewer_unsafe=float(risk),R80_net_at_1=float(risk-diff),
                        nonnegative_tie=float(c) if c is not None and c>=0 else None))
        # Solve all pairwise affine inequalities for each rule on c in [0,infinity).
        for x in methods:
            l=Q(0);u=None;possible=True
            for y in methods:
                b=delta(x,y,'any')
                a=delta(y,x,'W')
                if b==0:
                    if a<0:possible=False;break
                elif b<0:l=max(l,a/b)
                else:u=a/b if u is None else min(u,a/b)
            if possible and (u is None or l<=u):
                assert x in direct
                for c0 in [l,(u+l)/2,u] if u is not None else [l,l+1,l+10000]:
                    assert all(delta(x,y,'W')+c0*delta(x,y,'any')<=0 for y in methods)
                envelope.append(dict(mode=d,rule=x,low=float(l),high=float(u) if u is not None else 'infinity'))
        active=sorted([r for r in envelope if r['mode']==d],key=lambda r:r['low'])
        assert active[0]['low']==0 and active[-1]['high']=='infinity'
        # Under T all blocks route to R90. Retain both names on the same interval.
        for a,b in zip(active,active[1:]):
            if a['low']==b['low'] and a['high']==b['high']:
                assert all(delta(a['rule'],b['rule'],k)==0 for k in ('any','W'))
            else:assert a['high']==b['low']
    main=[r for r in results if r['direct']=='R80' and r['mode']!='MIX']
    assert len(main)==54 and len(results)==189
    for k in ['extra_unsafe','extra_W','extra_test_W','extra_final']:
        v=min(x[k] for x in main)
        assert v>0
        print(k,v,[(x['mode'],x['pilot']) for x in main if x[k]==v])
    return dict(full_budget=results,tradeoffs=cut,lowest_loss=sorted(envelope,key=lambda r:(r['mode'],r['low'])))
if __name__=='__main__':
    assert __debug__ and sys.dont_write_bytecode and sys.argv[1:] in (['--create'],['--check'])
    for k,items in build().items():
        fp=io.StringIO()
        w=csv.DictWriter(fp,fieldnames=items[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(items)
        path=T/(k+'.csv')
        if sys.argv[1:]==['--create']:
            with path.open('xb') as file:file.write(fp.getvalue().encode())
        assert path.read_bytes()==fp.getvalue().encode()

