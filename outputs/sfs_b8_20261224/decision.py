"""Read-only, post hoc cost and mixture breakpoints. No new fitting or selection."""
from pathlib import Path
from decimal import Decimal as D, getcontext
from itertools import combinations
import csv,io,sys
getcontext().prec=42
H=Path(__file__).resolve().parent
src=H.parent/'sfs_b11_20261224/tables'
def rows(p):
    with (src/(p+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
v={(r['mode'],r['rule']):(D(r['W']),D(r['risk'])) for r in rows('overall')}
rules='old D80 V80 M80 R80 R90 A90'.split()
def loss(d,r,c):
    w,u=v[d,r]
    return w+c*u
def envelope(lines,cap):
    cuts={D(0),D(cap)}
    for (a,b),(x,y) in combinations(lines.values(),2):
        if y==b:continue
        z=(a-x)/(y-b)
        if 0<z<cap:cuts.add(z)
    result=[]
    def val(r,t):return lines[r][0]+lines[r][1]*t
    for lo,hi in zip(sorted(cuts),sorted(cuts)[1:]):
        r=min(rules,key=lambda r:val(r,(lo+hi)/2))
        for x in [lo,hi]:
            assert all(val(r,x)-val(k,x)<=D('1e-35') for k in rules)
        if result and result[-1][0]==r:result[-1][2]=hi
        else:result.append([r,lo,hi])
    for a,b in zip(result,result[1:]):
        assert a[2]==b[1] and abs(val(a[0],a[2])-val(b[0],a[2]))<D('1e-35')
    return result
def main():
    assert len(v)==35
    for x in rows('costs'):
        d=x['mode'];c=D(x['cost'])
        assert min(rules,key=lambda r:loss(d,r,c))==x['best']
        for a in rules:assert abs(loss(d,a,c)-D(x[a]))<D('1e-13')
    output=io.StringIO(newline='')
    tab=csv.writer(output)
    tab.writerow(['varying','fixed_setting','rule','lower','upper'])
    for d in ['equal','G','H','T','O']:
        for r,lo,hi in envelope({a:v[d,a] for a in rules},5):tab.writerow(['cost',d,r,str(lo),str(hi)])
    for c in map(D,['0','0.25','0.5','1','2','5']):
        lines={}
        for a in rules:
            left=(loss('G',a,c)+loss('H',a,c))/2
            right=(loss('T',a,c)+loss('O',a,c))/2
            assert abs((left+right)/2-loss('equal',a,c))<D('1e-13')
            lines[a]=(left,right-left)
        for r,lo,hi in envelope(lines,1):tab.writerow(['fraction_TO',str(c),r,str(lo),str(hi)])
    path=H/'tables/breakpoints.csv';data=output.getvalue().encode('utf8')
    if sys.argv[1:]==['--create']:
        with path.open('xb') as f:f.write(data)
    else:assert sys.argv[1:]==['--check'] and path.read_bytes()==data
    print(data.decode())
if __name__=='__main__':main()
