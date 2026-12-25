"""What could the planned risk bound ever certify? No labels or observed rates required."""
import math,json,sys,csv,io
from decimal import Decimal as D,localcontext,ROUND_CEILING
from pathlib import Path
from limits import upper
H=Path(__file__).resolve().parent
def produce():
    rows=[]
    with localcontext() as C:
        C.prec=55
        target=D('0.00025')
        for family in [1,15]:
            penalty=(D(family)/D('0.05')).ln()
            low=1-(-penalty/4096).exp()
            assert abs(upper(0,4096,256,1,family)-float(low))<1e-14
            for rate in ['0','0.25','0.50','1.00','1.50','2.00','2.25','2.50','3.00']:
                x=D(rate)/10000
                if x>=target:need=None
                else:
                    kl=(1-x)*((1-x)/(1-target)).ln()
                    if x:kl+=x*(x/target).ln()
                    need=int((penalty/kl).to_integral_value(rounding=ROUND_CEILING))
                    assert (need-1)*kl<penalty<=need*kl
                    if not x:
                        assert upper(0,need-1,256,1,family)>float(target)>=upper(0,need,256,1,family)
                rows.append(dict(comparisons=family,hypothetical_per_10000=rate,target_per_10000='2.50',
                        minimal_blocks_for_fixed_rate=need if need else 'unattainable',
                        minimum_upper_4096_per_10000=float(low*10000)))
    fp=io.StringIO()
    w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return fp.getvalue().encode()
if __name__=='__main__':
    assert sys.dont_write_bytecode and __debug__
    output=H/'precision.csv'
    b=produce()
    if sys.argv[1:]==['--create']:
        with output.open('xb') as f:f.write(b)
    else:assert sys.argv[1:]==['--check']
    assert output.read_bytes()==b
    print('Verified 18 design scenarios')
