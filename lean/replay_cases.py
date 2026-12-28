"""Emit exact arithmetic obligations from the actual Stage II Python entry points.

The examples use fixed inputs only. Each conclusion is a kernel computation on
the observed evidence and an independent formula, including the rejected side.
"""
from fractions import Fraction as F
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
import run_benchmarks as bench
import numpy as np

from strategic_rc.cover import CoverAccount
from strategic_rc.exact import ExactSegment
from strategic_rc.power import betting_power_ceiling, covered_cost_error
from strategic_rc.stream_batch import score_cover


def q(x):
    if isinstance(x, np.floating):
        x = float(x)
    return f"({F(x)})"


def boolean(x):
    return "true" if x else "false"


def replay(stream, cap=F(1,2)):
    records = []
    cells = np.array([[stream, stream]], dtype=float)
    result = CoverAccount.replay(bench.design(len(stream),cap=cap), cells, proxy_sd=.02,
                                 enclosures=True, trace=records.append)
    return cells, result, records[0]


def joint(streams, proc):
    vals = [replay(s) for s in streams]
    a, b, c, d = (np.array([result[j][1] for _,result,_ in vals]) for j in range(4))

    def resolve(k, i, peaks):
        return bench.resolve_family_value(bench.design(2,cap=F(1,2)),vals[k][0],1,i,
                                          peaks=peaks,proxy_sd=.02)

    ids, paid = bench.family(a,b,proc,screens=(c,d),resolve=resolve)
    return f"({paid}, {list(ids)})"


def generate():
    out = [
        "import Risk", "",
        "/- Generated with replay_cases.py. Every literal is an exact ratio.",
        "   Each proof compares a Python result with a separate arithmetic test. -/",
        "namespace Certification.ReplayCases", "",
        "def checkPass (w before after high : ℚ) (approved : Bool) : Prop :=",
        "  before ≤ after ∧ after ≤ w ∧ w ≤ high ∧",
        "  (approved = true ↔ 20 ≤ after) ∧ (approved = true ↔ 20 ≤ w)", "",
        "def twoClosed (x y : ℚ) : ℕ × List ℕ :=",
        "  if 40 ≤ x+y ∧ (20 ≤ x ∨ 20 ≤ y) then",
        "    (1,(if 20 ≤ x then [0] else []) ++ (if 20 ≤ y then [1] else []))",
        "  else (2,[])", "",
        "def transfer (z : ℚ) : ℕ × List ℕ :=",
        "  (2, if 1/z ≤ 1/80 + 1/40 then [0,1] else [0])", "",
        "def powerCheck (a c d U r : ℚ) (n m : ℕ) : Prop :=",
        "  min 1 (a * (1+c*d/U)^(n-m)) ≤ r ∧ r ≤ 1", "",
    ]

    def theorem(name, goal, defs=""):
        out.extend([f"theorem {name} :", "    "+goal+" := by",
                    "  norm_num"+(f" [{defs}]" if defs else ""), ""])

    def capital(name, stream, row, expression, i=-1):
        # The historical tie uses the half cap. All three immediate-start
        # methods exercise the same non-dyadic 19/20 first action.
        _, _, data = replay(stream, cap=F(1,2) if row==2 else F(19,20))
        l, z, h = [q(data[k][row,i]) for k in ("lower_before","lower","upper")]
        ok = boolean(data["lower"][row,i] >= 20)
        theorem(name, f"checkPass ({expression})\n      {l} {z}\n      {h} {ok}", "checkPass")

    for side, d in (("above",-1),("tie",0),("below",1)):
        for method, row in (("ons",0),("eb",1),("static",5)):
            v = np.nextafter(-20.,-20.+d)
            capital(f"{method}_{side}", [v, 1.], row, f"1 - (19/20)*{q(v)}", 0)
        v = np.nextafter(-.5,-.5+d)
        capital(f"historical_{side}",[0.]*5+[-2.]*4+[v],2,f"2^4 * (1 - {q(v)}/2)")
        x = np.nextafter(-52.,-52.+d)
        # At the second look both scores equal 1, so both balances decline.
        pair = joint([[x,1.],[-24.,1.]],"e_holm")
        theorem(f"joint_{side}",f"twoClosed (1 - {q(x)}/2) (1 + 24/2) = {pair}", "twoClosed")

    for label, loss in [("pass",-2.**-52),("hold",0.)]:
        x = -51.33333333333333
        # First look has no initial rejection. At the second, peaks are
        # 40, z, 1. Node zero gives its whole weight to node one.
        pair = joint([[0.,-78.],[loss,x],[0.,0.]],"fallback")
        theorem("fallback_"+label,
                f"transfer ((1-{q(loss)}/2)*(1-{q(x)}/2)) = {pair}", "transfer")

    big = -1.e120
    stream = [1.]*250+[big]*3
    for k in (2,3):
        capital(f"underflow_{k}", stream, 5, f"(1/20)^250 * (1 - 19/20*{q(big)})^{k}",249+k)
    u = 2**60
    zero = ((0,0,0),)*3
    model = ExactSegment((u,-u,1),(u,-u,0),F(1,100),(-1,)*3,(1,)*3,zero,zero)
    l,h = score_cover(model,np.ones((1,3)),[100],1)[0,:,0]
    theorem("cancelled_residual",
            f"let x : ℚ := 2^60-2^60-100\n    let z := ((x+1)^2 - (101/100)*x^2)/101\n"
            f"    {q(l)} ≤ z ∧ z ≤ {q(h)}")

    for label, n,m,d in (("first",11,0,F(1,3)),("pilot",11,5,F(1,3)),
                          ("no_bets",9,9,F(1,3)),("saturated",50,0,F(1,3)),
                          ("tiny",5,1,F(1,10**90)),("zero",11,1,F(0))):
        r = betting_power_ceiling(n=n,pilot=m,alpha=F(1,20),U=2,c=F(1,2),delta=d)
        theorem("power_"+label, f"powerCheck (1/20) (1/2) {q(d)} 2\n      {q(r)} {n} {m}",
                "powerCheck, min_def")
    transfer = covered_cost_error(alpha=F(1,20),eta=F(1,10))
    theorem("coverage",f"({q(transfer)} : ℚ) = 1/10 + (1-1/10)*(1/20)")
    out.append("end Certification.ReplayCases")
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    sys.stdout.write(generate())
