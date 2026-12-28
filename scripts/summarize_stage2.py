"""Verify split files and export Monte Carlo standard errors and LaTeX."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import numpy as np

METRICS = ["error","W","recovery","valid","approved","paid","labels","U","width",
           "reference_test","best","population_W","pop_recovery","ms","match"]
LABELS = {"synthetic":"Synthetic","credit":"Credit","hcc":"HCC","acs":"ACS",
          "fixed_sequence":"Sequence","e_holm":"e-Holm","holm":"Holm","fallback":"Fallback",
          "Historical-Raw":"Hist. raw","Historical":"Hist. clip","Vanilla-Historical":"Base + hist.",
          "Vanilla-ONS-Raw":"Base + ONS","CompositeRaw":"Composite","ONS-Raw":"ONS",
          "EB-Raw":"EB","Naive-E":"Static","Endpoint":"Endpoints"}
MAIN = ["Nominal","Minimax","Student","Triple","Huber","Endpoint","Vanilla-Historical",
        "Vanilla-ONS-Raw","Historical","Historical-Raw","Naive-E","ONS-Raw","EB-Raw","CompositeRaw"]
PROCS = ["fixed_sequence","fallback","holm","e_holm"]


def check(run):
    result = json.loads((run/"receipt.json").read_text("utf8"))
    for name,h in result["sha256"].items():
        with (run/name).open("rb") as f:
            stream = sha256()
            for buf in iter(lambda:f.read(1<<20),b""):
                stream.update(buf)
        if stream.hexdigest()!=h:
            raise ValueError(name)
    plan = json.loads((run/"protocol.json").read_text("utf8"))
    return result["rows"],plan


def aggregate(data,cols):
    g = data.groupby(cols,dropna=False,observed=True)
    a = g[[k for k in METRICS if k in data and not data[k].isna().all()]].agg(["count","mean","sem"])
    # Fixed, equally weighted synthetic strata. Public rows form one stratum.
    if {"d","noise"}.issubset(data) and "noise" not in cols:
        strata = data.groupby(cols+["noise","d"],dropna=False,observed=True)
        for k in a.columns.get_level_values(0).unique():
            stats = strata[k].agg(["sem","count"])
            group = stats.groupby(level=list(range(len(cols))))
            sizes = group["count"].agg(["min","max"])
            equal = (sizes["min"]==sizes["max"]) & (sizes["min"]>1)
            pooled = group["sem"].agg(lambda e: np.linalg.norm(e)/len(e))
            a.loc[equal,(k,"sem")] = pooled[equal]
    a.columns = ["_".join(x) for x in a.columns]
    return a.reset_index()


def fmt(q,metric):
    value = q[metric+"_mean"]
    se = q[metric+"_sem"]
    if metric=="error":
        value,se = 100*value,100*se
    if not np.isfinite(value+se):
        return "---"
    if value==0 and se==0:
        return r"$0\pm0$"
    if value==100 and se==0:
        return r"$100\pm0$"
    digits = 3 if metric=="W" else 1
    if 0<abs(value)<.1 or 0<se<.05:
        digits = max(2,digits)
    return "$"+f"{value:.{digits}f}"+r"\pm"+f"{se:.{digits}f}"+"$"


def table(df,methods,mode):
    header = r"Set & Rule & Err. & Test $W$ & Gain & Valid & Paid \\"
    lines = [r"\begin{tabular}{@{}llrrrrr@{}}",r"\toprule",header,r"\midrule"]
    for ds in ["synthetic","hcc","credit","acs"]:
        if mode=="public" and ds=="synthetic":
            continue
        for j,m in enumerate(methods):
            q = df.loc[(ds,m)]
            lines.append(" & ".join([LABELS[ds] if j==0 else "",LABELS.get(m,m)]+
                            [fmt(q,k) for k in ("error","W","recovery","valid","paid")])+r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]+[r"\bottomrule",r"\end{tabular}",""])


def build(run,out):
    if out.resolve().is_relative_to(run.resolve()) or (out/"receipt.json").exists():
        raise ValueError("write outside the archived run")
    if not __debug__:
        raise RuntimeError("Run without -O so data checks are enabled.")
    counts,plan = check(run)
    out.mkdir(exist_ok=True,parents=True)
    t = pd.read_csv(run/"trials.csv",low_memory=False)
    pair = pd.read_csv(run/"paired.csv")
    timing = pd.read_csv(run/"speed.csv")
    scale = pd.read_csv(run/"scaling.csv")
    cal = pd.read_csv(run/"calibration.csv",usecols=["method","alpha","error","noise","block","v","rep","h"])
    for frame,key in zip((t,pair,timing,scale,cal),("trials","paired","speed","scaling","calibration")):
        if len(frame)!=counts[key]:
            raise ValueError(key)
    a = t[t.block=="main"]
    family = t[t.block=="family"]
    keys = ["dataset","noise","d","rep"]
    assert len(a)==plan["jobs"]*len(MAIN) and not a.duplicated(keys+["method"]).any()
    assert (a.groupby(keys).method.nunique()==len(MAIN)).all()
    assert len(family)==plan["jobs"]*16 and not family.duplicated(keys+["method","account"]).any()
    assert (a.valid==a.approved-100*a.error).all()
    assert (t.paid.dropna().between(0,100)).all()
    assert np.allclose(t.loc[t.paid.notna(),"labels"],t.paid.dropna()*t.loc[t.paid.notna(),"n"]/100)
    assert not cal.duplicated(["rep","noise","method","alpha","block","v"]).any()
    assert len(cal)==322*plan["calibration"]
    assert (scale.match.dropna()==1).all() and timing.sufficient.all()
    allocations = t[t.block=="split"]
    total = plan.get("split_total", 4000)
    assert np.allclose(allocations.n + allocations.ratio*total, total)
    assert set(total-allocations.n)==set(plan["split_validation"])
    assert not allocations.duplicated(keys+["ratio"]).any()
    assert (allocations.groupby("ratio").size()==3*plan["reps"]).all()
    if "split_total" in plan:
        assert (allocations.queue == allocations.split_queue).all()
    p = t[t.block=="power"]
    shared = ["rep","noise","method","n"]
    for cap,methods in ((.5,["ONS-Raw","EB-Raw"]),(.95,["Naive-E"])):
        same = pair[(pair.cap==cap)&pair.method.isin(methods)]
        merged = p.merge(same,on=shared,validate="one_to_one")
        assert len(merged)==len(same)==plan["reps"]*9*len(methods)
        assert (merged.labels_x==merged.labels_y).all() and (merged.approved_x==merged.approved_y).all()
    val = a.reference_test-a.best
    chosen = val>1e-10
    assert np.allclose(100*(a.reference_test-a.W)[chosen]/val[chosen],a.recovery[chosen])
    assert a.recovery[~chosen].isna().all()
    groups = {
        "table1": (a,["dataset","method"]),
        "table2": (family,["account","dataset","method"]),
        "strata": (a,["dataset","noise","d","method"]),
        "states": (t[t.block=="state"],["group","scale","method"]),
        "power": (p,["noise","method","n"]),
        "budget": (t[t.block=="split"],["noise","method","ratio"]),
        "resolution": (pd.concat([t[t.block=="parts"],pair[pair.block=="parts"]]),["method","n","parts"]),
        "matched": (pair[pair.block=="matched"],["noise","n","method","cap"]),
        "calibration": (cal[cal.block=="calibration"],["noise","alpha","method"]),
        "shift": (cal[cal.block=="shift"],["noise","v","h"]),
        "scaling": (scale,["method","d"]),
        "speed": (timing,["block","digits"])
    }
    agg = {name:aggregate(*group) for name,group in groups.items()}
    for name,tab in agg.items():
        tab.to_csv(out/(name+".csv"),index=False)
    a = agg["table1"].set_index(["dataset","method"])
    b = agg["table2"].set_index(["account","dataset","method"]).loc["ONS-Raw"]
    for name,arr,methods in (("table1",a,["Minimax","Naive-E","ONS-Raw"]),("table2",b,PROCS),
                             ("allmethods",a,MAIN)):
        (out/(name+".tex")).write_text(table(arr,methods,name),encoding="utf8")
    common = aggregate(pair[pair.block=="matched"],["method","n","cap"]).set_index(["method","n","cap"])
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}\toprule",
             r"Selection & Bet & \multicolumn{2}{c}{2,000} & \multicolumn{2}{c}{4,000} & \multicolumn{2}{c}{8,000} \\",
             r" & & $c=.5$ & $c=.95$ & $c=.5$ & $c=.95$ & $c=.5$ & $c=.95$ \\ \midrule"]
    for prefix,tag in [("Vanilla-","Vanilla"),("","Cert-SFS")]:
        for m in ("ONS-Raw","EB-Raw","Naive-E"):
            lines.append(" & ".join([tag,LABELS[m]]+[fmt(common.loc[(prefix+m,n,c)],"approved")
                         for n in [2000,4000,8000] for c in [.5,.95]])+r" \\")
    lines.append(r"\bottomrule\end{tabular}")
    (out/"caps.tex").write_text("\n".join(lines)+"\n",encoding="utf8")
    common.to_csv(out/"matched_pooled.csv")
    print("Verified row counts, account overlap, recovery, SHA-256 and paired labels.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    build(args.run,args.out)
