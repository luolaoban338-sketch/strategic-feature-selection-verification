"""Deterministic calculations only. No experiment files or random simulation."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import warnings

if not __debug__:
    raise RuntimeError("Use Python without -O")
sys.dont_write_bytecode=True
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",MKL_CBWR="COMPATIBLE")
import numpy as np
import scipy
from radial import radial
from projection import projected
from polar import polar

HERE=Path(__file__).resolve().parent
PIN="9c8914007bb2eb0d4dd519ab689da6bf8e61cfe3ab447a1785719c8c6ad75cb1"
TARGETS=("points.csv","central.csv","by_dimension.csv","result.json")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    for location in (HERE,HERE.parent,HERE.parents[1]):
        assert not list(location.glob("STOP*")),location
    hashes={k:digest((HERE/k).read_bytes()) for k in ("plan.json","compute.py","projection.py","polar.py","radial.py")}
    assert hashes["plan.json"]==PIN
    return hashes


def encode(rows):
    text=io.StringIO(newline="")
    out=csv.DictWriter(text,fieldnames=list(rows[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return text.getvalue().encode("utf-8-sig")


def calculate():
    code=sources()
    plan=json.loads((HERE/"plan.json").read_text("utf-8"))
    tol=plan["abs_check_tolerance"]
    assert plan["quantile"]==.975 and plan["alpha"]==.05 and plan["epsilon"]==.01
    assert plan["radius_cutoff"]==plan["normal_cutoff"]==12 and plan["legendre_orders"]==[64,128]
    points,zeros=[],[]
    with warnings.catch_warnings():
        warnings.simplefilter("error",RuntimeWarning)
        for m in plan["dimensions"]:
            for H,c in plan["bias_direction"]:
                a=radial(m,H,c)
                b=projected(m,H,c)
                gap=abs(a["p_radius"]-b["p_normal_128"])
                assert gap<tol and b["normal_order_gap"]<tol
                assert a["quad_error_estimate"]<tol and a["density_mass_error"]<tol
                assert a["radius_tail_bound"]<tol and b["normal_tail"]<tol
                assert abs(a["t975"]-b["t975_beta"])<tol
                assert abs(a["g"]-b["g_alternative"])<tol
                tiny=max(a["p_radius"],b["p_normal_128"])<plan["small_value_display_threshold"]
                points.append(dict(**a,**b,absolute_gap=gap,below_display_threshold=int(tiny)))
                if H==0:
                    ref=polar(m)
                    dr=abs(ref["p_polar"]-a["p_radius"])
                    dp=abs(ref["p_polar"]-b["p_normal_128"])
                    assert dr<tol and dp<tol and ref["polar_quad_estimate"]<tol
                    zeros.append(dict(**ref,p_radius=a["p_radius"],p_normal_128=b["p_normal_128"],
                                     radius_gap=dr,normal_gap=dp))
    assert len(points)==40 and len(zeros)==4 and sources()==code
    lookup={(r["m"],r["H"],r["c"]):r for r in points}
    assert len(lookup)==len(points)
    simple=[]
    for H,c in plan["bias_direction"]:
        row={"H":H,"c":c}
        for m in plan["dimensions"]:
            entry=lookup[m,H,c]
            row[f"probability_m{m}"]=("<1e-12" if entry["below_display_threshold"]
                                      else f'{entry["p_radius"]:.9g}')
        simple.append(row)
    contents=dict(zip(TARGETS[:3],map(encode,(points,zeros,simple)),strict=True))
    checks=("boundary_residual","density_mass_error","radius_tail_bound","quad_error_estimate",
            "normal_order_gap","normal_tail","absolute_gap")
    summary=dict(status="passed",scope=plan["scope"],id=plan["id"],source=code,points=len(points),
                 zero_bias_checks=len(zeros),epsilon=.01,alpha=.05,
                 new_observations=0,new_random_draws=0,new_fits=0,used_experiment_data=False,
                 absolute_check_tolerance=tol,
                 largest_values={k:max(x[k] for x in points) for k in checks},
                 polar_max_gap=max(max(x["radius_gap"],x["normal_gap"]) for x in zeros),
                 polar_max_quad_estimate=max(x["polar_quad_estimate"] for x in zeros),
                 points_above_005=sum(x["p_radius"]>.05 for x in points),
                 points_below_display_threshold=sum(x["below_display_threshold"] for x in points),
                 environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                 files={k:digest(v) for k,v in contents.items()})
    contents["result.json"]=(json.dumps(summary,indent=2,allow_nan=False)+"\n").encode()
    return contents


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--write",action="store_true",help="First creation only, no overwriting.")
    modes.add_argument("--check",action="store_true",help="Recompute the fixed points and check all files.")
    args=parser.parse_args()
    if args.write:
        assert not any((HERE/f).exists() for f in TARGETS)
    results=calculate()
    for k in TARGETS:
        file=HERE/k
        if args.write:
            with file.open("xb") as h:
                h.write(results[k])
        assert file.read_bytes()==results[k],k
    print("PASS 40 fixed points and 4 additional polar checks.",digest(results["result.json"]))


if __name__=="__main__":
    main()
