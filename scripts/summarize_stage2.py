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
SPLIT = ["dataset", "d", "noise", "rep"]
ACCOUNTS = ("ONS-Raw", "EB-Raw", "Naive-E", "Historical", "Historical-Raw", "CompositeRaw")
PREFIXES = ("", "Vanilla-")
CAPS = (.5, .95)
NATIVE = ACCOUNTS + ("Vanilla-ONS-Raw", "Vanilla-Historical")
EXTENDED = ("Gaussian", "t3", "Lognormal")
FILES = {"trials", "paired", "speed", "scaling", "calibration"}


def check(run):
    result = json.loads((run/"receipt.json").read_text("utf8"))
    names = set(result["rows"])
    if names not in (FILES, FILES | {"fair"}):
        raise ValueError("incomplete or unexpected run record types")
    required = {name + ".csv" for name in names} | {"protocol.json"}
    if set(result["sha256"]) != required or (run/"fair.csv").exists() != ("fair" in names):
        raise ValueError("missing or unexpected run checksums")
    for name,h in result["sha256"].items():
        with (run/name).open("rb") as f:
            stream = sha256()
            for buf in iter(lambda:f.read(1<<20),b""):
                stream.update(buf)
        if stream.hexdigest()!=h:
            raise ValueError(name)
    plan = json.loads((run/"protocol.json").read_text("utf8"))
    if "common_caps" in plan and ("fair" not in names or sorted(plan["common_caps"]) != list(CAPS)):
        raise ValueError("common-cap records disagree with the protocol")
    if "accounts" in plan and sorted(plan["accounts"]) != sorted(ACCOUNTS):
        raise ValueError("account list disagrees with the protocol")
    if "metadata" in plan and set(plan["metadata"]) != set(plan["data"]):
        raise ValueError("missing public data metadata")
    return result["rows"],plan


def _require_grid(rows, keys, expected, methods, caps=None):
    """Demand the complete Cartesian product, even if aggregate counts happen to match."""
    columns = keys + ["method"]
    count = len(methods)
    if caps is not None:
        columns.append("cap")
        count *= len(caps)
        if not rows.cap.isin(caps).all():
            raise ValueError("unexpected common cap")
    if (len(rows) != len(expected)*count or rows.duplicated(columns).any()
            or rows[columns].isna().any().any() or not rows.method.isin(methods).all()
            or not pd.MultiIndex.from_frame(rows[keys]).isin(pd.MultiIndex.from_frame(expected[keys])).all()):
        raise ValueError(f"incomplete or duplicate comparator grid for {methods}")


def checked_accounts(main, power, matched, plan, fair=None, main_4k=None):
    """Reconcile native and equal-cap replays per split without pooling repeated observations."""
    base = main[SPLIT].drop_duplicates()
    if (len(base) != plan["jobs"] or not main.n.eq(plan["verification"]).all()
            or not base.rep.isin(range(plan["reps"])).all()
            or not base.groupby(SPLIT[:-1]).size().eq(plan["reps"]).all()):
        raise ValueError("incomplete split roster")
    if "data" in plan:
        public = base[base.dataset!="synthetic"]
        if (set(public.dataset)!=set(plan["data"]) or not public.noise.eq("observed").all()
                or not public.groupby("dataset").d.nunique().eq(1).all()):
            raise ValueError("unexpected public data roster")
    if "noise" in plan:
        synth = base[base.dataset=="synthetic"]
        if (set(synth.noise)!=set(plan["noise"])
                or not synth.groupby("d").noise.nunique().eq(len(plan["noise"])).all()):
            raise ValueError("unexpected synthetic noise roster")
    _require_grid(main, SPLIT, base, MAIN)
    public_4k = plan.get("public_4k", [])
    extra_public = base[base.dataset.isin(public_4k)].assign(n=4000)
    if (not set(public_4k).issubset({"credit","acs"}) or set(extra_public.dataset)!=set(public_4k)
            or ("native_cap" in plan and set(public_4k)!=set(base.dataset).intersection({"credit","acs"}))
            or (public_4k and (main_4k is None or plan.get("public_budgets")!=[2000,4000]))):
        raise ValueError("incomplete public 4k roster")
    if main_4k is not None:
        _require_grid(main_4k, SPLIT+["n"], extra_public, MAIN)
        if not main_4k.block.eq("main_4k").all():
            raise ValueError("unexpected public 4k block")
        if len(main_4k):
            main = pd.concat([main, main_4k], ignore_index=True)
    extra = base[(base.dataset=="synthetic") & (base.d==20) & base.noise.isin(EXTENDED)]
    if len(extra) != len(EXTENDED)*plan["reps"]:
        raise ValueError("missing extended noise stratum")
    horizons = extra.merge(pd.DataFrame({"n":plan["budgets"]}),how="cross")
    keys = SPLIT + ["n"]
    _require_grid(power, keys, horizons, ACCOUNTS)
    matched_grid = horizons[horizons.n.isin([2000,4000,8000])]
    _require_grid(matched, keys, matched_grid, [p+m for p in PREFIXES for m in ACCOUNTS[:3]], CAPS)
    if fair is not None:
        full = pd.concat([base.assign(n=plan["verification"]), extra_public, horizons]).drop_duplicates()
        _require_grid(fair, keys, full, [p+m for p in PREFIXES for m in ACCOUNTS], CAPS)
        if not fair.block.eq("fair").all():
            raise ValueError("unexpected block in fair.csv")

    primary = main[main.method.isin(NATIVE)].copy()
    power = power.copy()
    adaptive = "native_cap" in plan
    if adaptive and plan["native_cap"]!=.95:
        raise ValueError("incorrect common native cap")
    for frame in (primary, power):
        expected = plan["native_cap"] if adaptive else np.where(frame.method.eq("Naive-E"), .95, .5)
        if ((fair is not None or adaptive) and "cap" not in frame) or ("cap" in frame and not frame.cap.eq(expected).all()):
            raise ValueError("incorrect native cap")
        frame["cap"] = expected
    rows = pd.concat([primary, power, matched, fair],ignore_index=True)
    rows["selector"] = np.where(rows.method.str.startswith("Vanilla-"), "Vanilla", "Cert")
    locked = ["U"]
    ids = {"stream_id", "candidate_id", "proxy_sd"}
    # Frozen v2 did not record fingerprints. It supports outcome consistency checks only.
    if adaptive or fair is not None or ids.intersection(rows):
        if not ids.issubset(rows) or rows.stream_id.isna().any():
            raise ValueError("missing arm fingerprints")
        if (rows.groupby(keys).stream_id.nunique().ne(1).any()
                or main.stream_id.isna().any() or main.groupby(keys).stream_id.nunique().ne(1).any()):
            raise ValueError("different verification prefixes for paired arms")
        main_ids = main.pivot(index=keys, columns="method", values="candidate_id")
        if (main_ids[["Minimax","Vanilla-ONS-Raw","Vanilla-Historical"]]
                .nunique(axis=1, dropna=False).ne(1).any()
                or main_ids[[*ACCOUNTS,"Student","Triple","Huber","Endpoint"]]
                .nunique(axis=1, dropna=False).ne(1).any()):
            raise ValueError("main comparisons use different candidate IDs")
        locked += ["candidate_id", "proxy_sd"]
    # Cert-SFS uses the declared budget. The validation-only Vanilla fit stays fixed.
    identity = SPLIT + ["selector"]
    if adaptive:
        rows["proposal_budget"] = rows.n.where(rows.selector.eq("Cert"), 0)
        identity += ["proposal_budget"]
    if (not rows.queue.isin(range(5)).all()
            or rows.groupby(identity).queue.nunique().ne(1).any()):
        raise ValueError("different queue sizes within a selector")
    if adaptive and "cert_queue" in rows:
        cert = rows.selector.eq("Cert")
        if (not rows.queue[~cert].eq(1).all() or not rows.queue[cert].eq(rows.cert_queue[cert]).all()
                or rows.groupby(keys).cert_queue.nunique(dropna=False).ne(1).any()):
            raise ValueError("inconsistent recorded Cert-SFS queue")
    empty = rows.selector.eq("Cert") & rows.queue.eq(0)
    if (rows.loc[empty,locked].notna().any().any() or rows.loc[~empty,locked].isna().any().any()
            or not np.isfinite(rows.loc[~empty,"U"]).all() or not rows.loc[~empty,"U"].gt(0).all()
            or ("proxy_sd" in locked and not (np.isfinite(rows.loc[~empty,"proxy_sd"])
                                              & rows.loc[~empty,"proxy_sd"].gt(0)).all())
            or (rows.groupby(identity)[locked].nunique(dropna=False)>1).any().any()):
        raise ValueError("candidate, scale or score bound changed within a selector")
    if (rows.groupby(SPLIT)[["reference","reference_test","best"]].nunique(dropna=False)>1).any().any():
        raise ValueError("different reference or candidate pool for paired arms")
    approved = rows.approved.eq(100)
    if (not rows.approved.isin([0,100]).all() or approved[empty].any()
            or not rows.labels[empty].eq(0).all()
            or not rows.labels.mod(1).eq(0).all()
            or not rows.labels[~empty].between(1,rows.n[~empty]).all()
            or not rows.labels[~approved & ~empty].eq(rows.n[~approved & ~empty]).all()
            or not np.allclose(rows.paid,100*rows.labels/rows.n,rtol=1e-12,atol=1e-12)):
        raise ValueError("inconsistent approval or label accounting")
    if (not rows.error.isin([0,1]).all() or not rows.valid.isin([0,100]).all()
            or not rows.valid.eq(rows.approved-100*rows.error).all()):
        raise ValueError("inconsistent false or valid approval flags")
    synthetic = rows.dataset.eq("synthetic")
    risk = rows.population_W.where(synthetic, rows.W)
    if (not rows.population_W.notna().eq(synthetic).all() or not np.isfinite(risk).all()
            or not rows.error.eq(approved & risk.ge(1.01*rows.reference)).all()):
        raise ValueError("inconsistent population or public test risk")
    denominator = rows.reference_test-rows.best
    recovery = 100*(rows.reference_test-rows.W)/denominator.where(denominator>1e-10)
    if (not np.isfinite(rows[["W","reference","reference_test","best"]]).all().all()
            or not np.allclose(rows.recovery,recovery,equal_nan=True)
            or not rows.loc[~approved,"W"].eq(rows.loc[~approved,"reference_test"]).all()):
        raise ValueError("incorrect fallback risk or normalized gain")
    outcomes = ["approved", "labels", "W", "population_W", "error", "valid"]
    if (rows.groupby(keys+["method","cap"])[outcomes].nunique(dropna=False)>1).any().any():
        raise ValueError("overlapping account replays disagree")
    if (rows[approved].groupby(identity)[["W","population_W"]].nunique(dropna=False)>1).any().any():
        raise ValueError("approved risk differs for a fixed candidate")
    if adaptive:
        if ("candidate_W" not in rows or not np.isfinite(rows.candidate_W).all()
                or not rows.W[approved].eq(rows.candidate_W[approved]).all()
                or not rows.reference_test[empty].eq(rows.candidate_W[empty]).all()
                or rows.groupby(identity).candidate_W.nunique(dropna=False).gt(1).any()
                or rows.groupby(SPLIT+["candidate_id"]).candidate_W.nunique().gt(1).any()):
            raise ValueError("inconsistent pre-approval candidate risk")
        rows = rows.drop(columns="proposal_budget")
    return rows


def check_allocations(power, allocations, plan):
    """Match each custom validation count to all and only extended splits."""
    total = plan.get("split_total", 4000)
    counts = plan["split_validation"]
    if (not counts or sorted(set(counts))!=counts
            or not all(type(v) is int and 1<=v<=total-2 for v in counts)):
        raise ValueError("invalid allocation grid")
    expected = power[SPLIT].drop_duplicates().merge(
        pd.DataFrame({"n":[total-v for v in counts]}), how="cross")
    _require_grid(allocations, SPLIT+["n"], expected, ["ONS-Raw"])
    if not np.allclose(allocations.ratio, (total-allocations.n)/total, rtol=0, atol=1e-15):
        raise ValueError("incorrect allocation ratio")
    if "split_total" in plan:
        empty = allocations.split_queue.eq(0)
        if (not allocations.queue.eq(allocations.split_queue).all()
                or not allocations.queue.isin(range(5)).all()
                or allocations.stream_id.isna().any()
                or not allocations.candidate_id.isna().eq(empty).all()
                or not allocations.loc[empty,["approved","labels"]].eq(0).all().all()
                or not allocations.labels[~empty].between(1,allocations.n[~empty]).all()):
            raise ValueError("inconsistent allocation queue or labels")


def check_family(main, family, cap=.5):
    """Check the common queue, first rejection set and any-error indicator."""
    accounts = ("ONS-Raw", "EB-Raw", "Historical", "CompositeRaw")
    head = main[main.method=="ONS-Raw"].set_index(SPLIT)
    if (len(family)!=len(head)*len(accounts)*len(PROCS)
            or family.duplicated(SPLIT+["method","account"]).any()
            or not family.method.isin(PROCS).all() or not family.account.isin(accounts).all()
            or not pd.MultiIndex.from_frame(family[SPLIT]).isin(head.index).all()):
        raise ValueError("incomplete family comparator grid")
    lock = ["queue","n","reference","reference_test","best"]
    if "stream_id" in main:
        lock += ["stream_id"]
    source = head[lock].reindex(pd.MultiIndex.from_frame(family[SPLIT]))
    if not family[lock].reset_index(drop=True).eq(source.reset_index(drop=True)).all().all():
        raise ValueError("family procedures used different queues, prefixes or risks")
    if "stream_id" not in main:
        return  # v2 did not record the queue or the rejected subset.
    metadata = ["queue_ids","null_indices","rejected_indices"]
    if (not set(metadata).issubset(family) or family[metadata].isna().any().any()
            or (family.groupby(SPLIT)[metadata[:2]].nunique()!=1).any().any()):
        raise ValueError("inconsistent queue membership or null composition")
    heads = head.candidate_id.reindex(pd.MultiIndex.from_frame(family[SPLIT]))
    for row,first in zip(family.itertuples(index=False), heads):
        ids = json.loads(row.queue_ids)
        raw_nulls = json.loads(row.null_indices)
        raw_taken = json.loads(row.rejected_indices)
        if (not isinstance(ids,list) or not all(isinstance(v,str) and v for v in ids)
                or not all(isinstance(ix,list) and all(type(i) is int for i in ix)
                           and len(ix)==len(set(ix)) for ix in (raw_nulls,raw_taken))):
            raise ValueError("invalid family queue or rejection indices")
        nulls, taken = set(raw_nulls), set(raw_taken)
        if (len(ids)!=row.queue or len(set(ids))!=row.queue
                or (ids and (pd.isna(first) or ids[0]!=first)) or (not ids and not pd.isna(first))
                or not (nulls | taken).issubset(range(len(ids)))
                or (row.method=="fixed_sequence" and raw_taken!=list(range(len(taken))))
                or row.cap!=cap
                or row.approved!=100*bool(taken) or row.error!=int(bool(nulls & taken))
                or (taken and (pd.isna(row.candidate_id) or row.candidate_id not in {ids[i] for i in taken}
                               or not 1<=row.labels<=row.n))
                or (not taken and (not pd.isna(row.candidate_id) or row.W!=row.reference_test
                                   or row.labels!=(row.n if ids else 0)))
                or row.valid!=100*int(bool(taken) and ids.index(row.candidate_id) not in nulls)):
            raise ValueError("family rejection or deployment inconsistent with recorded indices")


def paired_effects(rows):
    """Exploratory A minus B estimates. Pair within splits before computing any SE."""
    metrics = ["approved", "valid", "labels", "W", "recovery", "population_W"]
    pieces = []
    for block, data in rows.groupby("block"):
        grid = block in ("matched", "fair")
        methods = ACCOUNTS[:3] if block == "matched" else ACCOUNTS
        contrasts = [(m, "Naive-E") for m in methods if m != "Naive-E"]
        contrasts += [("ONS-Raw","EB-Raw")]
        if "Historical" in methods:
            contrasts += [(m, "Historical") for m in methods if m not in ("Historical","Naive-E")]
        if grid:
            contrasts += [("Vanilla-"+a,"Vanilla-"+b) for a,b in contrasts]
        keys = SPLIT + ["n"] + (["cap"] if grid else [])
        arms = {m: group.set_index(keys,drop=False).sort_index() for m,group in data.groupby("method")}
        contrasts += [(m,"Vanilla-"+m) for m in methods if "Vanilla-"+m in arms]
        for a,b in contrasts:
            x,y = arms[a],arms[b]
            if not x.index.equals(y.index) or not x.index.is_unique:
                raise ValueError("paired methods have different split identities")
            delta = x[metrics]-y[metrics]
            hit_a,hit_b = x.approved.eq(100),y.approved.eq(100)
            pieces.append(delta.assign(block=block, a=a, b=b, cap_a=x.cap, cap_b=y.cap,
                                       only_a=hit_a & ~hit_b, only_b=hit_b & ~hit_a,
                                       both=hit_a & hit_b, neither=~hit_a & ~hit_b)
                          .reset_index()[SPLIT+["n","block","a","b","cap_a","cap_b",
                                                "only_a","only_b","both","neither"]+metrics])
    effects = pd.concat(pieces, ignore_index=True)
    fields = ["block","dataset","n","a","b","cap_a","cap_b"]
    counts = ["only_a","only_b","both","neither"]
    by = effects.groupby(fields+["d","noise"])
    stats = by[metrics].agg(["count","mean","sem"])
    stats.columns = ["_".join(k) for k in stats.columns]
    strata = by[counts].sum().join(stats).reset_index()
    # Each predeclared stratum has equal weight. An undefined stratum mean
    # (or SE) cannot be replaced by a zero or omitted from the denominator.
    pooled = strata.groupby(fields)
    total = pooled[counts+[m+"_count" for m in metrics]].sum()
    for m in metrics:
        mean,sem = m+"_mean",m+"_sem"
        total[mean] = pooled[mean].mean().where(pooled[mean].count().eq(pooled.size()))
        total[sem] = pooled[sem].agg(lambda s: np.linalg.norm(s.to_numpy())/len(s))
    return total.reset_index(), strata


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
            if k in ("recovery","pop_recovery") and not equal.all():
                # A missing gain denominator must not shift weight to other strata.
                means = strata[k].mean().groupby(level=list(range(len(cols)))).mean()
                a.loc[~equal,(k,"mean")] = means.where(sizes["min"]>0)[~equal]
                a.loc[~equal,(k,"sem")] = pooled[~equal]
    a.columns = ["_".join(x) for x in a.columns]
    return a.reset_index()


def selection_pairs(accounts, cap):
    """Use paired proposals for U and a positive common gap for normalized gain."""
    methods = ("ONS-Raw", "Vanilla-ONS-Raw")
    main = accounts.block.isin(["main","main_4k"])
    extended = accounts.block.eq("matched") & accounts.n.eq(4000)
    sample = accounts.loc[(main | extended) & accounts.cap.eq(cap)
                          & accounts.method.isin(methods)].copy()
    keys = SPLIT + ["n"]
    pairs = sample.groupby(keys)
    if (pairs.method.nunique().ne(2).any() or pairs.size().ne(2).any()
            or pairs.recovery.count().eq(1).any()):
        raise ValueError("incomplete ONS pair or mismatched gain denominators")
    sample.loc[pairs.U.transform("count").ne(2), "U"] = np.nan
    return aggregate(sample[keys + ["method","cap","U","recovery"]],
                     ["dataset","d","noise","n","method","cap"])


def fmt(q,metric):
    if metric=="recovery" and "recovery_mean" not in q:
        return "---"  # no positive reference-to-best difference in the whole table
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


def shift_null(cal):
    """Keep the strict diagnostic and count equality in the statistical null."""
    d = cal.loc[cal.block.eq("shift")].copy()
    if (not d.approved.isin([0,1]).all() or not np.isfinite(d.theta).all()
            or not d.error.eq(d.approved*d.theta.gt(0)).all()):
        raise ValueError("invalid strict shift diagnostic")
    d["strict"] = d.error
    d["null"] = d.approved*d.theta.ge(0)
    tab = d.groupby(["noise","v","theta"])[["approved","strict","null"]].agg(
        ["sum","count","mean","sem"])
    tab.columns = ["_".join(k) for k in tab.columns]
    return tab.reset_index()


def reference_table(main):
    """Summarize the optional validation screen and synthetic oracle risks."""
    a = main.loc[main.method.eq("Minimax")].copy()
    synth = a.dataset.eq("synthetic")
    gate = a.gated_selected.eq(1)
    oracle = a[["oracle_endpoint","oracle_worst"]]
    if (not a.gated_selected.isin([0,1]).all()
            or not a.gated_error.eq(gate & a.error.eq(1)).all()
            or not a.gated_W.eq(a.W.where(gate,a.reference_test)).all()
            or not np.isfinite(oracle[synth]).all().all()
            or not oracle[~synth].isna().all().all()
            or (a.oracle_endpoint>a.oracle_worst).any()
            or (a.oracle_worst>np.minimum(a.population_W,a.reference)).any()):
        raise ValueError("inconsistent validation gate or population references")
    fields = ["gated_selected","gated_W","gated_error","oracle_endpoint","oracle_worst"]
    tab = a.groupby(["dataset","noise","d"])[fields].agg(["count","mean","sem"])
    tab.columns = ["_".join(k) for k in tab.columns]
    return tab.reset_index()


def build(run,out):
    dest = out.resolve()
    if (dest.is_relative_to(run.resolve())
            or any((parent/name).exists() for parent in (dest,*dest.parents)
                   for name in ("receipt.json","protocol.json","trials.csv","paired.csv"))):
        raise ValueError("write outside the archived run")
    if not __debug__:
        raise RuntimeError("Run without -O so data checks are enabled.")
    counts,plan = check(run)
    out.mkdir(exist_ok=True,parents=True)
    for target in out.iterdir():
        if target.suffix.lower() in (".csv",".tex") and (
                target.is_symlink() or not target.is_file() or target.stat().st_nlink > 1):
            raise ValueError(f"unsafe report target {target.name}")
    if "fair" not in counts and any((out/name).exists() for name in
                                    ("fair.csv","fair_pooled.csv","reference_diagnostics.csv")):
        raise ValueError("select a fresh report directory for the v2 release")
    if not plan.get("public_4k") and any((out/name).exists() for name in ("table1_4k.csv","table2_4k.csv")):
        raise ValueError("select a fresh report directory without public 4k tables")
    if "native_cap" not in plan and (out/"selection_pairs.csv").exists():
        raise ValueError("select a fresh report directory without revised selection pairs")
    # One last-bit change in test risk can change a tiny recovery denominator.
    # Preserve v2's original parser for byte-for-byte legacy table replication.
    read = dict(low_memory=False, float_precision="round_trip" if "fair" in counts else None)
    t = pd.read_csv(run/"trials.csv",**read)
    pair = pd.read_csv(run/"paired.csv",**read)
    fair = pd.read_csv(run/"fair.csv",**read) if "fair" in counts else None
    if fair is not None and len(fair)!=counts["fair"]:
        raise ValueError("fair")
    timing = pd.read_csv(run/"speed.csv")
    scale = pd.read_csv(run/"scaling.csv")
    ccols = ["method","alpha","error","noise","block","v","rep","h","approved","theta"]
    cal = pd.read_csv(run/"calibration.csv",usecols=ccols)
    for frame,key in zip((t,pair,timing,scale,cal),("trials","paired","speed","scaling","calibration")):
        if len(frame)!=counts[key]:
            raise ValueError(key)
    a = t[t.block=="main"]
    family = t[t.block=="family"]
    a4 = t[t.block=="main_4k"]
    family4 = t[t.block=="family_4k"]
    cap = plan.get("native_cap", .5)
    if "native_cap" in plan:
        for frame in (t[t.block.isin(["split","parts"])], pair[pair.block=="parts"]):
            if "cap" not in frame or not frame.cap.eq(cap).all():
                raise ValueError("unexpected split or resolution cap")
    keys = ["dataset","noise","d","rep"]
    assert len(a)==plan["jobs"]*len(MAIN) and not a.duplicated(keys+["method"]).any()
    assert (a.groupby(keys).method.nunique()==len(MAIN)).all()
    check_family(a, family, cap)
    if len(a4) or len(family4):
        check_family(a4, family4, cap)
    assert (a.valid==a.approved-100*a.error).all()
    assert (a4.valid==a4.approved-100*a4.error).all()
    assert (t.paid.dropna().between(0,100)).all()
    assert np.allclose(t.loc[t.paid.notna(),"labels"],t.paid.dropna()*t.loc[t.paid.notna(),"n"]/100)
    assert not cal.duplicated(["rep","noise","method","alpha","block","v"]).any()
    assert len(cal)==322*plan["calibration"]
    nulls = shift_null(cal)
    cal = cal.drop(columns=["approved","theta"])
    assert (scale.match.dropna()==1).all() and timing.sufficient.all()
    p = t[t.block=="power"]
    accounts = checked_accounts(a, p, pair[pair.block=="matched"], plan, fair, a4)
    check_allocations(p, t[t.block=="split"], plan)
    effects, by_stratum = paired_effects(accounts)
    for frame in (a, a4):
        val = frame.reference_test-frame.best
        chosen = val>1e-10
        assert np.allclose(100*(frame.reference_test-frame.W)[chosen]/val[chosen],frame.recovery[chosen])
        assert frame.recovery[~chosen].isna().all()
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
    if fair is not None:
        groups["fair"] = (fair,["dataset","d","noise","n","method","cap"])
        groups["fair_pooled"] = (fair,["dataset","n","method","cap"])
    if plan.get("public_4k"):
        groups["table1_4k"] = (a4,["dataset","method"])
        groups["table2_4k"] = (family4,["account","dataset","method"])
    agg = {name:aggregate(*group) for name,group in groups.items()}
    if "native_cap" in plan:
        agg["selection_pairs"] = selection_pairs(accounts, cap)
    if plan.get("reference_diagnostics"):
        agg["reference_diagnostics"] = reference_table(a)
    effects.to_csv(out/"paired_effects.csv",index=False)
    by_stratum.to_csv(out/"paired_effects_by_stratum.csv",index=False)
    nulls.to_csv(out/"shift_null.csv",index=False)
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
    print("Verified row counts, comparator grids, account overlap, recovery, SHA-256 and paired labels.")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    build(args.run,args.out)
