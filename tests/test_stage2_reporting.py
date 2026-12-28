"""Validate paired reporting on fixed records without running any benchmark."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import summarize_stage2 as report


def fixture_rows():
    """Two splits per stratum, including an empty Cert queue and a zero recovery denominator."""
    plan = dict(verification=2000, jobs=8, reps=2, budgets=[250, 2000, 4000, 8000])
    main, power, matched, fair = [], [], [], []

    def row(block, method, n, cap):
        vanilla = method.startswith("Vanilla-") or method in {"Minimax","Nominal"}
        active = bool(queue) or vanilla
        hit = active and (method != "Naive-E" or noise != "Gaussian" or rep != 0)
        labels = (30 if hit else n) if active else 0
        risk = (1 if vanilla else 1.5) if hit else 2.
        return dict(block=block, dataset="hcc" if public else "synthetic",
                    d=13 if public else 20, noise=noise, rep=rep, n=n, cap=cap,
                    method=method, queue=1 if vanilla else queue, stream_id=f"{noise}-{rep}-{n}",
                    candidate_id=f"model-{vanilla}" if active else None,
                    U=18. if active else None, proxy_sd=.03 if active else None,
                    approved=100*hit, valid=100*hit, error=0, paid=100*labels/n, labels=labels,
                    W=risk, reference=2., reference_test=2., best=2. if public and not rep else 1.,
                    population_W=np.nan if public else risk,
                    recovery=np.nan if public and not rep else (2.-risk)*100)

    for noise in (*report.EXTENDED, "observed"):
        public = noise == "observed"
        for rep in (0,1):
            queue = 0 if public and rep else 2
            for method in report.MAIN:
                main.append(row("main", method, 2000, .95 if method == "Naive-E" else .5))
            for n in ([2000] if public else plan["budgets"]):
                for method in report.ACCOUNTS:
                    if not public:
                        power.append(row("power", method, n, .95 if method == "Naive-E" else .5))
                    for cap in report.CAPS:
                        for prefix in report.PREFIXES:
                            fair.append(row("fair", prefix+method, n, cap))
                            if not public and n>=2000 and method in report.ACCOUNTS[:3]:
                                matched.append(row("matched", prefix+method, n, cap))
    return [pd.DataFrame(rows) for rows in (main,power,matched)] + [plan, pd.DataFrame(fair)]


def test_stratified_paired_differences_and_native_caps():
    args = fixture_rows()
    args[-1] = args[-1].iloc[::-1]  # row order cannot establish pairing
    total, strata = report.paired_effects(report.checked_accounts(*args))
    pair = total[(total.a=="ONS-Raw") & (total.b=="Naive-E") & (total.n==2000)]
    assert set(pair.block)=={"main","power","matched","fair"}
    assert pair[pair.block=="power"].cap_b.item()==.95
    equal = pair[pair.block=="fair"]
    assert (equal.cap_a==equal.cap_b).all()
    assert len(equal)==4
    effect = equal[(equal.dataset=="synthetic") & (equal.cap_a==.5)].iloc[0]
    # Only the first Gaussian split has an approval difference. Its stratum
    # mean and SEM are both 50 points. The other two strata have zero variance.
    assert effect.only_a==1 and effect.both==5 and effect.only_b==0
    assert effect.approved_mean==pytest.approx(50/3)
    assert effect.approved_sem==pytest.approx(50/3)
    assert effect.W_mean==pytest.approx(-.5/6)
    assert effect.labels_mean==pytest.approx((30-2000)/6)
    assert effect.recovery_mean==pytest.approx(50/6)
    public = equal[(equal.dataset=="hcc") & (equal.cap_a==.5)].iloc[0]
    assert public.recovery_count==1 and np.isnan(public.recovery_sem)
    assert public.W_count==2 and public.neither==1
    assert public.population_W_count==0 and np.isnan(public.population_W_mean)
    assert set(strata.noise)==set(report.EXTENDED)|{"observed"}
    assert set(total.query("n==250").block)=={"power","fair"}


def test_v2_records_without_fingerprints():
    main,power,matched,plan,_ = fixture_rows()
    for frame in (main,power,matched):
        frame.drop(columns=["candidate_id","stream_id","proxy_sd"],inplace=True)
    for frame in (main,power):
        frame.drop(columns=["cap"],inplace=True)
    accounts = report.checked_accounts(main,power,matched,plan)
    assert len(accounts)==8*len(report.NATIVE)+6*4*6+6*3*12


def budget_specific_rows():
    main,power,matched,plan,fair = fixture_rows()
    plan.update(native_cap=.95,public_budgets=[2000,4000],public_4k=["credit"])
    for frame in (main,power,matched,fair):
        frame.loc[frame.dataset.eq("hcc"), "dataset"] = "credit"
    for frame in (main,power):
        frame["cap"] = .95
    extra = main[main.dataset.eq("credit")].assign(block="main_4k",n=4000)
    fair = pd.concat([fair,fair[fair.dataset.eq("credit")].assign(n=4000)],ignore_index=True)
    for frame in (main,power,matched,fair,extra):
        frame["candidate_W"] = frame.candidate_id.map({"model-True":1., "model-False":1.5}).fillna(2.)
        new = frame.n.eq(4000)
        frame.loc[new,"stream_id"] = "prefix_4k"
        frame.loc[new,"paid"] = frame.loc[new,"labels"]/40
        changed = new & frame.candidate_id.eq("model-False")
        frame.loc[changed,["candidate_id","U","queue","candidate_W"]] = ["cert_4k",15.,3,1.25]
        approved = changed & frame.approved.eq(100)
        frame.loc[approved,"W"] = 1.25
        frame.loc[approved & frame.dataset.eq("synthetic"),"population_W"] = 1.25
        frame.loc[approved & frame.recovery.notna(),"recovery"] = 75.
    return main,power,matched,plan,fair,extra


def test_budget_specific_proposals_and_common_caps():
    args = budget_specific_rows()
    accounts = report.checked_accounts(*args)
    assert accounts[accounts.block.isin(["main","main_4k","power"])].cap.eq(.95).all()
    pairs = report.selection_pairs(accounts,.95)
    assert set(pairs.n)=={2000,4000}
    assert pairs.cap.eq(.95).all()
    public = pairs[pairs.dataset.eq("credit")]
    assert len(public)==4 and public.U_count.eq(1).all() and public.recovery_count.eq(1).all()
    assert public.query("n==4000 and method=='ONS-Raw'").U_mean.item()==15.
    total,_ = report.paired_effects(accounts)
    assert set(total.query("dataset=='credit' and n==4000").block)=={"main_4k","fair"}
    with pytest.raises(ValueError,match="public 4k"):
        report.checked_accounts(*args[:-1])
    with pytest.raises(ValueError,match="comparator grid"):
        report.checked_accounts(*args[:-1],args[-1].iloc[:-1])


@pytest.mark.parametrize("problem",["old_cap","risk","candidate","vanilla"])
def test_budget_cannot_change_an_arm_within_a_pair(problem):
    main,power,matched,plan,fair,extra = budget_specific_rows()
    chosen = fair.n.eq(4000)
    if problem=="old_cap":
        extra.loc[extra.method.eq("EB-Raw"),"cap"] = .5
    if problem=="risk":
        fair.loc[chosen & fair.method.eq("ONS-Raw"),"candidate_W"] = 1.7
    if problem=="candidate":
        fair.loc[chosen & fair.cap.eq(.5) & fair.method.eq("ONS-Raw"),"candidate_id"] = "other"
    if problem=="vanilla":
        for frame in (extra,matched,fair):
            vanilla = frame.method.str.startswith("Vanilla-") | frame.method.eq("Minimax")
            frame.loc[frame.n.eq(4000) & vanilla,"candidate_id"] = "new_vanilla"
    with pytest.raises(ValueError):
        report.checked_accounts(main,power,matched,plan,fair,extra)


def test_equal_stratum_weight_despite_missing_gains():
    rows = pd.DataFrame(dict(noise=["Gaussian"]*3+["t3"]*3, d=20, n=2000,
                             recovery=[0.,0.,0.,100.,100.,np.nan]))
    result = report.aggregate(rows,["n"]).iloc[0]
    assert result.recovery_count==5 and result.recovery_mean==50 and result.recovery_sem==0
    rows.loc[rows.noise=="t3","recovery"] = np.nan
    result = report.aggregate(rows,["n"]).iloc[0]
    assert np.isnan(result.recovery_mean) and np.isnan(result.recovery_sem)


def test_public_target_and_native_caps_are_checked():
    args = fixture_rows()
    args[0].drop(columns=["cap"], inplace=True)
    with pytest.raises(ValueError,match="native cap"):
        report.checked_accounts(*args)
    args = fixture_rows()
    for frame in (args[0],args[-1]):
        frame.loc[frame.dataset=="hcc", "reference"] = .5
    with pytest.raises(ValueError,match="public test risk"):
        report.checked_accounts(*args)


@pytest.mark.parametrize("column,value", [
    ("cap", .6), ("rep", 19), ("method","unknown"), ("d",99), ("n",500),
    ("stream_id","wrong prefix"), ("candidate_id","wrong candidate"),
    ("proxy_sd",.12), ("U",20.), ("reference",8.), ("labels",0), ("W",.14),
])
def test_mismatched_records_are_rejected(column,value):
    args = fixture_rows()
    args[-1].loc[0,column] = value
    with pytest.raises(ValueError):
        report.checked_accounts(*args)


def test_same_counts_cannot_mask_missing_vanilla_comparison():
    args = fixture_rows()
    rows = args[2]
    first,second = rows.index[rows.method=="Vanilla-Naive-E"][:2]
    rows.loc[first] = rows.loc[second]
    with pytest.raises(ValueError, match="comparator grid"):
        report.checked_accounts(*args)


def test_primary_and_matched_overlap_checks_risk_and_paid_labels():
    args = fixture_rows()
    matched = args[2]
    matched.loc[0, ["labels","paid"]] = [60, 3.]
    with pytest.raises(ValueError, match="overlapping"):
        report.checked_accounts(*args)


def test_incomplete_receipt_rejected(tmp_path):
    receipt = dict(rows=dict.fromkeys(report.FILES,1),sha256={})
    (tmp_path/"receipt.json").write_text(json.dumps(receipt), encoding="utf8")
    with pytest.raises(ValueError,match="checksums"):
        report.check(tmp_path)


def test_incomplete_run_cannot_be_export_target(tmp_path):
    (tmp_path/"protocol.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError,match="outside"):
        report.build(tmp_path/"source",tmp_path)
    with pytest.raises(ValueError,match="outside"):
        report.build(tmp_path/"source", tmp_path/"report")


def test_family_error_counts_any_false_approval_even_when_deployment_is_valid():
    main = fixture_rows()[0].iloc[:len(report.MAIN)]
    head = main[main.method=="ONS-Raw"].iloc[0].to_dict()
    family = pd.DataFrame([
        dict(head, method=method, account=account, queue_ids='["model-False","second"]',
             null_indices="[1]", rejected_indices="[0,1]", approved=100, valid=100, error=1)
        for method in report.PROCS
        for account in ("ONS-Raw","EB-Raw","Historical","CompositeRaw")])
    report.check_family(main, family)
    family.loc[0, "error"] = 0
    with pytest.raises(ValueError, match="rejection"):
        report.check_family(main, family)
    family.loc[0, "error"] = 1
    family["rejected_indices"] = "[0,0,1]"
    with pytest.raises(ValueError, match="indices"):
        report.check_family(main, family)
    family["rejected_indices"] = "[0,1]"
    family["queue_ids"] = '["second","model-False"]'
    with pytest.raises(ValueError, match="rejection"):
        report.check_family(main, family)


def allocations_for(power):
    heads = power[(power.method=="ONS-Raw") & (power.n==2000)]
    return pd.concat([heads.assign(block="split", ratio=v/4000, n=4000-v,
                                   stream_id=f"split-{v}", split_queue=heads.queue,
                                   labels=1, paid=100/(4000-v))
                      for v in [1,3998]], ignore_index=True)


def test_split_counts_must_cover_the_same_extended_splits():
    _,power,_,plan,_ = fixture_rows()
    plan.update(split_total=4000, split_validation=[1,3998])
    records = allocations_for(power)
    report.check_allocations(power,records,plan)
    records.loc[0,"d"] = 50
    with pytest.raises(ValueError,match="comparator grid"):
        report.check_allocations(power,records,plan)


def test_full_report_schema_with_empty_queues_custom_allocations_and_public_rows(tmp_path):
    """Exercise the CSV reader, receipt and all table writers using fixed records only."""
    main,power,matched,plan,fair = fixture_rows()
    data = dict.fromkeys(("hcc","acs","credit"),"fixture")
    plan.update(jobs=12, split_total=4000, split_validation=[1,3998], calibration=1,
                data=data, metadata=data, accounts=report.ACCOUNTS,
                common_caps=report.CAPS, noise=report.EXTENDED)

    def public(frame):
        return pd.concat([frame]+[frame[frame.dataset=="hcc"].assign(dataset=ds)
                                  for ds in ("acs","credit")], ignore_index=True)

    main, fair = public(main), public(fair)
    # The ordinary fast CSV parser can double the tiny gain in this row.
    ref, risk = 1.0000000001000007, 1.0000000001000005
    gain = 100*(ref-risk)/(ref-1.)
    for frame in (main, fair):
        frame.loc[(frame.dataset=="acs") & (frame.rep==0),
                  ["W","reference_test","best","recovery"]] = [risk,ref,1.,gain]
    family = []
    for r in main[main.method=="ONS-Raw"].to_dict("records"):
        queue = [r["candidate_id"],"second"] if r["queue"] else []
        for proc in report.PROCS:
            for account in ("ONS-Raw","EB-Raw","Historical","CompositeRaw"):
                obj = dict(r, block="family", account=account, method=proc, queue_ids=json.dumps(queue),
                           null_indices="[]", rejected_indices="[0]" if queue else "[]")
                family.append(obj)
    state = dict(block="state",group=41,scale=1.,W=1.,error=0,method="Minimax")
    part = dict(block="parts",parts=0,method="Segment",width=None,approved=0,labels=0,error=0)
    trials = pd.DataFrame(main.to_dict("records")+power.to_dict("records")+family+
                          allocations_for(power).to_dict("records")+[state,dict(part,n=2000)])
    rows = dict(trials=trials, fair=fair,
                paired=pd.DataFrame(matched.to_dict("records")+[dict(part,n=4000)]),
                calibration=pd.DataFrame(dict(rep=0,noise="t3",v=range(322),method="ONS-Raw",
                                              block=["calibration"]+["shift"]*321,h=1,alpha=.05,
                                              approved=0,theta=0.,error=0)),
                scaling=pd.DataFrame([dict(method="Direct",d=20,match=1,ms=1)]),
                speed=pd.DataFrame([dict(block="timing",digits=16,sufficient=True,ms=1)]))
    run, out = tmp_path/"inputs", tmp_path/"report"
    run.mkdir()
    for name,frame in rows.items():
        frame.to_csv(run/(name+".csv"),index=False)
    (run/"protocol.json").write_text(json.dumps(plan), encoding="utf8")
    receipt = dict(rows={k:len(v) for k,v in rows.items()},
                   sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in run.iterdir()})
    (run/"receipt.json").write_text(json.dumps(receipt), encoding="utf8")
    report.build(run,out)
    assert len(list(out.glob("*.csv")))==18
    assert len(list(out.glob("*.tex")))==4
    assert set(pd.read_csv(out/"budget.csv").ratio)=={1/4000,3998/4000}
    pooled = pd.read_csv(out/"fair_pooled.csv")
    assert set(pooled.dataset)==set(data)|{"synthetic"}
    acs = pooled[(pooled.dataset=="acs") & (pooled.method=="ONS-Raw")]
    assert len(acs)==2 and np.allclose(acs.recovery_mean, gain/2)


def test_shift_equality_is_a_null_but_not_a_strict_violation():
    rows = pd.DataFrame(dict(block="shift", noise="t3", v=[0,.1,.2],
                             theta=[-.01,0.,.03], approved=1, error=[0,0,1]))
    tab = report.shift_null(rows)
    assert tab.strict_sum.tolist()==[0,0,1]
    assert tab.null_sum.tolist()==[0,1,1]
    with pytest.raises(ValueError,match="strict shift"):
        report.shift_null(rows.assign(error=1))


def test_report_oracle_scope():
    main = fixture_rows()[0]
    synth = main.dataset.eq("synthetic")
    rows = main.assign(gated_selected=0,gated_error=0,gated_W=main.reference_test,
                       oracle_endpoint=np.where(synth,.7,np.nan),oracle_worst=np.where(synth,.8,np.nan))
    assert len(report.reference_table(rows))==4
    with pytest.raises(ValueError,match="population references"):
        report.reference_table(rows.assign(oracle_endpoint=.4))
