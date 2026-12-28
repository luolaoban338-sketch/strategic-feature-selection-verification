"""Deterministic recorded outcomes for the Stage II.1 paper postprocessor."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_statistics as stats


def _rows():
    for dataset, n in (("synthetic", 2000), ("credit", 2000), ("credit", 4000)):
        synth = dataset == "synthetic"
        suffix = "" if n == 2000 else "_4k"
        for rep in range(3):
            nulls = ([1, 2], [0], [])[rep] if synth else []
            w = (.5, 1., .75)[rep]
            best = 1. if not synth and rep == 1 else .5
            base = dict(dataset=dataset, d=20, noise="t3" if synth else "observed", rep=rep,
                        n=n, stream_id=f"{dataset}-{n}-{rep}", cap=.95, queue=3,
                        reference=1., reference_test=1., best=best, W=w, candidate_W=w,
                        population_W=(.375, 1., .5)[rep] if synth else np.nan,
                        recovery=200 * (1 - w) if best < 1 else np.nan,
                        approved=100 * (rep != 1), valid=100 * (rep != 1),
                        labels=n if rep == 1 else 1, error=0)
            for method in stats.report.MAIN:
                row = dict(base, method=method, block="main" + suffix,
                           safe=int(0 not in nulls), candidate_id="a")
                if synth and rep == 1 and method == "Minimax":
                    row.update(W=1.01, candidate_W=1.01, population_W=1.01,
                               recovery=-2., approved=100, error=1)
                yield row
            for account in ("ONS-Raw", "EB-Raw", "Historical", "CompositeRaw"):
                for proc in stats.report.PROCS:
                    # Two false rejections, one family error, a safe deployment.
                    bad = synth and rep == 0 and proc == "fallback"
                    taken = [0, 1, 2] if bad else ([0] if rep != 1 else [])
                    yield dict(base, block="family" + suffix, account=account, method=proc,
                               queue_ids=json.dumps(["a", "b", "c"]), null_indices=json.dumps(nulls),
                               rejected_indices=json.dumps(taken), candidate_id="a" if taken else None,
                               error=int(bad))


@pytest.fixture
def build(tmp_path):
    run, summaries, paired = (tmp_path / name for name in ("run", "summaries", "paired"))
    for folder in (run, summaries, paired):
        folder.mkdir()
    plan = dict(data={"credit": ""}, verification=2000, native_cap=.95, eps=.01,
                public_budgets=[2000, 4000], public_4k=["credit"], reps=3, jobs=6, noise=["t3"])
    (run / "protocol.json").write_text(json.dumps(plan), encoding="utf8")
    trials = pd.DataFrame(_rows())
    trials.to_csv(run / "trials.csv", index=False)
    counts = dict.fromkeys(stats.report.FILES, 0)
    counts["trials"] = len(trials)
    for key in counts.keys() - {"trials"}:
        (run / (key + ".csv")).write_bytes(b"")
    sums = {p.name: sha256(p.read_bytes()).hexdigest() for p in run.iterdir()}
    (run / "receipt.json").write_text(json.dumps(dict(rows=counts, sha256=sums)), encoding="utf8")
    for suffix in ("", "_4k"):
        for number, block in ((1, "main"), (2, "family")):
            keys = (["account"] if number == 2 else []) + ["dataset", "method"]
            frame = trials[trials.block.eq(block + suffix)]
            stats.report.aggregate(frame, keys).to_csv(summaries / f"table{number}{suffix}.csv", index=False)
    for name in ("budget", "fair", "matched", "power", "reference_diagnostics", "strata"):
        (summaries / f"{name}.csv").write_text(
            "noise,W_sem,gated_W_sem\nt3,1.1,1.2\nGaussian,2.1,2.2\n", encoding="utf8")
    for folder in (summaries, paired):
        (folder / "matched_pooled.csv").write_text("W_sem\n1.1\n", encoding="utf8")
    for name in ("fair_pooled", "resolution", "paired_effects", "scaling"):
        (summaries / f"{name}.csv").write_text("W_sem\n1.1\n", encoding="utf8")
    return run, summaries


def test_counts_quantiles_and_matched_denominators(build):
    run, summaries = build
    stats.enrich(run, summaries)

    def load(name):
        return pd.read_csv(summaries / f"{name}.csv")

    table = load("table1").set_index(["dataset", "method"])
    minimax = table.loc["synthetic", "Minimax"]
    ons = table.loc["synthetic", "ONS-Raw"]
    assert (minimax.error_count, minimax.total_count) == (1, 3)
    assert (ons.W_q25, ons.W_q75, ons.population_W_mean) == (.625, .875, .625)
    assert pd.isna(ons.W_sem) and pd.isna(ons.reference_test_sem)
    for suffix in ("", "_4k"):
        public = load("table1" + suffix).query("dataset == 'credit'").iloc[0]
        assert (public.gain_count, public.gain_median) == (2, 75.)
        assert np.isfinite(public.W_sem) and pd.isna(public.population_W_mean)
        families = load("table2" + suffix).query("dataset == 'credit'")
        assert families.exposed_count.eq(0).all() and families.conditional_error.isna().all()
    synth = load("table2").query("dataset == 'synthetic'")
    assert len(synth) == 16 and synth.total_count.eq(3).all() and synth.head_count.eq(1).all()
    assert synth.null_count.eq(3).all() and synth.exposed_count.eq(2).all()
    bad = synth[synth.method.eq("fallback")]
    assert bad.error_count.eq(1).all() and bad.conditional_error.eq(.5).all()
    assert synth[~synth.method.eq("fallback")].error_count.eq(0).all()
    assert pd.isna(load("strata").W_sem[0]) and load("strata").W_sem[1] == 2.1
    assert pd.isna(load("reference_diagnostics").gated_W_sem[0])
    assert pd.isna(load("../paired/matched_pooled").W_sem[0])
    assert load("paired_effects").W_sem[0] == load("scaling").W_sem[0] == 1.1


@pytest.mark.parametrize("field,value", [
    ("stream_id", "other"), ("queue_ids", '["a","c","b"]'), ("null_indices", "[1]"),
    ("error", 1), ("rejected_indices", "[0,1,1]"), ("account", "EB-Raw"),
])
def test_family_mismatch(field, value):
    rows = pd.DataFrame(_rows())
    family = rows[rows.block.eq("family")].copy()
    family.loc[family.index[0], field] = value
    with pytest.raises(ValueError, match="family|queue"):
        stats._exposure(rows[rows.block.eq("main")], family, {"native_cap": .95})


def test_corrupt_late_table_prevents_writing_any_summary(build):
    run, summaries = build
    late = summaries / "table2_4k.csv"
    data = pd.read_csv(late)
    data.loc[0, "error_mean"] = .2
    data.to_csv(late, index=False)
    before = {p: p.read_bytes() for p in summaries.iterdir()}
    with pytest.raises(ValueError, match="table2_4k"):
        stats.enrich(run, summaries)
    assert all(p.read_bytes() == blob for p, blob in before.items())


def test_refuse_run_and_finished_reports(tmp_path):
    run = tmp_path / "run"
    (tmp_path / "figures").mkdir()
    for path in (run / "summaries", tmp_path / "summaries"):
        with pytest.raises(ValueError, match="fresh"):
            stats.enrich(run, path)
