"""Reporting corrections for a fresh Stage II.1 paper build, using saved splits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import summarize_stage2 as report
else:
    import summarize_stage2 as report


SPLIT = report.SPLIT
HEAVY = {"t2.2", "t3", "Pareto"}


def _roster(main, plan):
    splits = main[SPLIT].drop_duplicates()
    public = splits[splits.dataset.ne("synthetic")]
    synth = splits[splits.dataset.eq("synthetic")]
    if (len(splits) != plan["jobs"] or splits.isna().any().any()
            or not splits.rep.isin(range(plan["reps"])).all()
            or not splits.groupby(SPLIT[:-1]).size().eq(plan["reps"]).all()
            or set(public.dataset) != set(plan["data"]) or not public.noise.eq("observed").all()
            or not public.groupby("dataset").d.nunique().eq(1).all()
            or set(synth.noise) != set(plan["noise"])
            or not synth.groupby("d").noise.nunique().eq(len(plan["noise"])).all()):
        raise ValueError("incomplete or unexpected split strata")
    return splits


def _check_outcomes(rows, eps, *, family=False):
    synth = rows.dataset.eq("synthetic")
    approved = rows.approved.eq(100)
    risk = rows.population_W.where(synth, rows.W)
    unsafe = risk.ge((1 + eps) * rows.reference)
    if (not np.isfinite(rows[["W", "reference", "reference_test", "best"]]).all().all()
            or not rows.population_W.notna().eq(synth).all() or not np.isfinite(risk).all()
            or not rows.approved.isin([0, 100]).all()
            or not rows.valid.eq(100 * (approved & ~unsafe)).all()
            or not rows.W[~approved].eq(rows.reference_test[~approved]).all()
            or not rows.W[approved].eq(rows.candidate_W[approved]).all()
            or not rows.error.isin([0, 1]).all()
            or (not family and not rows.error.eq(approved & unsafe).all())):
        raise ValueError("invalid risk or approval outcome")
    gap = rows.reference_test - rows.best
    gain = 100 * (rows.reference_test - rows.W) / gap.where(gap.gt(1e-10))
    if not np.allclose(rows.recovery, gain, rtol=1e-12, atol=1e-12, equal_nan=True):
        raise ValueError("incorrect gain or gain denominator")


def _exposure(main, family, plan):
    # The frozen check reconciles every stream, ordered queue and null set,
    # and verifies that an error means a rejection intersects that null set.
    report.check_family(main, family, plan["native_cap"])
    head = main[main.method.eq("ONS-Raw")].set_index(SPLIT)
    nulls = family.drop_duplicates(SPLIT).set_index(SPLIT).null_indices.reindex(head.index)
    nulls = nulls.map(json.loads)
    unsafe = nulls.map(lambda indices: 0 in indices)
    empty = head.queue.eq(0)
    if (not head.queue.isin(range(5)).all() or not head.safe.isna().eq(empty).all()
            or not head.safe[~empty].eq((~unsafe)[~empty]).all()):
        raise ValueError("null indices disagree with first proposal safety")
    sequence = family[family.method.eq("fixed_sequence")].set_index(SPLIT + ["account"])
    primary = main.set_index(SPLIT + ["method"]).approved
    if not np.array_equal(sequence.approved, primary.reindex(sequence.index)):
        raise ValueError("sequence and first proposal decisions disagree")
    # Each split contributes once, regardless of the number of accounts or procedures.
    counts = nulls.map(len)
    return pd.DataFrame(dict(exposed_count=counts.gt(0), null_count=counts,
                             head_count=unsafe)).groupby(level="dataset").sum()


def _table(path, rows, exposure=None):
    keys = ["dataset", "method"] if exposure is None else ["account", "dataset", "method"]
    saved = pd.read_csv(path, float_precision="round_trip").set_index(keys).sort_index()
    expected = report.aggregate(rows, keys).set_index(keys).sort_index()
    if (not saved.index.equals(expected.index) or not saved.columns.equals(expected.columns)
            or not np.allclose(saved, expected, rtol=1e-12, atol=1e-12, equal_nan=True)):
        raise ValueError(f"summary disagrees with saved splits in {path.name}")
    groups = rows.groupby(keys)
    # The source aggregate uses *_count for non-missing observations, including
    # error_count. Preserve that denominator before giving events their own count.
    saved.rename(columns={"error_count": "total_count"}, inplace=True)
    saved["error_count"] = groups.error.sum().astype(int)
    if (not saved.total_count.eq(groups.size()).all()
            or not np.allclose(saved.error_mean, saved.error_count / saved.total_count,
                               rtol=1e-12, atol=1e-12)):
        raise ValueError("inconsistent error rates or denominators")
    if exposure is None:
        saved["W_q25"] = groups.W.quantile(.25)
        saved["W_q75"] = groups.W.quantile(.75)
        saved["gain_median"] = groups.recovery.median()
        saved["gain_count"] = groups.recovery.count()
        saved["population_W_mean"] = groups.population_W.mean()
    else:
        saved = saved.join(exposure, on="dataset")
        if not saved.error_count.le(saved.exposed_count).all():
            raise ValueError("family errors exceed exposed queues")
        # Descriptive sensitivity among exposed queues, undefined without exposure.
        saved["conditional_error"] = saved.error_count / saved.exposed_count.where(saved.exposed_count.gt(0))
    return saved.reset_index()


def _omit_absolute_se(frame):
    """Suppress absolute test-loss SEs in heavy-tailed strata and their mixtures."""
    mask = pd.Series(True, index=frame.index)
    if "dataset" in frame:
        mask &= frame.dataset.eq("synthetic")
    if "noise" in frame:
        mask &= frame.noise.isin(HEAVY)
    columns = ["W_sem", "reference_test_sem", "best_sem", "gated_W_sem"]
    frame.loc[mask, frame.columns.intersection(columns)] = np.nan


def enrich(run: Path, summaries: Path):
    """Run inside paper_report's temporary report, after verifying paired summaries."""
    root = summaries.parent.resolve()
    if (summaries.resolve() != root / "summaries" or root.is_relative_to(run.resolve())
            or any((root / p).exists() for p in ("tables", "figures"))
            or any((p / name).exists() for p in (summaries, root, *root.parents)
                   for name in ("receipt.json", "protocol.json", "trials.csv", "paired.csv"))):
        raise ValueError("use a fresh paper report outside archived runs")
    counts, plan = report.check(run)
    trials = pd.read_csv(run / "trials.csv", low_memory=False, float_precision="round_trip")
    if len(trials) != counts["trials"] or plan["public_budgets"] != [2000, 4000]:
        raise ValueError("unexpected trial count or budgets")
    splits = _roster(trials[trials.block.eq("main")], plan)
    updates = {}
    for suffix, n in (("", 2000), ("_4k", 4000)):
        main = trials[trials.block.eq("main" + suffix)]
        family = trials[trials.block.eq("family" + suffix)]
        roster = splits[splits.dataset.isin(plan["public_4k"])] if suffix else splits
        report._require_grid(main, SPLIT, roster, report.MAIN)
        if (not main.n.eq(n).all() or main.stream_id.isna().any()
                or main.groupby(SPLIT).stream_id.nunique().ne(1).any()
                or main.stream_id.nunique() != len(roster)):
            raise ValueError("inconsistent verification budget or stream")
        _check_outcomes(main, plan["eps"])
        _check_outcomes(family, plan["eps"], family=True)
        exposure = _exposure(main, family, plan)
        one, two = (summaries / f"table{i}{suffix}.csv" for i in (1, 2))
        updates[one] = _table(one, main)
        updates[two] = _table(two, family, exposure)

    # These exports contain absolute test risks. Paired differences cancel
    # the common Y^2 term. The separate scaling study uses Gaussian noise.
    for name in ("budget", "fair", "fair_pooled", "matched", "matched_pooled",
                 "power", "reference_diagnostics", "resolution", "strata"):
        path = summaries / (name + ".csv")
        updates[path] = pd.read_csv(path, float_precision="round_trip")
    pool = root / "paired" / "matched_pooled.csv"
    updates[pool] = pd.read_csv(pool, float_precision="round_trip")
    for path, frame in updates.items():
        if path.resolve() != root / path.parent.name / path.name or path.stat().st_nlink != 1:
            raise ValueError(f"unsafe paper statistics target {path.name}")
        _omit_absolute_se(frame)
    for path, frame in updates.items():
        frame.to_csv(path, index=False)
