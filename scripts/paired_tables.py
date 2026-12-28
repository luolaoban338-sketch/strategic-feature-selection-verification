"""Build the matched-cap tables from existing Stage II records.

With --run, recompute paired contrasts and the deployment decomposition and
compare with the supplied summaries. Without --run, validate and format saved
aggregates. This second mode cannot independently recover paired SEs.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import summarize_stage2 as report
else:
    import summarize_stage2 as report


BUDGETS = (2000, 4000, 8000)
CAPS = report.CAPS
ARMS = ("ONS-Raw", "EB-Raw", "Naive-E")
COMPARISONS = (("ONS-Raw", "Vanilla-ONS-Raw"), ("Naive-E", "Vanilla-Naive-E"),
               ("ONS-Raw", "Naive-E"), ("EB-Raw", "Naive-E"))
METRICS = ("approved", "recovery", "W", "labels")
COUNTS = ["only_a", "only_b", "both"]
PAIR_KEYS = ["cap", "n", "a", "b"]
POOL_KEYS = ["method", "n", "cap"]
FILES = ("matched_pooled.csv", "paired_effects.csv", "deployment_decomposition.csv")
SCHEMA = (
    (POOL_KEYS, [f+s for f in (*METRICS, "population_W") for s in ("_count", "_mean", "_sem")]),
    (PAIR_KEYS, COUNTS + [f+s for f in METRICS for s in ("", "_se")]),
    (["n", "c"], ["cert_approval", "vanilla_approval", "cert_W", "vanilla_W",
                  "fewer_fallbacks", "fit_change", "test_gain", "population_gain"]),
)


def _same(x, y, message):
    if not np.allclose(x, y, rtol=1e-12, atol=1e-10):
        raise ValueError(message)


def compact(effects):
    """Normalize either the full public contrasts or the original compact file."""
    if "block" in effects:
        take = effects.block.eq("matched") & effects.dataset.eq("synthetic")
        take &= pd.MultiIndex.from_frame(effects[["a", "b"]]).isin(COMPARISONS)
        effects = effects.loc[take]
        if not effects.cap_a.eq(effects.cap_b).all():
            raise ValueError("paired caps differ")
        rename = {"cap_a": "cap"}
        for f in METRICS:
            rename[f + "_mean"] = f
            rename[f + "_sem"] = f + "_se"
        effects = effects.rename(columns=rename)
    return effects[PAIR_KEYS + SCHEMA[1][1]].copy()


def decompose(matched):
    """Vanilla minus Cert-SFS, preserving the sign of the archived gain columns.

    Each budget has its own Cert-SFS proposal. Its recorded candidate_W is the
    test risk before approval, or the incumbent risk for an empty queue. Older
    runs used a single proposal per split, recoverable from any approval.
    """
    split = report.SPLIT
    cert_rows = matched[~matched.method.str.startswith("Vanilla-")]
    key = split + (["n"] if "candidate_W" in matched else [])
    if ("candidate_id" in cert_rows
            and cert_rows.groupby(key).candidate_id.nunique(dropna=False).gt(1).any()):
        raise ValueError("different Cert-SFS candidates require budget-specific candidate_W")
    if "candidate_W" in matched:
        approved = cert_rows.approved.eq(100)
        if (not np.isfinite(cert_rows.candidate_W).all()
                or cert_rows.groupby(key).candidate_W.nunique().gt(1).any()
                or not cert_rows.W[approved].eq(cert_rows.candidate_W[approved]).all()):
            raise ValueError("inconsistent Cert-SFS candidate_W at a fixed budget")
    else:
        risks = cert_rows[cert_rows.approved.eq(100)].groupby(split).W
        if risks.nunique().gt(1).any():
            raise ValueError("inconsistent Cert-SFS risk on a split")
        observed = risks.first()
    results = []
    for (n, c), frame in matched.groupby(["n", "cap"]):
        a, b = [frame[frame.method.eq(m)].set_index(split).sort_index() for m in COMPARISONS[0]]
        if not a.index.is_unique or not a.index.equals(b.index):
            raise ValueError("unmatched ONS split identifiers")
        _same(a.reference_test, b.reference_test, "different incumbents")
        cert = a.candidate_W if "candidate_W" in matched else observed.reindex(a.index)
        if (cert.isna() & (a.approved.gt(0) | b.approved.gt(0))).any():
            raise ValueError("unobserved Cert-SFS risk needed for decomposition")
        # Where both fall back, the coefficient of the unknown risk is zero.
        cert = cert.fillna(a.reference_test)
        first = (a.approved - b.approved) / 100 * (a.reference_test - cert)
        second = b.approved / 100 * (b.W - cert)
        _same(first + second, b.W - a.W, "incorrect deployment decomposition")
        results.append(dict(n=n, c=c, cert_approval=a.approved.mean(),
                            vanilla_approval=b.approved.mean(), cert_W=a.W.mean(),
                            vanilla_W=b.W.mean(), fewer_fallbacks=first.mean(),
                            fit_change=second.mean(), test_gain=(b.W - a.W).mean(),
                            population_gain=(b.population_W - a.population_W).mean()))
    return pd.DataFrame(results)


def public_budgets(trials):
    """Within-split ONS contrasts, 4000 minus 2000, with a common test set.

    In recovery units, value the change in approval at the longer-budget fit,
    then value the change of fit on the splits that passed at the short budget.
    """
    selected = trials[trials.method.eq("ONS-Raw") & trials.dataset.isin(["credit", "acs"])
                      & trials.block.isin(["main", "main_4k"])]
    results = []
    for ds, rows in selected.groupby("dataset"):
        x, y = [rows[rows.block.eq(block)].set_index(report.SPLIT).sort_index()
                for block in ("main", "main_4k")]
        if (len(x) < 2 or not x.index.is_unique or not x.index.equals(y.index)
                or not x.n.eq(2000).all() or not y.n.eq(4000).all()):
            raise ValueError("unmatched public budgets")
        for k in ("reference_test", "best"):
            _same(x[k], y[k], "public test set mismatch")
        gap = x.reference_test - x.best
        ok = gap.gt(1e-10)
        for t in (x, y):
            if not t.approved.isin([0, 100]).all() or not t.recovery.notna().equals(ok):
                raise ValueError("invalid public decisions or gain denominators")
            _same(t.W, np.where(t.approved.eq(100), t.candidate_W, t.reference_test),
                  "invalid deployed risk")
        decision = (y.approved - x.approved) * (y.reference_test - y.candidate_W)
        fit = x.approved * (x.candidate_W - y.candidate_W)
        gain = (y.recovery - x.recovery)[ok]
        terms = {"decisions": decision[ok] / gap[ok], "fits": fit[ok] / gap[ok]}
        _same(gain, terms["decisions"] + terms["fits"], "public gap decomposition")
        row = dict(dataset=ds, splits=len(x), eligible=int(ok.sum()))
        for key, changes in dict(valid=y.valid-x.valid, W=y.W-x.W, recovery=gain, **terms).items():
            row[key] = changes.mean()
            row[key + "_se"] = changes.sem()
        results.append(row)
    return pd.DataFrame(results)


def selection_counts(trials, matched, plan):
    """Count affordable proposals and identical models on the extended splits."""
    rows = matched[matched.cap.eq(plan["native_cap"])]
    key = report.SPLIT + ["n"]
    left, right = [rows[rows.method.eq(m)].set_index(key).sort_index() for m in COMPARISONS[0]]
    power = trials[trials.block.eq("power") & trials.method.eq("ONS-Raw")
                   & trials.n.isin(BUDGETS)].set_index(key).sort_index()
    if (not left.index.is_unique or not left.index.equals(right.index)
            or not left.index.equals(power.index)
            or not left.candidate_id.fillna("").equals(power.candidate_id.fillna(""))):
        raise ValueError("unmatched budget-specific proposals")
    present = power.candidate_id.notna()
    if (not np.isfinite(power.n_eff[present]).all() or power.n_eff[present].le(0).any()
            or power.n_eff[~present].notna().any()):
        raise ValueError("invalid budget estimate")
    cutoff = power.index.get_level_values("n") * plan["kappa"]
    same = present & left.candidate_id.eq(right.candidate_id)
    return pd.DataFrame({"splits": 1, "within": present & power.n_eff.le(cutoff),
                         "same": same}).groupby(level="n").sum().reset_index()


def recompute(run, diagnostics=None):
    """Verify archived bytes and comparator identities before joining by split."""
    counts, plan = report.check(run)
    read = dict(low_memory=False, float_precision="round_trip" if "fair" in counts else None)
    trials = pd.read_csv(run / "trials.csv", **read)
    pair = pd.read_csv(run / "paired.csv", **read)
    fair = pd.read_csv(run / "fair.csv", **read) if "fair" in counts else None
    if (len(trials) != counts["trials"] or len(pair) != counts["paired"]
            or (fair is not None and len(fair) != counts["fair"])):
        raise ValueError("split counts disagree with receipt")
    matched = pair[pair.block.eq("matched")]
    report.checked_accounts(trials[trials.block.eq("main")], trials[trials.block.eq("power")],
                            matched, plan, fair, trials[trials.block.eq("main_4k")])
    if not np.isfinite(matched[list(METRICS)]).all().all():
        raise ValueError("incomplete paired outcomes")
    if diagnostics is not None and "native_cap" in plan:
        diagnostics["public_budget.csv"] = public_budgets(trials)
        diagnostics["selection_counts.csv"] = selection_counts(trials, matched, plan)
    # Difference within split and pool the stratum SEs with equal weights.
    effects, _ = report.paired_effects(matched)
    return report.aggregate(matched, POOL_KEYS), compact(effects), decompose(matched)


def validate(pool, pairs, dec, splits=576):
    """Check complete grids, units, directions and the split-count identities."""
    grids = (
        {(p+m, n, c) for p, m, n, c in product(report.PREFIXES, ARMS, BUDGETS, CAPS)},
        {(c, n, a, b) for c, n, (a, b) in product(CAPS, BUDGETS, COMPARISONS)},
        set(product(BUDGETS, CAPS)),
    )
    for data, (keys, values), grid in zip((pool, pairs, dec), SCHEMA, grids):
        if len(data) != len(grid) or set(data[keys].itertuples(index=False, name=None)) != grid:
            raise ValueError(f"missing, duplicate or unexpected rows for {keys}")
        if not np.isfinite(data[values]).all().all():
            raise ValueError(f"nonfinite statistic for {keys}")
        for f in values:
            if f.endswith(("_se", "_sem")) and data[f].lt(0).any():
                raise ValueError(f"negative standard error for {f}")
            if f.endswith("_count") and data[f].ne(splits).any():
                raise ValueError("unexpected split count")
    if ((pairs[COUNTS] < 0).any().any() or (pairs[COUNTS] % 1 != 0).any().any()
            or pairs[COUNTS].sum(axis=1).gt(splits).any()):
        raise ValueError("invalid paired approval counts")
    data = pool.set_index(POOL_KEYS)
    for row in pairs.itertuples():
        a, b = [data.loc[(m, row.n, row.cap), :] for m in (row.a, row.b)]
        _same([a.approved_mean, b.approved_mean],
              [(k + row.both) * 100 / splits for k in (row.only_a, row.only_b)],
              "paired approval counts disagree with marginal rates")
        for f in METRICS:
            _same(a[f + "_mean"] - b[f + "_mean"], getattr(row, f), f"incorrect contrast for {f}")
            # A common set of paired splits implies these triangle bounds even
            # when only the marginal and paired SEs survive in the archive.
            left, right = a[f + "_sem"], b[f + "_sem"]
            if not abs(left - right) - 1e-10 <= getattr(row, f + "_se") <= left + right + 1e-10:
                raise ValueError(f"impossible paired standard error for {f}")
    for row in dec.itertuples():
        a, b = [data.loc[(m, row.n, row.c), :] for m in COMPARISONS[0]]
        _same([row.cert_approval, row.vanilla_approval, row.cert_W, row.vanilla_W,
               row.test_gain, row.population_gain, row.fewer_fallbacks + row.fit_change],
              [a.approved_mean, b.approved_mean, a.W_mean, b.W_mean, b.W_mean - a.W_mean,
               b.population_W_mean - a.population_W_mean, row.test_gain],
              "inconsistent deployment decomposition")


def render(pool, pairs):
    """Return two plain tabular fragments with no captions or manuscript text."""
    def cell(x, se, digits):
        return "$" + f"{x:.{digits}f}" + r"\pm" + f"{se:.{digits}f}$"

    def tabular(headers, rows):
        spec = "ll" + "r" * (len(headers) - 2)
        lines = [r"\begin{tabular}{" + spec + "}", " & ".join(headers) + r" \\", r"\hline"]
        lines.extend(" & ".join(row) + r" \\" for row in rows)
        return "\n".join(lines + [r"\end{tabular}", ""])

    arms = pool.set_index(POOL_KEYS)
    estimates = pairs.set_index(PAIR_KEYS)
    grid = list(product(BUDGETS, CAPS))
    approval = []
    for selector, prefix in (("Vanilla", "Vanilla-"), ("Cert-SFS", "")):
        for m, name in zip(ARMS, ("ONS", "EB", "Static")):
            rows = [arms.loc[(prefix + m, n, c), :] for n, c in grid]
            approval.append([selector, name] + [cell(r.approved_mean, r.approved_sem, 1) for r in rows])
    effects = []
    for c, n in product(CAPS, BUDGETS):
        row = estimates.loc[(c, n, *COMPARISONS[0]), :]
        values = [str(c), f"{n:,}"]
        for f, digits in zip(METRICS, (2, 2, 5, 1)):
            x, se = row[f], row[f + "_se"]
            values.append(cell(x, se, digits if x or se else 0))
        effects.append(values)
    return (tabular(["Selector", "Bet"] + [f"{n:,} / {c:.2f}" for n, c in grid], approval)
            + "\n" + tabular(["Cap", "Budget", "Approval", "Gain", "Test $W$", "Labels"], effects))


def build(summaries, out, run=None):
    dest = out.resolve()
    inputs = [summaries] + ([run] if run else [])
    if (out.exists() or out.is_symlink() or any(dest.is_relative_to(p.resolve()) for p in inputs)
            or any((parent / name).exists() for parent in dest.parents
                   for name in ("receipt.json", "protocol.json", "trials.csv", "paired.csv"))):
        raise ValueError("choose a new output directory outside input directories and archived runs")
    diagnostics = {}
    results = recompute(run, diagnostics) if run else None
    saved = []
    for i, (name, (keys, fields)) in enumerate(zip(FILES, SCHEMA)):
        path = summaries / name
        if not path.exists() and results is not None and i:
            continue
        if not path.is_file():
            raise ValueError(f"missing {name} in summaries, use --run for split-level reconstruction")
        tab = pd.read_csv(path, float_precision="round_trip")
        saved.append(compact(tab) if i == 1 else tab)
        if results is not None:
            x, y = [t.set_index(keys).sort_index()[fields] for t in (saved[-1], results[i])]
            if not x.index.equals(y.index):
                raise ValueError(f"split and summary keys disagree in {name}")
            _same(x, y, f"split and summary values disagree in {name}")
    pool, pairs, dec = results or saved
    validate(pool, pairs, dec)
    tex = render(pool, pairs)
    out.mkdir(parents=True)
    for tab, name in zip((pool, pairs, dec), FILES):
        tab.to_csv(out / name, index=False)
    for name, tab in diagnostics.items():
        tab.to_csv(out / name, index=False)
    (out / "caps.tex").write_text(tex, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    build(args.summaries, args.out, args.run)
    print("Recomputed split contrasts." if args.run else "Validated saved aggregates only.")
    print("Saved paired tables and risk decomposition in", args.out)
