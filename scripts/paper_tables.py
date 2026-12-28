"""Rebuild the six comparison tables from audited Stage II.1 CSV exports."""
from math import isfinite

import pandas as pd

if __package__:
    from .summarize_stage2 import fmt
else:
    from summarize_stage2 import fmt


LABELS = {"synthetic": "Synthetic", "hcc": "HCC", "credit": "Credit", "acs": "ACS"}
METHODS = {
    "Nominal": "Nominal", "Minimax": "Minimax", "Student": "Student",
    "Triple": "Triple", "Huber": "Huber", "Endpoint": "Endpoints",
    "Vanilla-Historical": "Vanilla + hist.", "Vanilla-ONS-Raw": "Vanilla + ONS",
    "Historical": "Hist. clip", "Historical-Raw": "Hist. raw",
    "Naive-E": "Static", "ONS-Raw": "ONS", "EB-Raw": "EB", "CompositeRaw": "CompositeRaw",
}
RULES = {"fixed_sequence": "Sequence", "fallback": "Fallback", "holm": "Holm", "e_holm": "e-Holm"}
GROUPS = (("synthetic", 2000), ("hcc", 2000), ("credit", 2000), ("credit", 4000),
          ("acs", 2000), ("acs", 4000))
HORIZONS = (2000, 4000, 8000)
CAPS = (.5, .95)


def _load(path, *keys):
    frame = pd.read_csv(path, float_precision="round_trip")
    indexed = frame.set_index(list(keys))
    if not indexed.index.is_unique:
        raise ValueError(f"duplicate table keys in {path.name}")
    return indexed.sort_index()


def _cell(row, metric, digits=None, paired=False):
    x = float(row[metric if paired else metric + "_mean"])
    se = float(row[metric + ("_se" if paired else "_sem")])
    if not isfinite(x) or not isfinite(se) or se < 0:
        raise ValueError(f"invalid estimate or standard error for {metric}")
    if digits is None:
        return fmt(row, metric)
    if paired and x == se == 0:
        return r"$0\pm0$"
    return f"${x:.{digits}f}\\pm{se:.{digits}f}$"


def _count(row, field):
    value = float(row[field])
    if not value.is_integer() or value < 0:
        raise ValueError(f"invalid {field}")
    return int(value)


def _events(row):
    errors, total = _count(row, "error_count"), _count(row, "total_count")
    if not total or errors > total:
        raise ValueError("invalid error count or denominator")
    return errors, total


def _risk(row, dataset):
    # The synthetic average includes squared losses with infinite variance.
    if dataset != "synthetic":
        return _cell(row, "W")
    mean = float(row["W_mean"])
    if not isfinite(mean) or mean < 0:
        raise ValueError("invalid synthetic W")
    return f"${mean:.3f}$"


def _row(*values):
    return " & ".join(values) + r" \\"


def _tabular(columns, header, groups):
    lines = [r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule", *header]
    for group in groups:
        lines.extend([r"\midrule", *group])
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


def _comparison(data, groups, short=False):
    methods = ("Minimax", "Naive-E", "ONS-Raw", "Endpoint") if short else METHODS
    headers = ["Set", "$n$"] if short else ["Set"]
    header = _row(*headers, "Rule", "Err.", r"Test $W\downarrow$", r"Gain $\uparrow$", "Valid", "Paid")
    body = []
    for ds, n in groups:
        rows = []
        for i, method in enumerate(methods):
            record = data[n].loc[(ds, method), :]
            lead = [LABELS[ds] if not i else ""]
            if short:
                lead.append("" if i else f"{n:,}")
            errors, total = _events(record)
            rows.append(_row(*lead, METHODS[method], f"${errors}/{total}$", _risk(record, ds),
                             *(_cell(record, k) for k in ("recovery", "valid", "paid"))))
        body.append(rows)
    return _tabular("lrlrrrrr" if short else "llrrrrr", [header], body)


def _family(data):
    header = [
        _row("Set", "$n$", "Total", "Exposed", "Nulls",
             *(r"\multicolumn{2}{c}{" + name + "}" for name in RULES.values())),
        r"\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
        _row("", "", "", "", "", *(["Err.", "Valid"] * 4)),
    ]
    rows = []
    for ds, n in GROUPS:
        shared, cells = set(), []
        for rule in RULES:
            record = data[n].loc[(ds, "ONS-Raw", rule), :]
            errors, total = _events(record)
            exposed = _count(record, "exposed_count")
            nulls = _count(record, "null_count")
            heads = _count(record, "head_count")
            if not (max(errors, heads) <= exposed <= min(total, nulls)) or (nulls and not exposed):
                raise ValueError(f"invalid queue counts for {ds}, {n}, {rule}")
            shared.add((total, exposed, nulls, heads))
            cells.extend((f"${errors}$", _cell(record, "valid")))
        if len(shared) != 1:
            raise ValueError(f"inconsistent queue counts for {ds}, {n}")
        rows.append(_row(LABELS[ds], f"{n:,}", f"${total}$", f"${exposed}$", f"${nulls}$", *cells))
    return _tabular("lrrrrrrrrrrrr", header, [rows])


def _approvals(pool):
    header = [
        _row("", "", *(r"\multicolumn{2}{c}{" + f"{n:,}" + "}" for n in HORIZONS)),
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        _row("Selection", "Bet", *(["$c=.50$", "$c=.95$"] * 3)),
    ]
    groups = []
    for label, prefix in (("Vanilla", "Vanilla-"), ("Cert-SFS", "")):
        rows = []
        for method in ("ONS-Raw", "EB-Raw", "Naive-E"):
            cells = [_cell(pool.loc[(prefix + method, n, c), :], "approved", 1)
                     for n in HORIZONS for c in CAPS]
            rows.append(_row("" if rows else label, METHODS[method], *cells))
        groups.append(rows)
    return _tabular("llrrrrrr", header, groups)


def _paired(effects):
    header = [_row("Cap", "Budget", "Approval", "Gain", "Test $W$", "Labels used")]
    groups = []
    for c in CAPS:
        rows = []
        for n in HORIZONS:
            record = effects.loc[("ONS-Raw", "Vanilla-ONS-Raw", n, c), :]
            metrics = [("approved", 2), ("recovery", 2), ("W", 5), ("labels", 1)]
            cells = [_cell(record, k, digits, paired=True) for k, digits in metrics]
            rows.append(_row("" if rows else str(c), f"{n:,}", *cells))
        groups.append(rows)
    return _tabular("llrrrr", header, groups)


def build(summaries, pairs, out):
    """Export plain tabular environments to a new directory."""
    if any(out.resolve().is_relative_to(p.resolve()) for p in (summaries, pairs)):
        raise ValueError("keep generated tables outside input directories")
    base, families = {}, {}
    for budget, suffix in ((2000, ""), (4000, "_4k")):
        base[budget] = _load(summaries / f"table1{suffix}.csv", "dataset", "method")
        families[budget] = _load(summaries / f"table2{suffix}.csv", "dataset", "account", "method")
    pool = _load(summaries / "matched_pooled.csv", "method", "n", "cap")
    effects = _load(pairs / "paired_effects.csv", "a", "b", "n", "cap")
    tables = {
        1: _comparison(base, GROUPS, short=True),
        2: _family(families),
        4: _approvals(pool),
        5: _paired(effects),
        6: _comparison(base, GROUPS[:2]),
        7: _comparison(base, (("credit", 2000), ("acs", 2000))),
    }
    out.mkdir(parents=True, exist_ok=False)
    for number, text in tables.items():
        (out / f"table{number}.tex").write_text(text, encoding="utf8")
