"""Fixed matched records only. No model fitting or sampling."""
from itertools import product
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_tables as tables


def records():
    """Three strata, two splits each. One split changes deployment at 4,000."""
    rows = []
    for noise, rep, c, n, arm, prefix in product(tables.report.EXTENDED, range(2),
                                               tables.CAPS, tables.BUDGETS, tables.ARMS,
                                               ("Vanilla-", "")):
        hit = n == 8000 or (n == 4000 and not prefix and noise == "t3" and rep == 0)
        risk = (1 if prefix else 2) if hit else 3
        rows.append(dict(block="matched", dataset="synthetic", noise=noise, rep=rep,
                         d=20, cap=c, n=n, method=prefix + arm, approved=100*hit,
                         valid=100*hit, W=risk, reference_test=3, population_W=risk,
                         recovery=50*(3-risk), labels=1000 if hit else n))
    return pd.DataFrame(rows)


@pytest.fixture
def analysis():
    rows = records().sort_values(["method", "rep"], ascending=[True, False])
    effects, _ = tables.report.paired_effects(rows)
    return (tables.report.aggregate(rows, tables.POOL_KEYS), tables.compact(effects),
            tables.decompose(rows))


def test_tables_from_equal_cap_pairs(analysis):
    tables.validate(*analysis, splits=6)
    pool, pairs, dec = analysis
    assert len(pairs) == 24
    mid = pairs.query("n == 4000 and cap == .5 and a == 'ONS-Raw' and b == 'Vanilla-ONS-Raw'").iloc[0]
    assert mid.only_a == 1 and mid.only_b == mid.both == 0
    # Within t3, the differences are 100 and 0. Its SE of 50 has weight 1/3.
    assert mid.approved == pytest.approx(100/6)
    assert mid.approved_se == pytest.approx(50/3)
    assert mid.W == pytest.approx(-1/6)
    assert mid.labels == -500
    effects = dec[dec.c.eq(.5)].set_index("n")
    assert effects.fewer_fallbacks.tolist() == pytest.approx([0, 1/6, 0])
    assert effects.fit_change.tolist() == [0, 0, -1]
    assert effects.test_gain.tolist() == pytest.approx([0, 1/6, -1])
    table = tables.render(pool, pairs)
    assert table.count(r"\pm") == 60
    assert r"$-0.16667\pm0.16667$" in table
    assert r"$1.00000\pm0.00000$" in table


def test_uncertain_counterfactual_and_unpaired_splits():
    rows = records()
    # Vanilla passes but no Cert-SFS proposal passes at any budget for this split.
    keep = ~((rows.rep == 1) & (rows.n == 8000) & ~rows.method.str.startswith("Vanilla-"))
    with pytest.raises(ValueError, match="unobserved"):
        tables.decompose(rows.assign(approved=rows.approved.where(keep, 0),
                                     W=rows.W.where(keep, rows.reference_test)))
    with pytest.raises(ValueError, match="unmatched"):
        tables.decompose(rows.drop(rows.index[0]))
    effects, _ = tables.report.paired_effects(rows)
    with pytest.raises(ValueError, match="paired caps"):
        tables.compact(effects.assign(cap_b=.6))


@pytest.mark.parametrize("table,field,offset", [(0, "approved_count", -1), (1, "only_a", 1),
                                                (1, "W_se", 99), (2, "fit_change", 1)])
def test_corrupt_summaries_fail(analysis, table, field, offset):
    frame = analysis[table]
    frame.loc[frame.index[0], field] += offset
    with pytest.raises(ValueError):
        tables.validate(*analysis, splits=6)


def test_no_write_below_inputs_or_over_existing_outputs(tmp_path):
    summary = tmp_path / "summaries"
    for target in (tmp_path, summary, summary / "nested"):
        with pytest.raises(ValueError, match="new output"):
            tables.build(summary, target)
    assert not summary.exists()
