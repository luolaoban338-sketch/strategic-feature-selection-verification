"""Paper table identities, units, order and rounding on small CSV fixtures."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_tables as tables


def test_standalone_tables(tmp_path):
    summaries, pairs, out = (tmp_path / d for d in ("summaries", "paired", "tables"))
    summaries.mkdir()
    pairs.mkdir()
    for n, suffix in ((2000, ""), (4000, "_4k")):
        datasets = [ds for ds, budget in tables.GROUPS if budget == n]
        fields = dict(error_mean=.013, error_sem=.001, valid_mean=n/100, valid_sem=.1,
                      paid_mean=100., paid_sem=0., W_mean=.23456, W_sem=.001,
                      recovery_mean=.05, recovery_sem=.03)
        pd.DataFrame([dict(dataset=ds, method=m, **fields)
                      for ds in datasets for m in tables.METHODS]).to_csv(
            summaries / f"table1{suffix}.csv", index=False)
        pd.DataFrame([dict(dataset=ds, account="ONS-Raw", method=m, **fields)
                      for ds in datasets for m in tables.RULES]).to_csv(
            summaries / f"table2{suffix}.csv", index=False)
    pd.DataFrame([dict(method=p+m, n=n, cap=c, approved_mean=0., approved_sem=0.)
                  for p in ("", "Vanilla-") for m in ("ONS-Raw", "EB-Raw", "Naive-E")
                  for n in tables.HORIZONS for c in tables.CAPS]).to_csv(
        summaries / "matched_pooled.csv", index=False)
    pd.DataFrame([dict(a="ONS-Raw", b="Vanilla-ONS-Raw", n=n, cap=c,
                       approved=0., approved_se=0., recovery=1.25, recovery_se=.02,
                       W=-.031, W_se=.002, labels=-7., labels_se=.4)
                  for n in tables.HORIZONS for c in tables.CAPS]).to_csv(
        pairs / "paired_effects.csv", index=False)
    tables.build(summaries, pairs, out)
    results = {int(p.stem[-1]): p.read_text("utf8") for p in out.glob("table*.tex")}
    assert {n: tex.count(r"\pm") for n, tex in results.items()} == {
        1: 90, 2: 48, 4: 36, 5: 24, 6: 140, 7: 140,
    }
    for tex in results.values():
        assert tex.startswith(r"\begin{tabular}") and tex.strip().endswith(r"\end{tabular}")
        assert r"\caption" not in tex
    assert r"Credit & 4,000 & Minimax & $1.3\pm0.1$ & $0.235\pm0.001$" in results[1]
    assert r"ACS & 4,000 & $1.3\pm0.1$ & $40.0\pm0.1$" in results[2]
    assert r"Vanilla & ONS & $0.0\pm0.0$" in results[4]
    assert r"0.95 & 2,000 & $0\pm0$ & $1.25\pm0.02$ & $-0.03100\pm0.00200$" in results[5]
    assert "HCC & Nominal" in results[6] and "ACS & Nominal" in results[7]
    assert "$40.0" not in results[7]
    with pytest.raises(FileExistsError):
        tables.build(summaries, pairs, out)


@pytest.mark.parametrize("x,se", [(float("nan"), .1), (.2, -.1), (.1, float("inf"))])
def test_invalid_cells_fail_before_tex(x, se):
    with pytest.raises(ValueError, match="invalid"):
        tables._cell({"W_mean": x, "W_sem": se}, "W")
