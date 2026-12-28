"""Paper table identities, units, order and rounding on small CSV fixtures."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_tables as tables


@pytest.fixture
def table_inputs(tmp_path):
    summaries, pairs, out = (tmp_path / d for d in ("summaries", "paired", "tables"))
    summaries.mkdir()
    pairs.mkdir()
    for n, suffix in ((2000, ""), (4000, "_4k")):
        datasets = [ds for ds, budget in tables.GROUPS if budget == n]
        fields = dict(valid_mean=n/100, valid_sem=.1, paid_mean=100., paid_sem=0.,
                      recovery_mean=.05, recovery_sem=.03)
        sizes = {"synthetic": 3456, "hcc": 192, "credit": 192, "acs": 192}
        exposure = {"synthetic": (5, 6, 0), "hcc": (16, 25, 2),
                    "credit": (1, 1, 0), "acs": (0, 0, 0)}
        pd.DataFrame([dict(dataset=ds, method=m, total_count=sizes[ds],
                           error_count=12 if (ds, m) == ("hcc", "Minimax") else 0,
                           W_mean=.45678 if m == "Endpoint" else .23456,
                           W_sem=None if ds == "synthetic" else .001, **fields)
                      for ds in datasets for m in tables.METHODS]).to_csv(
            summaries / f"table1{suffix}.csv", index=False)
        pd.DataFrame([dict(dataset=ds, account="ONS-Raw", method=m, total_count=sizes[ds],
                           error_count=int((ds, m) == ("hcc", "fallback")),
                           exposed_count=exposure[ds][0], null_count=exposure[ds][1],
                           head_count=exposure[ds][2], **fields)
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
    return summaries, pairs, out


def test_standalone_tables(table_inputs):
    summaries, pairs, out = table_inputs
    tables.build(summaries, pairs, out)
    results = {int(p.stem[-1]): p.read_text("utf8") for p in out.glob("table*.tex")}
    assert {n: tex.count(r"\pm") for n, tex in results.items()} == {
        1: 92, 2: 24, 4: 36, 5: 24, 6: 98, 7: 112,
    }
    for tex in results.values():
        assert tex.startswith(r"\begin{tabular}") and tex.strip().endswith(r"\end{tabular}")
        assert r"\caption" not in tex
    rules = [line.split(" & ")[2] for line in results[1].splitlines() if " & " in line]
    assert rules == ["Rule"] + ["Minimax", "Static", "ONS", "Endpoints"] * 6
    assert r"Synthetic & 2,000 & Minimax & $0/3456$ & $0.235$" in results[1]
    assert r"Endpoints & $0/3456$ & $0.457$" in results[1]
    assert r"HCC & 2,000 & Minimax & $12/192$ & $0.235\pm0.001$" in results[1]
    assert results[1].count(r"Endpoints & $0/192$ & $0.457\pm0.001$") == 5
    assert r"Set & $n$ & Total & Exposed & Nulls" in results[2]
    assert r"Synthetic & 2,000 & $3456$ & $5$ & $6$ & $0$ & $20.0\pm0.1$" in results[2]
    assert r"HCC & 2,000 & $192$ & $16$ & $25$ & $0$ & $20.0\pm0.1$ & $1$" in results[2]
    assert r"ACS & 4,000 & $192$ & $0$ & $0$ & $0$ & $40.0\pm0.1$" in results[2]
    assert r"Vanilla & ONS & $0.0\pm0.0$" in results[4]
    assert r"0.95 & 2,000 & $0\pm0$ & $1.25\pm0.02$ & $-0.03100\pm0.00200$" in results[5]
    assert r"Synthetic & Nominal & $0/3456$ & $0.235$" in results[6]
    assert r"Minimax & $12/192$ & $0.235\pm0.001$" in results[6]
    assert r"ACS & Nominal & $0/192$ & $0.235\pm0.001$" in results[7]
    assert "$40.0" not in results[7]
    with pytest.raises(FileExistsError):
        tables.build(summaries, pairs, out)


@pytest.mark.parametrize("x,se", [(float("nan"), .1), (.2, -.1), (.1, float("inf"))])
def test_invalid_cells_fail_before_tex(x, se):
    with pytest.raises(ValueError, match="invalid"):
        tables._cell({"W_mean": x, "W_sem": se}, "W")


@pytest.mark.parametrize("errors,total", [(-1, 10), (.5, 10), (0, 0), (11, 10), (0, float("nan"))])
def test_invalid_event_counts(errors, total):
    with pytest.raises(ValueError, match="invalid"):
        tables._events({"error_count": errors, "total_count": total})


@pytest.mark.parametrize("field,value", [
    ("total_count", 193), ("head_count", 3), ("null_count", 7),
    ("exposed_count", 26), ("error_count", 17),
])
def test_shared_queue_counts_fail_before_export(table_inputs, field, value):
    summaries, pairs, out = table_inputs
    path = summaries / "table2.csv"
    frame = pd.read_csv(path)
    frame.loc[(frame.dataset == "hcc") & (frame.method == "holm"), field] = value
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="queue counts"):
        tables.build(summaries, pairs, out)
    assert not out.exists()
