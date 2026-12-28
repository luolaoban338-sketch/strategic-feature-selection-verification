"""Deterministic paper checks. No unpublished PDF, source, TeX engine or split files needed."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_paper as paper
import paper_report as runner


def test_units_and_formatting():
    assert paper.cell({"error_mean": .013, "error_sem": .001}, "error") == ("1.3", "0.1")
    assert paper.cell({"W": -.021, "W_se": .003}, "W", 5, True) == ("-0.02100", "0.00300")
    assert paper.cell({"approved": 0, "approved_se": 0}, "approved", 2, True) == ("0", "0")
    assert paper.cell({"approved_mean": 0, "approved_sem": 0}, "approved", 1) == ("0.0", "0.0")


@pytest.mark.parametrize("value,se", [("nan", 0), (1, "inf"), (1, -.1)])
def test_reject_invalid_estimate(value, se):
    with pytest.raises(ValueError):
        paper.cell({"W_mean": value, "W_sem": se}, "W")


def test_table_alignment_even_when_rates_tie():
    header = "Rule Test W"
    rows = [("A", [("0", "0")]), ("B", [("0", "0")])]
    text = "\nTable 1. Example\nRule\nTest W\nA\n0 ± 0\nB\n0 ± 0\n"
    assert paper.check_block(text, 1, header, rows) == 4
    for change in [text.replace("A", "B"), text.replace("W", "V"),
                   text.replace("0 ±", "1 ±"), text.replace("± 0", "± 1"),
                   text.replace("0 ± 0", "0.0 ± 0"), text + "0 ± 0"]:
        with pytest.raises(ValueError):
            paper.check_block(change, 1, header, rows)


def test_pair_direction():
    row = dict(cert_W=3, vanilla_W=2, test_gain=-1, fewer_fallbacks=.25, fit_change=-1.25)
    assert paper.risk_terms(row, 1) == ["-0.25000", "+1.25000"]
    with pytest.raises(ValueError):
        paper.risk_terms(row, -1)
    with pytest.raises(ValueError):
        paper.risk_terms(dict(row, fit_change=1.25), 1)


def test_duplicate_identifier(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("method,n\nA,10\nA,10\n", encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        paper.index(path, "method", "n")


def test_boundary_events(tmp_path):
    path = tmp_path / "shift_null.csv"
    data = ("noise,v,theta,strict_sum,null_count,null_sum,approved_sum\n"
            "Lognormal,0.1,0,0,4096,75,75\nt2.2,0.1,0,0,4096,19,19\n")
    example = {7: "75 lognormal, 19 Student"}
    path.write_text(data, encoding="utf8")
    paper.check_boundary(example, tmp_path)
    path.write_text(data.replace("0,4096,75", "1,4096,75"), encoding="utf8")
    with pytest.raises(ValueError, match="Boundary"):
        paper.check_boundary(example, tmp_path)


def test_report_protects_inputs(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    (run / "receipt.json").write_text("{}", encoding="utf8")
    folder = tmp_path / "local"
    folder.mkdir()
    pdf = folder / "file.pdf"
    pdf.touch()
    for dest in (run, run / "csv", tmp_path, folder / "out"):
        with pytest.raises(ValueError, match="new output"):
            runner.build(run, dest, pdf)

    def fail(*args):
        raise ValueError("invalid receipt")

    monkeypatch.setattr(runner.summarize_stage2, "build", fail)
    with pytest.raises(ValueError, match="invalid receipt"):
        runner.build(run, tmp_path / "out")
    assert set(tmp_path.iterdir()) == {run, folder}


def test_edition_rejects_an_unrelated_record_even_with_a_valid_csv_digest(tmp_path):
    (tmp_path / "protocol.json").write_text('{"sources": {}}', encoding="utf8")
    with pytest.raises(ValueError, match="source hashes"):
        runner.check_revision(tmp_path)


def test_counts_and_plain_means_do_not_admit_an_unreported_se():
    text = "\nTable 1. Example\nSet\nErr. W Valid\nSynthetic 0/3456 0.630 67.2 ± 0.8\n"
    expected = [("Synthetic", ["0/3456", "0.630", ("67.2", "0.8")])]
    assert paper.check_block(text, 1, "Set Err. W Valid", expected) == 5
    for old, new in [("0/3456", "0/5"), ("0.630", "0.630 ± 0.004"), ("0/3456", "0 ± 0")]:
        with pytest.raises(ValueError):
            paper.check_block(text.replace(old, new), 1, "Set Err. W Valid", expected)


def test_unexposed_queues_have_no_conditional_error_estimate():
    row = dict(error_count="0", total_count="192", error_mean="0", exposed_count="0",
               null_count="0", head_count="0", conditional_error="", valid_mean="83", valid_sem="3")
    assert paper.family_cells([row]*4)[:3] == ["192", "0", "0"]
    for altered in [dict(row, conditional_error="0"), dict(row, null_count="1"),
                    dict(row, exposed_count="2", null_count="2", conditional_error="0")]:
        with pytest.raises(ValueError):
            paper.family_cells([row, altered])
