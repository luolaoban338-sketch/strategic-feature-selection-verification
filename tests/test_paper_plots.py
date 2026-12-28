"""Deterministic checks for the four-figure exporter. No TeX process or data downloads."""

import csv
import json
from math import sqrt
from pathlib import Path
import runpy

import pytest


plot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/plot_figures.py"))


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hcc_rows():
    # The third Vanilla observation has no Cert-SFS counterpart for U.
    # The gain denominator instead excludes the first split for both arms.
    trials, strata = [], []
    for method, bounds, se in [
        ("Vanilla-ONS-Raw", (10, 20, 30), 10 / sqrt(3)),
        ("ONS-Raw", (2, 4, ""), 1),
    ]:
        common = dict(dataset="hcc", d=32, noise="observed", method=method)
        for i, bound in enumerate(bounds):
            trials.append(
                dict(
                    common,
                    block="main",
                    rep=i,
                    n=2000,
                    cap=0.5,
                    queue=int(i != 2),
                    U=bound,
                    recovery=("", 0, 0)[i],
                    stream_id=str(i),
                    reference_test=1,
                    best=int(i == 0),
                )
            )
        strata.append(
            dict(
                common,
                error_count=3,
                U_count=3 if bounds[-1] else 2,
                U_mean=20 if bounds[-1] else 3,
                U_sem=se,
                recovery_count=2,
                recovery_mean=0,
                recovery_sem=0,
            )
        )
    return trials, strata


def test_score_bounds_use_the_same_hcc_repetitions(tmp_path):
    trials, strata = hcc_rows()
    path = tmp_path / "trials.csv"
    write_csv(path, trials[::-1])
    write_csv(tmp_path / "strata.csv", strata)
    bounds = plot["hcc_bounds"](path, plot["Summaries"](tmp_path))
    assert bounds["Vanilla-ONS-Raw"] == pytest.approx((15, 5))
    assert bounds["ONS-Raw"] == pytest.approx((3, 1))


@pytest.mark.parametrize(
    "change", ["duplicate", "missing", "stream", "queue", "cap", "mean", "count", "denominator", "receipt"]
)
def test_incompatible_hcc_inputs_fail(tmp_path, change):
    trials, strata = hcc_rows()
    if change == "duplicate":
        trials.append(trials[0])
    if change == "missing":
        trials.pop()
    if change == "stream":
        trials[-1]["stream_id"] = "wrong"
    if change == "queue":
        trials[-1]["queue"] = 2
    if change == "cap":
        trials[0]["cap"] = 0.95
    if change == "mean":
        strata[0]["U_mean"] = 15
    if change == "count":
        strata[0]["recovery_count"] = 3
    if change == "denominator":
        trials[0]["recovery"] = 0
    if change == "receipt":
        (tmp_path / "receipt.json").write_text(json.dumps({"sha256": {"trials.csv": "wrong"}}), "utf8")
    write_csv(tmp_path / "trials.csv", trials)
    write_csv(tmp_path / "strata.csv", strata)
    with pytest.raises(ValueError):
        plot["hcc_bounds"](tmp_path / "trials.csv", plot["Summaries"](tmp_path))


def test_shift_panel_uses_the_strict_event(tmp_path):
    rows = [
        dict(v=i / 100, noise="Lognormal", error_mean=0.5 if i > 10 else 0, error_sem=0.025 if i > 10 else 0)
        for i in range(101)
    ]

    def series():
        write_csv(tmp_path / "shift.csv", rows)
        return plot["Summaries"](tmp_path).series("shift", "v", "error", 100, noise="Lognormal")

    assert series()[10:12] == [(0.1, 0.0, 0.0), (0.11, 50.0, 2.5)]
    rows[10]["error_mean"] = 1
    with pytest.raises(ValueError, match="strict"):
        series()
    rows[10]["error_mean"] = 0
    rows[12]["v"] = 0.13
    with pytest.raises(ValueError, match="grid"):
        series()


@pytest.mark.parametrize("mu, se", [("nan", 0), ("inf", 0), (1, "-inf"), (1, -0.1), (110, 0)])
def test_series_reject_invalid_estimates(mu, se):
    with pytest.raises(ValueError):
        plot["estimate"]({"approved_mean": mu, "approved_sem": se}, "approved")


def test_power_legend_only_merges_equal_histories(tmp_path):
    rows = [
        dict(method=m, noise=n, n=k, approved_mean=0, approved_sem=0, labels_mean=k, labels_sem=0)
        for m in ("Naive-E", "ONS-Raw", "EB-Raw", "Historical", "Historical-Raw", "CompositeRaw")
        for n in plot["NOISES"]
        for k in plot["GRIDS"]["power"]
    ]
    write_csv(tmp_path / "power.csv", rows)
    fig = plot["power"](plot["Summaries"](tmp_path))
    assert any("Historical (both)" in label for label in fig.text)
    next(row for row in rows if row["method"] == "Historical-Raw")["labels_mean"] = 1
    write_csv(tmp_path / "power.csv", rows)
    fig = plot["power"](plot["Summaries"](tmp_path))
    assert any("Historical (raw)" in label for label in fig.text)
    assert any("Historical (clip)" in label for label in fig.text)
    assert not any("Historical (both)" in label for label in fig.text)


def revised_selection(folder):
    trials, strata = hcc_rows()
    for row in trials:
        row["cap"] = .95
        if row["method"].startswith("Vanilla-"):
            row["queue"] = 1
    write_csv(folder / "trials.csv", trials)
    write_csv(folder / "strata.csv", strata)
    records = []
    for dataset in ("hcc","credit","acs","synthetic"):
        for n in ([2000] if dataset=="hcc" else [2000,4000]):
            noises = ["observed"]
            if dataset=="synthetic":
                noises = plot["NOISES"] + (["t2.2","t5","Pareto"] if n==2000 else [])
            for noise in noises:
                for method, mu, se in zip(plot["SELECT"], [15,3], [5,1]):
                    records.append(dict(dataset=dataset, n=n, d=20, method=method, noise=noise,
                                        cap=.95, U_mean=mu if dataset=="hcc" else 1200, U_sem=se,
                                        recovery_mean=-25 if dataset=="acs" else 98, recovery_sem=7))
    write_csv(folder / "selection_pairs.csv", records)
    write_csv(folder / "budget.csv", [
        dict(method="ONS-Raw", noise=noise, ratio=r, recovery_mean=95, recovery_sem=4)
        for noise in plot["NOISES"] for r in plot["GRIDS"]["budget"]
    ])
    return records


def test_both_public_budgets_and_negative_gains_fit_the_axes(tmp_path):
    rows = revised_selection(tmp_path)
    source = plot["Summaries"](tmp_path)
    bounds = plot["hcc_bounds"](tmp_path / "trials.csv", source)
    fig = plot["selection"](source, bounds)
    assert all(any(f"{ds} (4k)" in label for label in fig.text) for ds in ("Credit","ACS","Synthetic"))
    ticks = plot["linear_axis"]([(-25,7),(98,7)])
    assert ticks[0] <= -32 and ticks[-1] >= 105
    rows[-1]["cap"] = .5
    write_csv(tmp_path / "selection_pairs.csv", rows)
    with pytest.raises(ValueError,match="selection comparison"):
        plot["selection"](plot["Summaries"](tmp_path),bounds)


def test_resolution_keeps_the_budget_specific_setting_counts(tmp_path):
    rows = [
        dict(method="Rectangle", n=n, parts=j, approved_mean=0, approved_sem=0, approved_count=192 * k)
        for n, k in [(2000, 18), (4000, 3)]
        for j in (1, 2, 4, 8)
    ]
    write_csv(tmp_path / "resolution.csv", rows)
    for n in (2000, 4000):
        points = plot["Summaries"](tmp_path).series(
            "resolution", "parts", "approved", method="Rectangle", n=n
        )
        assert len(points) == 4
    rows[-1]["approved_count"] = 192 * 18
    write_csv(tmp_path / "resolution.csv", rows)
    with pytest.raises(ValueError, match="sample size"):
        plot["Summaries"](tmp_path).series("resolution", "parts", "approved", method="Rectangle", n=4000)


def test_protect_inputs_and_existing_outputs(tmp_path):
    folder = tmp_path / "summary"
    folder.mkdir()
    saved = folder / "figure1.pdf"
    saved.write_bytes(b"previous")
    run = tmp_path / "run"
    run.mkdir()
    (run / "receipt.json").write_text("{}", "utf8")
    for out in (folder, folder / "sub", run / "other", saved):
        with pytest.raises(ValueError):
            plot["check_destination"](out, folder)
    assert saved.read_bytes() == b"previous"
    with pytest.raises(ValueError, match="--trials"):
        plot["draw"](folder, tmp_path / "new")
    assert not (tmp_path / "new").exists()
