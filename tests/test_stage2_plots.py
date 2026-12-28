"""Check chart selection, matched horizons and export destinations on fixed rows."""
from pathlib import Path
import runpy

import pandas as pd
import pytest


plot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/plot_stage2.py"))


@pytest.mark.parametrize("name", ["protocol.json", "receipt.json", "trials.csv", "paired.csv"])
def test_plot_destination_respects_other_runs(tmp_path, name):
    current = tmp_path / "current"
    other = tmp_path / "other"
    other.mkdir()
    (other / name).write_bytes(b"untouched")
    for dest in (current, current / "plots", other, other / "plots"):
        with pytest.raises(ValueError, match="archived run"):
            plot["_check_output"](current, dest)
    exported = tmp_path / "tables"
    exported.mkdir()
    (exported / "fair.csv").write_bytes(b"aggregate")
    plot["_check_output"](current, exported)


def test_paired_figure_includes_both_caps_at_all_deadlines(monkeypatch, tmp_path):
    main, paired = [], []
    for rep in (0, 1):
        for noise in (*plot["NOISES"], "t5"):
            for method in plot["SELECTORS"]:
                row = dict(block="main",dataset="synthetic",d=20,n=2000,noise=noise,rep=rep,
                           method=method,U=200,cap=.5,recovery=10.)
                main.append(row)
                if noise == "t5":
                    for dataset in ("hcc","credit","acs"):
                        main.append(dict(row, dataset=dataset, noise="observed"))
                    continue
                for n in (2000,4000,8000):
                    for cap in (.5,.95):
                        # Variation common to the two selectors cancels in the paired SE.
                        gain = 20. + rep
                        if method == "ONS-Raw":
                            gain += -3. if n == 8000 else 10.
                        paired.append(dict(row, block="matched", n=n, cap=cap, recovery=gain))
            if noise != "t5":
                main.append(dict(row, block="split", ratio=.2))
    trials = pd.DataFrame(main)
    pairs = pd.DataFrame(paired)
    studies = plot["_selection_studies"](trials, pairs)
    assert len(studies) == 10
    assert len(studies["Synthetic (2k)"]) == 16
    assert len(studies["2k   c=0.50"]) == 12
    fig = []
    monkeypatch.setitem(plot["_selection"].__globals__, "_save", lambda f, *args: fig.append(f))
    plot["_selection"](trials, pairs, tmp_path)
    try:
        effects = [t.get_text() for t in fig[0].axes[2].texts]
        assert effects[-4:] == ["+10.00 ± 0.00"] * 2 + ["-3.00 ± 0.00"] * 2
    finally:
        plot["plt"].close(fig[0])
    with pytest.raises(ValueError, match="incomplete ONS"):
        plot["_selection_studies"](trials, pairs.iloc[:-1])


def test_power_figure_caps_are_explicit_and_checked(monkeypatch, tmp_path):
    rows = pd.DataFrame([
        dict(noise=noise, rep=rep, n=2000, method=method, approved=0, labels=2000,
             cap=.95 if method == "Naive-E" else .5)
        for noise in plot["NOISES"] for rep in (0,1)
        for method in (*plot["POWER"], "Historical-Raw")
    ])
    fig = []
    monkeypatch.setitem(plot["_power"].__globals__, "_save", lambda f,*args: fig.append(f))
    plot["_power"](rows, tmp_path)
    try:
        labels = {t.get_text() for t in fig[0].legends[0].texts}
        assert {"Naive-E (c=0.95)", "ONS-Raw (c=0.50)"} <= labels
    finally:
        plot["plt"].close(fig[0])
    with pytest.raises(ValueError, match="native betting caps"):
        plot["_power"](rows.assign(cap=.5), tmp_path)
    plot["_power"](rows.assign(cap=.95), tmp_path, native_cap=.95)
    try:
        labels = {t.get_text() for t in fig[-1].legends[0].texts}
        assert {"Naive-E (c=0.95)", "ONS-Raw (c=0.95)"} <= labels
        assert not any("0.50" in text for text in labels)
    finally:
        plot["plt"].close(fig[-1])
    with pytest.raises(ValueError, match="native betting caps"):
        plot["_power"](rows, tmp_path, native_cap=.95)
