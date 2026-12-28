"""Offline Figure 1 identities and deterministic small fixtures."""
from fractions import Fraction as F
import importlib.util
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("scipy")
from scipy.integrate import quad
from scipy.special import ndtr, stdtrit

from strategic_rc.baselines import triple_jackknife, triple_location
from strategic_rc.bias import PopulationCell, location_bias, in_reversal_interval
from strategic_rc.history import Design
from strategic_rc.stream_batch import score_cover


spec = importlib.util.spec_from_file_location(
    "calibration", Path(__file__).resolve().parents[1] / "scripts/calibration.py")
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


@pytest.mark.parametrize("values", [
    (5, -2, 0, 7),
    (4, 5, 8, 1, 7, 5, 1, 1, -3),
    (5, 5, 5, 5, 5),
])
def test_fast_triple_matches_exact_deletions(values):
    center, se = cal._triple(np.array(values))
    assert center == pytest.approx(float(triple_location(values)))
    assert se ** 2 == pytest.approx(float(triple_jackknife(values)))


def test_huber_root_and_sandwich_with_extreme_outlier():
    loc, se = cal._huber(np.array([-1., 0., 1., 100.]), cutoff=2.)
    assert loc == pytest.approx(2 / 3)
    assert se == pytest.approx(sqrt((5 / 3) ** 2 + (2 / 3) ** 2 + (1 / 3) ** 2 + 4) / 3)


def test_lognormal_h_by_untilted_density_and_population_sign():
    def integrand(z):
        pdf = exp(-z * z / 2) / sqrt(2 * pi)
        noise = (exp(1.2 * z - .72) - 1) / sqrt(exp(1.44) - 1)
        return noise * 6 * pdf * ndtr(z) * ndtr(-z)

    bias = -quad(integrand, -12., 12., epsabs=1e-13)[0]
    assert cal.BIAS["Lognormal"] == pytest.approx(bias, abs=1e-12)
    assert cal.BIAS["t2.2"] == 0.
    for j in range(101):
        v, h = F(j, 100), F(bias)
        cell = PopulationCell(1, 1, -v, 1, 1 - h, 1, 1)
        report = location_bias([cell], F(1, 100))
        bound = cal._location_bound(float(v), (-bias, .0), 0.)
        assert bound == pytest.approx(float(report.limit), abs=1e-14)
        assert report.strict_reversal == in_reversal_interval(v, h, F(1, 100), 1, 1)


def test_selection_does_not_read_verification_or_test_labels():
    target = np.ones(cal.TEST.stop)
    target[cal.VAL] = .75
    penalties = (0., 1 / 3, 2.)
    fit = cal._ridge(target, penalties, (.7, .85))
    assert fit == pytest.approx((.75, 1 / 3))
    target[cal.VER.start:] = np.nan
    assert cal._ridge(target, penalties, (.7, .85)) == fit
    target[cal.VAL] = 0.
    assert cal._ridge(target, penalties, (.7, .85))[0] == .7


def test_segment_contains_unsafe_interior_and_outward_scores():
    for a in (.72, .75, .78):
        model = cal._model(a, True)
        assert model._dr == 2 and model._dr + model._dd == 0
        for t in (0, .5, 1):
            theta = (a - 1)**2 - .01 * .16 - 1.01 * ((2*t - 1)**2 + .01**2 / 3)
            assert (theta > 0) == (t == .5)
        x = np.array([[1., -.5], [1., 1.]])
        y = np.array([.25, 4.])
        cells = score_cover(model, x, y, 4)
        for i in range(len(y)):
            exact = model.contrast_cells((1, F(x[i, 1])), F(y[i]), 4)
            for j, (lo, hi) in enumerate(exact):
                assert F(cells[j, 0, i]) <= lo / model.U <= hi / model.U <= F(cells[j, 1, i])


def test_fixture_end_to_end_and_scan_boundary(monkeypatch):
    n = 8
    monkeypatch.setattr(cal, "N_TRAIN", n)
    monkeypatch.setattr(cal, "N_VER", n)
    for j, name in enumerate(("VAL", "VER", "TEST"), start=1):
        monkeypatch.setattr(cal, name, slice(j*n, (j+1)*n))
    monkeypatch.setattr(cal, "Q_T", stdtrit(n - 1, 1 - np.array(cal.ALPHAS)))
    monkeypatch.setattr(cal, "DESIGN", Design(n, n // 2, F(1, 20), F(1, 5)))
    x = np.linspace(-1., 1., 4*n*20).reshape(4*n, 20)
    e = np.tile(np.linspace(-1., 1., n), 4)
    monkeypatch.setattr(cal, "_draw", lambda *_: (x, e))
    rows = cal.run(0)
    assert len(rows) == 2 * (12 * len(cal.ALPHAS) + 101)
    for r in rows:
        assert set(r) == set(rows[0])
        assert r["error"] == (r["approved"] and r["theta"] > 0)
        assert r["unsafe"] == (r["theta"] > 0)
        if r["block"] == "shift":
            assert r["unsafe"] == (r["v"] > .1)
            assert r["test_mse"] == pytest.approx(np.mean((e[cal.TEST] + r["v"])**2))
        elif r["scenario"] == "location":
            assert .1 < r["selected_shift"] <= .161
        else:
            assert .72 <= r["selected_intercept"] <= .78
        if r["method"] == "Unverified":
            assert r["error"] == 1
