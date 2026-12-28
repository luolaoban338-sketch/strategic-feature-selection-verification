"""Small deterministic paired records, without training or verification paths."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_diagnostics as diag


def arm(ids, approvals, risks, population):
    ok = np.array(approvals, bool)
    return pd.DataFrame(dict(
        dataset="synthetic", noise="Gaussian", d=20, rep=range(5), n=4000,
        cap=.95, queue=1, cert_queue=1, stream_id=[f"{i:064x}" for i in range(5)],
        candidate_id=[f"{i:064x}" for i in ids], candidate_W=risks, U=1.,
        proxy_sd=[.01, .2, 1e-12, .01, .2], reference=3., reference_test=3., best=1.,
        approved=100*ok, valid=100*ok, error=0, labels=np.where(ok, 1000, 4000),
        paid=np.where(ok, 25., 100.), W=np.where(ok, risks, 3.),
        population_W=np.where(ok, population, 3.)))


@pytest.fixture
def data():
    cert = arm([0, 6, 7, 8, 9], [1, 1, 1, 0, 1], [1, 2, 1, 1, 1], [1, 1, 1, 1, 2])
    van = arm(range(5), [1, 1, 0, 1, 1], [1, 1, 1, 1, 2], [1, 2, 1, 1, 1])
    # Supply no future decisions. At the boundaries 3,400 belongs to the
    # gate and 4,000 belongs to the margin, both inclusive on the right.
    eff = np.array([3400., 4000., 4001., 3500., 5000.])
    future = van.drop(columns=diag.OUTCOMES).assign(
        n=8000, stream_id="f"*64, n_eff=eff, gap=np.log(100)/(.95*eff))
    return [diag._index(x) for x in (cert.iloc[::-1], van, future)]


def test_selector_direction_conditioning_and_gate_endpoints(data):
    c, v, future = data
    result = diag._selector(c, v, c, v, future)
    assert (result["changed"], result["discarded_passed"], result["changed_both_passed"]) == (4, 3, 2)
    assert result["higher_test_W"] == result["higher_population_W"] == 1
    assert result["cert_only"] == result["vanilla_only"] == 1
    assert result["test_W_diff"] == result["static_test_W_diff"] == 0
    assert result["locked"] == dict(available=True, cap_driven=5, within_matches_unchanged=True,
                                    within=1, within_passed=1, margin=2, margin_passed=2,
                                    over_budget=2, over_budget_passed=1)


def test_unmatched_future_fit_suppresses_only_the_locked_breakdown(data):
    c, v, future = data
    future.loc[future.index[1], "candidate_id"] = "a"*64
    result = diag._selector(c, v, c, v, future)
    assert result["changed_both_passed"] == 2
    assert not result["locked"]["available"] and "margin" not in result["locked"]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("n_eff", np.inf, "invalid locked"),
    ("n_eff", 10., "below its cap term"),
    ("n", 4000, "budgets"),
    ("proxy_sd", .21, "proxy_sd"),
    ("candidate_W", 2., "candidate_W"),
    ("best", .5, "best"),
])
def test_matching_id_alone_does_not_establish_locked_diagnostics(data, field, value, message):
    c, v, future = data
    with pytest.raises(ValueError, match=message):
        diag._selector(c, v, c, v, future.assign(**{field: value}))


def test_account_direction_discordance_and_prior_floor(data):
    ons = data[0]
    static = ons.assign(approved=[100, 0, 100, 100, 100], labels=[900, 4000, 900, 1000, 900])
    result = diag._accounts(ons, static, ons.assign(cap=.5))
    assert (result["ons_only"], result["static_only"], result["both"]) == (1, 1, 3)
    assert result["ons_minus_static_labels"] == 60
    assert result["cap_starts"] == 3 and result["static_only_cap_starts"] == 1
    # Both caps bind on rep 2, but the norm floor binds too.
    assert result["curvature_ratio_100"] == 2
    with pytest.raises(ValueError, match="stream_id"):
        diag._accounts(ons, static.assign(stream_id="a"*64))
    with pytest.raises(ValueError, match="incorrect caps"):
        diag._accounts(ons, static, ons)
    with pytest.raises(ValueError, match="unmatched"):
        diag._accounts(ons, static.iloc[:-1])


def test_segment_endpoint_uses_the_same_proposal_and_charges_fallbacks(data):
    ons = data[0]
    endpoint = ons.assign(approved=100, labels=1000, paid=25., W=ons.candidate_W, valid=100,
                          population_W=[1., 1., 1., 1., 2.])
    result = diag._endpoint(ons, endpoint)
    assert result["endpoint_only"] == 1 and result["ons_only_vs_endpoint"] == 0
    assert result["endpoint_minus_ons_labels"] == -600
    with pytest.raises(ValueError, match="candidate_id"):
        diag._endpoint(ons, endpoint.assign(candidate_id="a"*64))
    with pytest.raises(ValueError, match="inconsistent Endpoint"):
        diag._endpoint(ons, endpoint.assign(labels=10))
    with pytest.raises(ValueError, match="inconsistent Endpoint"):
        diag._endpoint(ons, endpoint.assign(W=2))


def test_duplicate_or_malformed_keys_are_rejected(data):
    rows = data[0].reset_index()
    with pytest.raises(ValueError, match="duplicate"):
        diag._index(rows.assign(rep=1))
    with pytest.raises(ValueError, match="stream_id"):
        diag._index(rows.assign(stream_id="missing"))


def test_wrong_design_or_output_inside_run_stops_before_reading_csv(monkeypatch):
    run = Path("frozen")
    monkeypatch.setattr(diag.report, "check", lambda _: ({}, dict(diag.SETTINGS, kappa=.9)))
    with pytest.raises(ValueError, match="kappa"):
        diag.compute(run)
    with pytest.raises(ValueError, match="outside archived"):
        diag.build(run, run / "paired")


def test_log_path_needs_matching_keys_and_wealth():
    main = pd.DataFrame([dict(dataset="synthetic", d=20, noise="Gaussian", rep=0, n=2000,
                              method=m, approved=approved, candidate_id="id", candidate_W=.5,
                              stream_id="stream", proxy_sd=.01, cap=.95)
                         for m, approved in [("ONS-Raw", 0), ("Naive-E", 100)]])
    main["labels"] = [2000, 1999]
    row = dict(dataset="synthetic", d=20, noise="Gaussian", rep=0, n=2000, winner="Static",
               cell=0, time=1998, initial=.95, cap_start=1, mean_ons=.9, static_wealth=20.,
               ons_wealth=10., loser_upper=19., log_diff=np.log(2), favorable_log_diff=1.,
               adverse_log_diff=np.log(2)-1.)
    assert diag._path_summary(main, pd.DataFrame([row]))["gap"] == pytest.approx(np.log(2))
    for fault in (dict(rep=1), dict(time=2000), dict(winner="ONS"), dict(loser_upper=20),
                  dict(log_diff=0), dict(adverse_log_diff=0), dict(initial=.5)):
        with pytest.raises(ValueError):
            diag._path_summary(main, pd.DataFrame([{**row, **fault}]))
