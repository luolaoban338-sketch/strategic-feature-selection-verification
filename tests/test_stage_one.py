"""Exact null masses, infinite-tail sums and independent multi-candidate checks."""

import json
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from pathlib import Path

import numpy as np
import pytest

from strategic_rc.__main__ import run
from strategic_rc.evalues import PredictableUpdate
from strategic_rc.exact import ExactSegment, as_gain
from strategic_rc.family import FamilyVerifier, SegmentFamilyVerifier
from strategic_rc.history import Design
from strategic_rc.multiple_test import e_bh, e_holm
from strategic_rc.search import Proposal
from strategic_rc.selection import deployed_candidates, pareto_proposals
from strategic_rc.sequential import Account, verify_scores

D = Design(5, 1, "0.5", "0.2")
POLICIES = (
    None,
    PredictableUpdate("ons"),
    PredictableUpdate("empirical_bernstein"),
    PredictableUpdate("ons", pilot=0),
    PredictableUpdate("empirical_bernstein", pilot=0),
)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("policy", POLICIES + (PredictableUpdate("ons_raw", pilot=0),))
def test_exact_skew_null_and_all_stopping_prefixes(raw, policy):
    if not raw and policy and policy.rule == "ons_raw":
        with pytest.raises(ValueError):
            Account(D, 1, raw=raw, policy=policy)
        return
    size = 10**60
    law = ((1, F(size, size + 1)), (-size, F(1, size + 1)))
    assert sum(z * p for z, p in law) == 0
    rejected = F(0)
    for tree in product(law, repeat=D.n):
        state = verify_scores(D, 1, [z for z, _ in tree], raw=raw, policy=policy)
        rejected += prod(p for _, p in tree) * state.approved
        if state.approved:
            assert state.labels == state.first_hit and state.pvalue <= D.alpha
    assert 0 < rejected <= D.alpha


@pytest.mark.parametrize("policy", POLICIES)
def test_infinite_variance_null_by_exact_tail_sum(policy):
    # P(Z=1)=3/5, P(Z=-2^j)=3/(10*4^j), j>=0. Total negative
    # mass 2/5, absolute negative contribution 3/5, second moment infinite.
    # Sum the saturated suffix analytically. For intervals the conditional
    # mean of the clipped factor decreases with stake under this null.
    a = Account(Design(12, 2, "0.5", "0.2"), 1, policy=policy, stop_on_hit=False)
    for z in [1, -1, -8, -(2**100), 1, 1, -1, -4, -2, 1, -1, 1]:
        for stake in a.next_stake:
            assert 0 <= stake <= F(1, 2)
            if not stake:
                continue
            r = max(0, stake.denominator.bit_length() - stake.numerator.bit_length())
            r += int(stake * (1 << r) < 1)
            assert stake * (1 << r) >= 1 and stake * (1 << (r - 1)) < 1
            positive = F(3, 5) * (1 - stake)
            before = sum(F(3, 10 * 4**j) * (1 + stake * 2**j) for j in range(r))
            tail = 2 * F(2, 5 * 4**r)
            assert positive + before + tail == 1 - stake * F(3, 5 * 2**r) + F(
                2, 5 * 4**r
            )
            assert positive + before + tail <= 1
            assert positive + F(2, 5) + F(3, 5) * stake == 1  # raw
        a.observe(z)


def test_ons_update_and_one_sided_clip():
    a = Account(D, 1, policy=PredictableUpdate("ons", eta="0.25"), stop_on_hit=False)
    assert a.next_stake == (0, 0)
    a.observe(1)
    g = -F(4, 3)
    p = F(1, 4) + F(1, 4) * g / (1 + g**2)
    assert a.next_stake == (p, p)
    a.observe(-1000)
    assert a.next_stake == (p, p) and a.state.wealth == (2, 2)


def test_eb_uses_prior_prediction_and_counts_paid_pilot():
    d = Design(100, 2, "0.5", "0.2")
    a = Account(d, 2, policy=PredictableUpdate("empirical_bernstein"))
    assert a.next_stake == (0, 0)
    a.observe(2)
    assert a.next_stake == (0, 0)
    a.observe(-2)
    # V=(1+(1-0)^2+(-1-1)^2)/3. Compare to independent log brackets.
    lo, hi = a.next_stake
    assert lo == hi
    recovered_log = (2 * lo) ** 2 * 98
    assert F("0.6931471805599453") < recovered_log < F("0.6931471805599454")


@pytest.mark.parametrize("rule", ["ons", "ons_raw", "empirical_bernstein"])
def test_optional_prior_is_normalized_and_locked_before_cli_reads(rule):
    cfg = dict(
        mode="scores", raw=True, score_convention="raw_contrast",
        design=dict(n=8, m=4, alpha=0.05, beta=0.2, c=0.95),
        model=dict(U=3), update=dict(rule=rule, pilot=0, proxy_sd=0.02),
    )
    out = run(json.dumps(cfg), ["-60", "unread"])
    assert out["labels"] == 1 and out["approved"]
    cfg["update"]["proxy_sd"] = 0
    with pytest.raises(ValueError,match="proxy SD"):
        run(json.dumps(cfg), ["unread"])


def test_locked_eb_pilot_updates_residuals_and_keeps_full_horizon():
    d = Design(100, 2, "0.5", "0.2")
    a = Account(d, 2, policy=PredictableUpdate("empirical_bernstein",proxy_sd="0.25"))
    for z in (2,-2):
        assert a.next_stake == (0,0)
        a.observe(z)
    # The paid pilot gives residuals 1 and -2 after normalization.
    v = (F(1,16) + 1 + 4)/3
    recovered_log = (2*a.next_stake[0])**2 * d.n * v/2
    assert F("0.6931471805599453") < recovered_log < F("0.6931471805599454")


@pytest.mark.parametrize("sd", [F(1,50),F(1,10**12)])
def test_locked_ons_curvature_includes_squared_floor(sd):
    d = Design(6,3,"0.05","0.2",c=F(19,20))
    a = Account(d,3,policy=PredictableUpdate("ons_raw",pilot=0,proxy_sd=sd),raw=True)
    assert a.next_stake == (d.c/3,)*2
    x = F(1,10**13)
    a.observe(3*x)
    g = -x/(1-d.c*x)
    expected = d.c + g/(max(16*sd**2/(1-d.c)**2,F(1,10**12))+g**2)
    assert abs(3*a.next_stake[0]-expected) < F(1,10**24)


@pytest.mark.parametrize("rule", ["ons", "empirical_bernstein"])
def test_optional_immediate_raw_and_identical_stakes(rule):
    spec = dict(rule=rule, pilot=0)
    pair = [
        Account(D, 1, policy=PredictableUpdate(**spec), raw=r, stop_on_hit=False)
        for r in (False, True)
    ]
    for z in [-100, 1, -1, -1, -1]:
        assert pair[0].next_stake == pair[1].next_stake
        clipped, raw = (a.observe(z) for a in pair)
        assert clipped.wealth[0] <= raw.wealth[0]
    cfg = dict(
        mode="scores",
        raw=True,
        score_convention="raw_contrast",
        design=dict(n=5, m=1, alpha=0.5, beta=0.2),
        model=dict(U=1),
        update=spec,
    )
    out = run(json.dumps(cfg), ["-100", "never read"])
    assert out["labels"] == 1 and out["approved"] and out["pilot"] == 0
    assert out["local_precision_sufficient"] is None
    integer = "-1" + "0" * 5000
    for token in (integer, integer + ".0", "-1e5000"):
        assert run(json.dumps(cfg), [token])["approved"]


def test_closed_mean_matches_all_intersections_and_bh_is_distinct():
    for e in product([0, 1, 2, 3, 5, 8], repeat=3):
        closed = set(range(len(e)))
        for size in range(1, 4):
            for group in combinations(range(3), size):
                if sum(e[i] for i in group) < size * 2:
                    closed.difference_update(group)
        assert set(e_holm(e, D.alpha)) == closed
    assert e_bh([3, 3, 0], D.alpha) == (0, 1)
    assert e_holm([3, 3, 0], D.alpha) == ()
    q = F(np.int64(10**18), np.int64(10**18 + 1))
    assert not e_holm([q], F(1, 20))
    model = ExactSegment([1], [0], 1, [1], [1], [[0]], [[0]])
    raw = model.contrast_cells([1], -1, 1)[0][0]
    with pytest.raises(ValueError):
        as_gain(raw)
    with pytest.raises(TypeError):
        e_holm([raw], D.alpha)


LOCK = dict(baseline=[0], candidates=[[-1], [1]], epsilon=1, lower=[1], upper=[1])
GRAPH = dict(procedure="fallback", weights=[1, 0], transfers=[[0, 1], [0, 0]])


@pytest.mark.parametrize(
    "settings",
    [
        dict(procedure="holm"),
        dict(procedure="e_holm"),
        dict(procedure="fixed_sequence"),
        GRAPH,
    ],
)
def test_segment_family_matches_finite_singleton_and_exact_fwer(settings):
    mass = 0
    for path in product((-1, 1), repeat=D.n):
        finite = FamilyVerifier(D, **LOCK, **settings, costs=[[[0]]])
        segment = SegmentFamilyVerifier(
            D, **LOCK, **settings, start=[[0]], end=[[0]], parts=1
        )
        for y in path:
            assert finite.next_stakes == segment.next_stakes
            state = finite.observe([1], y)
            assert state == segment.observe([1], y)
            if state.done:
                break
        mass += bool(state.approved)
    assert 0 < F(mass, 2**D.n) <= D.alpha


def test_graph_is_locked_and_e_bh_excluded_from_approval():
    graph = dict(procedure="fallback", weights=[1, 0], transfers=[[0, 1], [0, 0]])
    live = FamilyVerifier(D, **LOCK, costs=[[[0]]], **graph)
    graph["transfers"][0][1] = 0
    for y in [-100, -100]:
        state = live.observe([1], y)
    assert state.approved == (0, 1)
    for invalid in (
        dict(procedure="e_bh"),
        graph | {"transfers": [[0, 1], [1, 0]]},
        dict(procedure="holm", weights=[1, 0]),
    ):
        with pytest.raises(ValueError):
            FamilyVerifier(D, **LOCK, costs=[[[0]]], **invalid)


def test_ordered_pareto_front_and_continuous_family_with_shared_cost():
    p = Proposal((0,), 1.0, (1.0, 0.0), 4.0)
    q = Proposal((1,), 2.0, (0.0, 2.0), 5.0)
    r = Proposal((0, 1), 1.0, (1.0, 2.0), 3.0)
    assert pareto_proposals([q, p, q, r]) == (r, p)
    assert deployed_candidates([q, p, r]) == ((1, 2), (1, 0))
    model = dict(
        baseline=[1, 1],
        candidates=[[2, 1], [2, 1]],
        epsilon=1,
        lower=[1, 0],
        upper=[1, 0],
        start=[[0, 0], [0, 0]],
        end=[[0, 0], [0, 6]],
        parts=2,
        **GRAPH,
    )
    cfg = dict(
        mode="segment_family", design=dict(n=9, m=1, alpha=0.5, beta=0.5), model=model
    )
    result = run(json.dumps(cfg), ["[[1,0],0]"] * 2 + ["[[1,0],6]"] * 2 + ["unread"])
    assert result["labels"] == 4 and result["approved_indices"] == (0, 1)


def test_release_locks_and_ordered_paid_streams():
    root = Path(__file__).resolve().parents[1] / "examples"
    with (root / "pairs.jsonl").open(encoding="utf8") as pairs:
        lock = (root / "segment_family.json").read_text("utf8")
        result = run(lock, pairs)
        assert result["approved_indices"] == (0, 1) and result["labels"] == 4
        assert result["pvalue_upper"] == (F(1, 2), F(1, 2))
        assert result["current_e_bounds"][0][0] < 1
    for rule in ("ons", "empirical_bernstein"):
        with (root / "scores.jsonl").open(encoding="utf8") as scores:
            lock = (root / (rule + ".json")).read_text("utf8")
            scalar = run(lock, scores)
            assert scalar["rule"] == rule and scalar["first_certified_hit"] == 1
            assert next(scores).strip() == "0"


@pytest.mark.parametrize("spec", POLICIES[1:])
def test_proposal_keeps_a_separate_history_at_each_cost(spec):
    opts = dict(LOCK, costs=[[[0]], [[1]]], policy=spec)
    live = FamilyVerifier(D, **opts)
    # Compute both squared losses directly. b = +/-1 and b0 = 0.
    books = [
        [
            Account(live.local_design, U, policy=spec, stop_on_hit=False)
            for _ in range(2)
        ]
        for U in live.bounds
    ]
    for y in (1, -1, 1, 0, -1):
        assert live.next_stakes == tuple(
            tuple(a.next_stake for a in group) for group in books
        )
        for b, group in zip((-1, 1), books):
            for g, account in enumerate(group):
                account.observe((b + g - y) ** 2 - 2 * y * y)
        state = live.observe([1], y)
        assert state.local_pvalues == tuple(
            tuple(a.state.pvalue for a in group) for group in books
        )
        if state.done:
            break
