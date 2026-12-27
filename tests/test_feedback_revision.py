"""Deterministic cap, disclosure and replay checks for feedback benchmarks."""

from dataclasses import replace
from fractions import Fraction as F
import json
import os

import pytest

os.environ.setdefault("MPMATH_NOGMPY", "1")
from strategic_rc.adaptation import (
    ActionUnresolved,
    _context,
    _within_cap,
    adaptive_account,
    feedback_inputs,
)
from strategic_rc.advanced import main, policy_passage, run
from strategic_rc.history import Design
from strategic_rc.rates import dynamic_terms


CAP = "0.564189583547756286948079451560772585844050629328998856844085721710642468441493414486743661"
LOW = F(CAP) - F(1, 10**90)
HIGH = F(CAP)
LAW = [(-1, F(3, 4)), (1, F(1, 4))]


def lock(n=2, *, cap=CAP, **settings):
    return json.dumps(
        dict(
            mode="feedback",
            score_convention="raw_contrast",
            U=1,
            design=dict(n=n, m=1, alpha="0.5", beta="0.2", c=cap),
            settings=settings,
        )
    )


def test_centered_comparison_independent_pi_bracket_and_closed_endpoint():
    # Independent identity pi/4 = 2 atan(1/2) - atan(1/7).
    def interval(q):
        s = sum(F((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(180))
        return s, s + F(1, 361 * q**361)

    a, b = interval(2)
    x, y = interval(7)
    assert LOW**2 * (8 * b - 4 * x) < 1 < HIGH**2 * (8 * a - 4 * y)
    assert _within_cap(1, F(1, 2), 4, 4) is True
    assert _within_cap(1, F(1, 2), 3, 4) is None
    assert _within_cap(1, F(1, 2), 2, 3) is False
    for cap, feasible in ((LOW, False), (HIGH, True)):
        for extra in ({}, dict(v_star=4, xi=-1)):
            a = adaptive_account(Design(2, 1, "0.5", "0.2", c=cap), 2, **extra)
            assert a.feedback_status["centered_initial_cap_feasible"] is feasible
            assert (a.next_stake[0] > 0) is feasible
            assert a.next_stake[0] <= cap / 2


@pytest.mark.parametrize("dps", [20, 50, 100])
@pytest.mark.parametrize("raw", [True, False])
def test_complete_two_draw_tree_at_review_boundary(dps, raw):
    text = lock(dps=dps, raw=raw)
    p = policy_passage(text, [(-2, F(1, 2)), (1, F(1, 2))])
    assert p.certified_power == p.optimal_power == F(1, 2)
    assert p.charged_mean == F(3, 2)
    assert p.parameter_source == "undisclosed" and p.information == "none"
    s = run(text, ["-2", "must not be read"])
    assert s["approved"] and s["centered_initial_cap_feasible"]
    assert not s["unresolved"] and not s["settlement_unresolved"]
    direct = policy_passage(lock(dps=dps, raw=raw, v_star=1, xi=0), LAW)
    assert direct.certified_power == direct.optimal_power == F(9, 16)


@pytest.mark.parametrize("cap,feasible", [(LOW, False), (HIGH, True)])
def test_ambiguous_later_action_replays_only_settled_scores(cap, feasible):
    # The first score is zero. The next direct action is 1/sqrt(pi).
    d = Design(3, 1, "0.5", "0.2", c=cap)
    a = adaptive_account(d, 1, v_star=1, xi=0)
    assert not a.feedback_status["action_refined"]
    first = a.next_stake[0]
    assert 0 < first < cap
    s = a.observe(0)
    assert a.feedback_status["action_refined"] and s.wealth == (1, 1)
    assert (a.next_stake[0] > 0) is feasible
    assert 0 <= a.next_stake[0] <= cap


def test_noncentered_cap_refinement_and_nearly_centered_large_correction():
    # At alpha=2/5 and j=7 the first shape derivative differs from one
    # by less than 10^-300. Compute the independent density expression.
    ctx = _context(190)
    z = ctx.sqrt(2) * ctx.erfinv(ctx.mpf("0.2"))
    assert 0 < z < ctx.mpf("0.255") and z**513 < ctx.mpf("1e-300")
    phi = ctx.exp(-z * z / 2) / ctx.sqrt(2 * ctx.pi)
    proposal = phi / (ctx.mpf("0.4") * (ctx.sqrt(7) + z**5))
    for sign in (-1, 1):
        cap = ctx.nstr(proposal + sign * ctx.mpf("1e-90"), 160)
        a = adaptive_account(Design(7, 1, "0.4", "0.2", c=cap), 1)
        assert a.feedback_status["action_refined"]
        assert (a.next_stake[0] > 0) == (sign > 0)
    # A positive correction coefficient multiplies a negative z. Rounding
    # the initial alpha to one half would incorrectly erase this term.
    d = Design(7, 1, F(1, 2) + F(1, 10**90), "0.2", c="0.9")
    a = adaptive_account(d, 1, v_star=1, xi=10**100)
    assert a.feedback_status["action_refined"] and a.next_stake == (0, 0)


def test_reserve_cutoff_and_no_second_waiting_period():
    d = Design(401, 1, "0.05", "0.2")
    for extra in ({}, dict(v_star=1)):
        a = adaptive_account(d, 1, pilot=1, **extra)
        assert a.next_stake == (0, 0)
        a.observe(-1)
        assert a.next_stake == (0, 0) and a.state.labels == 1
    immediate = adaptive_account(d, 1)
    assert immediate.next_stake[0] > 0


def test_unresolved_cap_never_becomes_a_cash_outcome_or_a_law_mass():
    ctx = _context(450)
    c = ctx.nstr(1 / ctx.sqrt(ctx.pi) + ctx.mpf("1e-400"), 440)
    text = lock(3, cap=c, v_star=1, xi=0)

    def prefix():
        yield "0"
        raise AssertionError("action must resolve before requesting the next score")

    with pytest.raises(ActionUnresolved, match="action unresolved"):
        run(text, prefix())
    with pytest.raises(ActionUnresolved):
        policy_passage(text, [(0, 1)])
    account = adaptive_account(Design(3, 1, "0.5", "0.2", c=c), 1, v_star=1, xi=0)
    with pytest.raises(ActionUnresolved):
        account.observe(0)
    with pytest.raises(RuntimeError):
        account.observe(-1)


def test_tilt_handoff_preserves_exact_binary_values_and_predeclared_disclosure():
    terms = dynamic_terms(LAW)
    d = Design(5, 1, "0.5", "0.2")
    full = feedback_inputs(terms, disclose_xi=True)
    assert F(full["v_star"]) == F.from_float(terms.variance)
    assert F(full["xi"]) == F.from_float(terms.xi)
    direct = adaptive_account(d, 1, v_star=terms.variance, xi=terms.xi)
    tagged = adaptive_account(d, 1, **full)
    assert direct.feedback_status["parameter_source"] == "external_binary64"
    assert tagged.feedback_status["parameter_source"] == "dynamic_terms_binary64"
    assert tagged.next_stake == direct.next_stake
    assert run(lock(5, **full), ["1"])["information"] == "scale_and_xi"
    limited = feedback_inputs(replace(terms, xi=float("nan")), disclose_xi=False)
    assert "xi" not in limited
    assert run(lock(5, **limited), [])["information"] == "scale"
    assert policy_passage(lock(2, **full), LAW).information == "scale_and_xi"
    assert run(lock(), [])["parameter_source"] == "undisclosed"
    with pytest.raises(ValueError):
        tagged.observe(-1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(v_star=0.0),
        dict(v_star=float("inf")),
        dict(v_star=1, xi=float("nan")),
        dict(parameter_source="dynamic_terms_binary64"),
        dict(v_star="0.1", parameter_source="dynamic_terms_binary64"),
        dict(v_star=1, parameter_source="other"),
    ],
)
def test_malformed_disclosures_fail_before_betting(kwargs):
    with pytest.raises(ValueError):
        adaptive_account(Design(5, 1, "0.5", "0.2"), 1, **kwargs)


def test_scalar_file_convention_is_required_before_opening_rows(tmp_path, capsys):
    path = tmp_path / "lock.json"
    spec = json.loads(lock())
    del spec["score_convention"]
    path.write_text(json.dumps(spec), "utf8")
    with pytest.raises(SystemExit):
        main([path, tmp_path / "missing.jsonl"])
    assert "score_convention" in capsys.readouterr().err
    with pytest.raises(ValueError, match="score_convention"):
        run(lock().replace("raw_contrast", "normalized_gain"), [])
