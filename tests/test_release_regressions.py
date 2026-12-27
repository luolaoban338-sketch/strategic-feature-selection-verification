"""Regression witnesses for incompatible score units, outer sets and exact JSON."""

import json
import sys
from decimal import Decimal, localcontext
from fractions import Fraction as F

import pytest

from strategic_rc.__main__ import _exact, main, run
from strategic_rc.continuum import verify_continuum
from strategic_rc.exact import ExactSegment, as_gain
from strategic_rc.family import verify_family
from strategic_rc.history import Design
from strategic_rc.sequential import verify_scores


def test_unsafe_candidate_cannot_cross_by_passing_a_gain():
    d = Design(5, 1, "0.5", "0.25")
    model = ExactSegment([1], [0], 1, [1], [1], [[0]], [[0]])
    gain = model.normalized_gain([1], -1, 0)
    raw = model.raw_contrast([1], -1, 0)
    assert gain == -1 and raw == 2 and model.U == 2
    curve = model.curve([1], -1)
    for value in (gain, curve(0), curve.constant, curve.bounds()[1]):
        with pytest.raises(ValueError, match="normalized gain"):
            verify_scores(d, model.U, [value] * 5)
    with pytest.raises(ValueError, match="raw contrast"):
        as_gain(raw)
    rows = [([1], -1)] * d.n
    family = verify_family(
        d,
        rows,
        baseline=[0],
        candidates=[[1]],
        epsilon=1,
        lower=[1],
        upper=[1],
        costs=[[[0]]],
    )
    correct = verify_scores(d, model.U, [raw] * 5)
    built_in = verify_continuum(d, model, rows, parts=1)
    assert (correct.pvalue,) == family.pvalues == (built_in.pvalue,) == (1,)
    assert not family.approved and not correct.approved and not built_in.approved


def test_unknown_diagonal_is_not_the_full_rectangle():
    parameters = dict(
        candidate=[1],
        baseline=[-1],
        epsilon=1,
        lower=[0],
        upper=[0],
        candidate_offsets=[0, 1],
        baseline_offsets=[0, 1],
    )
    cfg = dict(
        mode="rectangle",
        design=dict(n=2, m=1, alpha=0.5, beta=0.25),
        model=dict(parts=16, parameters=parameters),
    )
    rows = ["[[0],-2]"] * 2
    outer = run(json.dumps(cfg), rows)
    # Same G implies Z=-(2+G)^2, so at common U=2 all attainable
    # points have a capped multiplier of two. The box also has (1,0).
    assert outer["scope"] == "outer_rectangle" and outer["U"] == 2
    assert outer["pvalue_lower"] <= F(1, 2) < outer["pvalue_upper"] == 1
    assert outer["margin_resolved"] is None and outer["unresolved"]
    cfg["model"]["full_rectangle"] = True
    full = run(json.dumps(cfg), rows)
    assert full["scope"] == "full_rectangle"
    assert full["pvalue_lower"] == full["pvalue_upper"] == 1
    assert not full["unresolved"] and full["margin_resolved"]
    cfg["model"]["full_rectangle"] = 1
    with pytest.raises(ValueError):
        run(json.dumps(cfg), rows)


def test_scalar_file_requires_explicit_units_before_access(tmp_path, capsys):
    cfg = dict(
        mode="scores",
        raw=True,
        design=dict(n=2, m=1, alpha=0.5, beta=0.25),
        model=dict(U=1),
    )
    lock, rows = tmp_path / "lock.json", tmp_path / "rows.jsonl"
    lock.write_text(json.dumps(cfg), encoding="utf8")
    with pytest.raises(SystemExit):
        main([lock, rows])
    assert "score_convention" in capsys.readouterr().err
    cfg["score_convention"] = "normalized_gain"
    with pytest.raises(ValueError, match="raw_contrast"):
        run(json.dumps(cfg), [])
    cfg["score_convention"] = "raw_contrast"
    lock.write_text(json.dumps(cfg), encoding="utf8")
    rows.write_text("0\n-1e5000\n", encoding="utf8")
    limit = getattr(sys, "get_int_max_str_digits", lambda: None)
    before = limit()
    with localcontext() as ctx:
        ctx.prec = 3
        main([lock, rows])
        value = F(10**5067 + 1, 10**5012 + 7)
        num, den = _exact(-value).split("/")
        assert (
            int(Decimal(num)) == -value.numerator
            and int(Decimal(den)) == value.denominator
        )
    out = json.loads(capsys.readouterr().out)
    assert out["approved"] and out["score_convention"] == "raw_contrast"
    assert limit() == before
    left, right = out["pvalue_upper"].split("/")
    p = F(int(Decimal(left)), int(Decimal(right)))
    assert F(1, 1 + 10**5000 // 2) <= p <= F(1, 2)
