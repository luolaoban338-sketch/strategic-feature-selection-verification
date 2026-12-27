"""Public command and proposal-to-verification interface, using fixed identities."""

import json
from fractions import Fraction as F
from pathlib import Path

import pytest

from strategic_rc.__main__ import main, run
from strategic_rc.continuum import verify_continuum
from strategic_rc.history import Design
from strategic_rc.selection import select_segment


def test_documented_example(capsys):
    root = Path(__file__).resolve().parents[1] / "examples"
    main([root / "segment.json", root / "pairs.jsonl"])
    result = json.loads(capsys.readouterr().out)
    assert result["labels"] == 4 and result["approved"]
    assert result["pvalue_upper"] == "1/2"
    assert result["local_precision_sufficient"]


LOCK = '{"mode":"scores","design":{"n":5,"m":1,"alpha":0.25,"beta":0.2},"model":{"U":1}}'


def test_decimal_stream_and_stop():
    result = run(LOCK, ["0", "-2.0", "-2e0", "invalid after stopping"])
    assert result["approved"] and result["labels"] == 3
    assert result["first_certified_hit"] == result["first_possible_hit"] == 3
    assert not run(LOCK, ["0"])["done"]
    assert run(LOCK.replace('{"mode"', '{"raw":true,"mode"'), ["0", "-100"])["approved"]


def test_invalid_design_before_observations():
    def never():
        raise AssertionError("queried a pair without locking a design")
        yield

    for broken in (
        LOCK.replace('"n":5', '"n":5,"n":6'),
        LOCK.replace('"U"', '"u"'),
        LOCK.replace('"n":5', '"n":2.0'),
        LOCK.replace('"scores"', '"other"'),
    ):
        with pytest.raises(ValueError):
            run(broken, never())


@pytest.mark.parametrize("row", ["NaN", "null", "true", "1.00000000000000000001", ""])
def test_invalid_row_is_fatal(row):
    with pytest.raises(ValueError, match="row 2"):
        run(LOCK, ["0", row, "-100"])


def test_other_modes():
    common = dict(baseline=[0], lower=[1], upper=[1], epsilon=1)
    cfg = json.loads(LOCK)
    cfg.update(
        mode="family",
        model=dict(common, candidates=[[1]], costs=[[[0]]], procedure="fixed_sequence"),
    )
    rows = ["[[1],2]"] * 3
    result = run(json.dumps(cfg), rows)
    assert result["approved_indices"] == (0,) and result["unresolved_indices"] == ()
    par = dict(common, candidate=[1], candidate_offsets=[0, 0], baseline_offsets=[0, 0])
    cfg.update(mode="rectangle", model=dict(parts=2, parameters=par))
    result = run(json.dumps(cfg), rows)
    assert result["approved"] and result["pvalue_upper"] == F(1, 4)


def test_training_validation_and_verification_are_separate_interfaces():
    # The diagonal normal equation is 2*b=y. The training and validation
    # arrays are fixed algebraic fixtures, with no dataset access.
    lock = select_segment(
        [[1, 0], [0, 1]],
        [4, 2],
        [[1, 0]],
        [4],
        subsets=[(0, 1), (1,)],
        penalties=[0.5],
        baseline=[1, 1],
        epsilon=1,
        lower=[1, 0],
        upper=[1, 0],
        start=[[0, 0], [0, 0]],
        end=[[0, 0], [0, 4]],
    )
    assert lock.proposal.subset == (0, 1)
    assert lock.proposal.score == pytest.approx(4)
    assert lock.model.candidate == tuple(F(x) for x in lock.proposal.coefficients)
    result = verify_continuum(Design(6, 2, "0.25", "0.1"), lock.model, [([1, 0], 30)] * 6, parts=2)
    assert result.approved and result.labels == 4
