import json
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

import pytest

from strategic_rc.advanced import main, policy_passage, run
from strategic_rc.oracle import WorkLimitExceeded, optimal_deadline

BASE = Path(__file__).resolve().parents[1] / "examples"
LAW = ((-10, F(1, 3)), (1, F(2, 3)))


def lock(mode="feedback", **settings):
    return json.dumps(
        dict(
            mode=mode,
            U=1,
            design=dict(n=3, m=1, alpha=0.6, beta=0.25, c=0.9),
            settings=settings,
        )
    )


@pytest.mark.parametrize("mode", ["feedback", "composite"])
def test_cli_stops_and_reports(mode, capsys):
    path = BASE / (mode + ".json")
    text = path.read_text("utf8")
    expected = run(text, ["-10", "0", "-4", "-5", "never read"])
    assert expected["approved"] and expected["done"]
    main([path, BASE / "scores.jsonl"])
    output = json.loads(capsys.readouterr().out)
    assert output["labels"] == expected["labels"]
    assert F(output["pvalue_upper"]) <= F(1, 2)
    assert output["cash_prefix"] == 0 and output["raw"] == (mode == "composite")
    assert not run(text, [])["done"]
    with pytest.raises(ValueError, match="row 2"):
        run(text, ["0", "1.00000000001"])


def test_malformed_lock_fails_before_scores():
    def never():
        raise AssertionError("read before lock")
        yield

    for text in (
        lock("other"),
        lock("composite", raw=False),
        lock(pilot=True),
        lock(stop_on_hit=False),
        lock(xi=1),
        lock(raw=1),
        lock("composite", weights=[1, 0, 0]),
        lock().replace('"U": 1', '"U": 1, "U": 0'),
    ):
        with pytest.raises((ValueError, TypeError)):
            run(text, never())


@pytest.mark.parametrize(
    "text,pilot,raw",
    [
        (lock(), 0, False),
        (lock(raw=True, pilot=1, v_star=1, xi=0), 1, True),
        (lock("composite"), 0, True),
    ],
)
def test_all_paths_and_same_oracle_clock(text, pilot, raw):
    r = policy_passage(text, LAW)
    assert (r.pilot, r.raw) == (pilot, raw)
    w = t = F(0)
    for path in product(LAW, repeat=3):
        a = run(text, (str(z) for z, _ in path))
        p = prod(p for _, p in path)
        w += p * a["approved"]
        t += p * a["labels"]
    assert w == r.certified_power and t == r.charged_mean
    assert (
        r.optimal_power
        == optimal_deadline(
            LAW,
            n=3,
            m=pilot,
            alpha="0.6",
            U=1,
            c="0.9",
            multiplier="raw" if raw else "clipped",
        ).power
    )
    assert w + r.power_shortfall == r.optimal_power


def test_known_hit_and_guards():
    r = policy_passage(lock("composite"), [(-100, 1)])
    assert r.certified_power == r.charged_mean == 1 and r.power_shortfall == 0
    with pytest.raises(WorkLimitExceeded):
        policy_passage(lock(), LAW, max_visits=23)
    for bad in ([], [(2, 1)], [(1, 2)], [(-1, "0.7")]):
        with pytest.raises(ValueError):
            policy_passage(lock(), bad)
