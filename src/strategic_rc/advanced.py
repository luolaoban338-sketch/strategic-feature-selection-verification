"""Run one locked feedback or composite comparator on an ordered score stream."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
from math import prod
from pathlib import Path

from .__main__ import _exact, _fields, _parse
from .composite import CompositeRaw
from .exact import as_fraction
from .finite_law import Passage
from .history import Design, ordered
from .oracle import WorkLimitExceeded, optimal_deadline


def _account(lock_text):
    cfg = _parse(lock_text)
    _fields(cfg, ("mode", "design", "U"), ("settings", "score_convention"))
    if cfg.get("score_convention", "raw_contrast") != "raw_contrast":
        raise ValueError("expected score_convention='raw_contrast'")
    design = Design(**cfg["design"])
    U = as_fraction(cfg["U"])
    settings = cfg.get("settings", {})
    if cfg["mode"] == "feedback":
        from .adaptation import adaptive_account

        _fields(
            settings, (), ("pilot", "v_star", "xi", "dps", "raw", "parameter_source")
        )
        account = adaptive_account(design, U, **settings)
        raw, pilot = settings.get("raw", False), settings.get("pilot", 0)
    elif cfg["mode"] == "composite":
        _fields(settings, (), ("weights", "depth"))
        account = CompositeRaw(design, U, **settings)
        raw, pilot = True, 0
    else:
        raise ValueError("mode must be feedback or composite")
    return cfg["mode"], design, U, raw, pilot, account


def run(lock_text, lines):
    mode, design, U, raw, pilot, account = _account(lock_text)
    state = account.state
    for i, line in enumerate(ordered(lines), 1):
        try:
            state = account.observe(_parse(line))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid verification row {i}: {exc}") from exc
        if state.done:
            break
    return dict(
        mode=mode,
        raw=raw,
        score_convention="raw_contrast",
        cash_prefix=pilot,
        local_alpha=design.alpha,
        U=U,
        done=state.done,
        labels=state.labels,
        approved=state.approved,
        unresolved=state.unresolved,
        settlement_unresolved=state.unresolved,
        first_possible_hit=state.possible_hit,
        first_certified_hit=state.first_hit,
        pvalue_lower=1 / state.peak[1],
        pvalue_upper=state.pvalue,
        **(account.feedback_status if mode == "feedback" else {}),
    )


@dataclass(frozen=True)
class PolicyPassage:
    crossing: Passage
    optimal_power: F
    pilot: int
    raw: bool
    information: str = "none"
    parameter_source: str = "undisclosed"
    refinement_probability: F = F(0)

    @property
    def certified_power(self):
        """Power of approval by the executable lower-wealth check."""
        return self.crossing.power[0]

    @property
    def charged_mean(self):
        """Mean paid draws through certified approval or exhaustion."""
        return self.crossing.mean_labels[1]

    @property
    def power_shortfall(self):
        return self.optimal_power - self.certified_power


def policy_passage(lock_text, law, *, max_visits=100_000, max_work=500_000):
    """Integrate a locked policy and compare to the full known-law optimum.

    Only the outer integrator and the optimum see the law. Rebuilding
    each policy keeps information from one path out of all other paths.
    """
    mode, design, U, raw, pilot, account = _account(lock_text)
    n = design.n
    if type(max_visits) is not int or max_visits < n:
        raise WorkLimitExceeded("max_visits must cover the deadline")
    mass = {}
    for row in ordered(law):
        z, p = map(as_fraction, ordered(row))
        if z > U or not 0 <= p <= 1:
            raise ValueError("invalid score or mass")
        if p:
            mass[z] = mass.get(z, F(0)) + p
    if sum(mass.values()) != 1:
        raise ValueError("probabilities must sum to one")
    visits = n
    for _ in range(n):
        visits *= len(mass)
        if visits > max_visits:
            raise WorkLimitExceeded("path enumeration exceeds max_visits")
    best = optimal_deadline(
        tuple(mass.items()),
        n=n,
        m=pilot,
        alpha=design.alpha,
        U=U,
        c=design.c,
        multiplier="raw" if raw else "clipped",
        max_work=max_work,
    ).power
    low = high = early = late = refined = F(0)
    status = account.feedback_status if mode == "feedback" else {}
    for i, path in enumerate(product(mass, repeat=n)):
        if i:
            account = _account(lock_text)[-1]
        for z in path:
            state = account.observe(z)
            if state.done:
                break
        weight = prod(mass[z] for z in path)
        if mode == "feedback" and account.feedback_status["action_refined"]:
            refined += weight
        low += weight * state.approved
        high += weight * (state.possible_hit is not None)
        early += weight * (state.possible_hit or n)
        late += weight * state.labels
    if (
        not 0 <= low <= best <= 1
        or not low <= high <= 1
        or not pilot < early <= late <= n
    ):
        raise ArithmeticError("policy and oracle disagree about feasible passage")
    return PolicyPassage(
        Passage((low, high), (early, late)),
        best,
        pilot,
        raw,
        status.get("information", "none"),
        status.get("parameter_source", "undisclosed"),
        refined,
    )


def main(argv=None):
    from .__main__ import require_score_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("rows", type=Path)
    args = parser.parse_args(None if argv is None else list(map(str, argv)))
    try:
        lock = args.lock.read_text(encoding="utf-8-sig")
        require_score_lock(lock)
        with args.rows.open(encoding="utf-8-sig") as rows:
            result = run(lock, rows)
        print(json.dumps(result, default=_exact, sort_keys=True))
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
