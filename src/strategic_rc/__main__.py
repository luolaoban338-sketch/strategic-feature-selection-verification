"""Run a precommitted historical verification on an ordered JSON Lines stream."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from .continuum import ContinuumVerifier, OffsetRectangle
from .exact import ExactSegment
from .family import FamilyVerifier
from .history import Design, ordered
from .sequential import Account


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject(value):
    raise ValueError(f"invalid number {value!r}")


def _parse(text):
    # Preserve the decimal token, including scientific notation, exactly.
    return json.loads(text, parse_float=str, parse_constant=_reject, object_pairs_hook=_unique)


def _fields(config, required, optional=()):
    if not isinstance(config, dict) or not set(required) <= config.keys():
        raise ValueError(f"expected an object with fields {required}")
    extra = config.keys() - set(required) - set(optional)
    if extra:
        raise ValueError(f"unknown settings {sorted(extra)}")


def run(lock_text, lines):
    """Construct the verifier before requesting the first input line."""
    cfg = _parse(lock_text)
    _fields(cfg, ("mode", "design", "model"), ("raw",))
    mode, details = cfg["mode"], cfg["model"]
    raw = cfg.get("raw", False)
    design = Design(**cfg["design"])
    local = design
    if mode == "scores":
        _fields(details, ("U",))
        verifier = Account(design, details["U"], raw=raw)
    elif mode == "family":
        _fields(
            details, ("baseline", "candidates", "epsilon", "lower", "upper", "costs", "procedure")
        )
        verifier = FamilyVerifier(design, **details, raw=raw)
        local = verifier.local_design
    elif mode in ("segment", "rectangle"):
        _fields(details, ("parts", "parameters"))
        model_type = ExactSegment if mode == "segment" else OffsetRectangle
        model = model_type(**details["parameters"])
        verifier = ContinuumVerifier(design, model, parts=details["parts"], raw=raw)
    else:
        raise ValueError("mode must be scores, family, segment or rectangle")

    state = verifier.state
    for i, line in enumerate(ordered(lines), 1):
        try:
            row = _parse(line)
            if mode == "scores":
                state = verifier.observe(row)
            else:
                x, y = ordered(row)
                state = verifier.observe(x, y)
        except (TypeError, ValueError, ArithmeticError) as error:
            raise ValueError(f"invalid verification row {i}: {error}") from error
        if state.done:
            break

    out = dict(
        mode=mode,
        raw=raw,
        labels=state.labels,
        done=state.done,
        local_alpha=local.alpha,
        local_beta=local.beta,
        local_precision_sufficient=local.precision_sufficient,
    )
    if mode == "family":
        out.update(
            approved_indices=state.approved,
            unresolved_indices=state.unresolved,
            pvalue_upper=state.pvalues,
            pvalue_lower=state.pvalue_lower,
            local_pvalue_upper=state.local_pvalues,
            U=verifier.bounds,
        )
    elif mode == "scores":
        out.update(
            approved=state.approved,
            unresolved=state.unresolved,
            pvalue_upper=state.pvalue,
            pvalue_lower=1 / state.peak[1],
            first_certified_hit=state.first_hit,
            first_possible_hit=state.possible_hit,
        )
    else:
        floor = 1 / min(state.ceilings)
        out.update(
            approved=state.approved,
            unresolved=(floor <= design.alpha < state.pvalue),
            pvalue_upper=state.pvalue,
            pvalue_lower=floor,
            U=model.U,
            margin_resolved=state.margin_resolved,
        )
    return out


def _exact(value):
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError("unexpected result type")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path, help="locked JSON design and model")
    parser.add_argument("rows", type=Path, help="ordered JSON Lines observations")
    args = parser.parse_args(None if argv is None else list(map(str, argv)))
    try:
        lock = args.lock.read_text(encoding="utf-8-sig")
        with args.rows.open(encoding="utf-8-sig") as rows:
            result = run(lock, rows)
        print(json.dumps(result, default=_exact, sort_keys=True))
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
