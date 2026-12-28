"""Run a precommitted historical verification on an ordered JSON Lines stream."""

import argparse
import json
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from .continuum import ContinuumVerifier, OffsetRectangle
from .exact import ExactSegment
from .evalues import PredictableUpdate
from .family import FamilyVerifier, SegmentFamilyVerifier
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
    return json.loads(
        text,
        parse_int=lambda token: int(Decimal(token)),
        parse_float=str,
        parse_constant=_reject,
        object_pairs_hook=_unique,
    )


def _fields(config, required, optional=()):
    if not isinstance(config, dict) or not set(required) <= config.keys():
        raise ValueError(f"expected an object with fields {required}")
    extra = config.keys() - set(required) - set(optional)
    if extra:
        raise ValueError(f"unknown settings {sorted(extra)}")


def require_score_lock(lock_text):
    """Scalar files lose Python's unit tags. Require an explicit declaration."""
    cfg = _parse(lock_text)
    if not isinstance(cfg, dict) or cfg.get("score_convention") != "raw_contrast":
        raise ValueError("scalar file requires score_convention='raw_contrast' for Z")


def run(lock_text, lines):
    """Construct the verifier before requesting the first input line."""
    cfg = _parse(lock_text)
    _fields(cfg, ("mode", "design", "model"), ("raw", "score_convention", "update"))
    mode, details = cfg["mode"], cfg["model"]
    if "score_convention" in cfg:
        if mode != "scores":
            raise ValueError("score_convention applies only to scalar streams")
        require_score_lock(lock_text)
    raw = cfg.get("raw", False)
    update = None
    if "update" in cfg:
        if mode not in ("scores", "family"):
            raise ValueError("optional updates require scalar or finite family streams")
        _fields(cfg["update"], ("rule",), ("pilot", "eta", "proxy_sd"))
        update = PredictableUpdate(**cfg["update"])
    design = Design(**cfg["design"])
    local = design
    if mode == "scores":
        _fields(details, ("U",))
        verifier = Account(design, details["U"], raw=raw, policy=update)
    elif mode in ("family", "segment_family"):
        common = ("baseline", "candidates", "epsilon", "lower", "upper", "procedure")
        geom = ("costs",) if mode == "family" else ("start", "end", "parts")
        _fields(details, common + geom, ("weights", "transfers"))
        if mode == "family":
            verifier = FamilyVerifier(design, **details, raw=raw, policy=update)
        else:
            verifier = SegmentFamilyVerifier(design, **details, raw=raw)
        local = verifier.local_design
    elif mode in ("segment", "rectangle"):
        _fields(
            details,
            ("parts", "parameters"),
            ("full_rectangle",) if mode == "rectangle" else (),
        )
        model_type = ExactSegment if mode == "segment" else OffsetRectangle
        model = model_type(**details["parameters"])
        verifier = ContinuumVerifier(
            design,
            model,
            parts=details["parts"],
            raw=raw,
            full_rectangle=details.get("full_rectangle", False),
        )
    else:
        raise ValueError(
            "mode must be scores, family, segment_family, segment or rectangle"
        )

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
        rule=update.rule if update else "historical",
        pilot=update.pilot if update and update.pilot is not None else local.m,
        local_precision_sufficient=local.precision_sufficient
        if update is None
        else None,
    )
    if mode in ("family", "segment_family"):
        out.update(
            procedure=details["procedure"],
            current_e_bounds=state.current_e,
            approved_indices=state.approved,
            unresolved_indices=state.unresolved,
            pvalue_upper=state.pvalues,
            pvalue_lower=state.pvalue_lower,
            local_pvalue_upper=state.local_pvalues,
            U=verifier.bounds,
        )
    elif mode == "scores":
        out.update(
            score_convention="raw_contrast",
            approved=state.approved,
            unresolved=state.unresolved,
            pvalue_upper=state.pvalue,
            pvalue_lower=1 / state.peak[1],
            first_certified_hit=state.first_hit,
            first_possible_hit=state.possible_hit,
        )
    else:
        floor = state.pvalue_lower
        out.update(
            scope=state.scope,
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
        # Decimal(int) is exact regardless of context precision. Preserve the
        # fraction wire format without changing Python's global digit limit.
        num = str(Decimal(int(value.numerator)))
        return (
            num
            if value.denominator == 1
            else num + "/" + str(Decimal(int(value.denominator)))
        )
    raise TypeError("unexpected result type")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path, help="locked JSON design and model")
    parser.add_argument("rows", type=Path, help="ordered JSON Lines observations")
    args = parser.parse_args(None if argv is None else list(map(str, argv)))
    try:
        lock = args.lock.read_text(encoding="utf-8-sig")
        parsed = _parse(lock)
        if isinstance(parsed, dict) and parsed.get("mode") == "scores":
            require_score_lock(lock)
        with args.rows.open(encoding="utf-8-sig") as rows:
            result = run(lock, rows)
        print(json.dumps(result, default=_exact, sort_keys=True))
    except (OSError, ValueError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
