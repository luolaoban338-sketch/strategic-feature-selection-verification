"""Strong familywise error control for a predeclared list of candidates.

One p-value per null of unsafety, in locked candidate order. Rejection means
approval. For repeated monitoring, each true null must satisfy
Pr(any t with p_i(t) <= u | lock) <= u for every fixed u in [0, 1].
Arbitrary dependence across candidates is allowed. The lock specifies the
family, procedure, level, order and any graph weights before verification.
Calling several procedures and taking their union is not covered.

Each procedure returns a tuple of approved zero-based indices in the original
order. All arithmetic uses fractions.Fraction. Python integers 0 and 1 are
accepted as endpoints. Construct rational inputs explicitly, e.g. Fraction(1, 20).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from fractions import Fraction

from .exact import RawContrast, NormalizedGain


Number = Fraction | int


def _ordered(values):
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, Set)):
        raise ValueError("The family and graph require a predeclared order")
    return values


def _probability(value: Number, name: str) -> Fraction:
    if isinstance(value, (bool, RawContrast, NormalizedGain)) or not isinstance(
        value, (Fraction, int)
    ):
        raise TypeError(f"{name} must be a Fraction or integer")
    q = Fraction(int(value.numerator), int(value.denominator))
    if not 0 <= q <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return q


def _inputs(
    pvalues: Iterable[Number], alpha: Number
) -> tuple[tuple[Fraction, ...], Fraction]:
    level = _probability(alpha, "alpha")
    if not 0 < level < 1:
        raise ValueError("alpha must lie in (0, 1)")
    p = tuple(_probability(value, "p-value") for value in _ordered(pvalues))
    if not p:
        raise ValueError("expected at least one hypothesis")
    return p, level


def fixed_sequence(pvalues: Iterable[Number], alpha: Number) -> tuple[int, ...]:
    """Stop at the first nonrejection. Only the first true null can break the gate."""
    p, level = _inputs(pvalues, alpha)
    for i, value in enumerate(p):
        if value > level:
            return tuple(range(i))
    return tuple(range(len(p)))


def bonferroni(pvalues: Iterable[Number], alpha: Number) -> tuple[int, ...]:
    """Divide the level equally across the full locked family."""
    p, level = _inputs(pvalues, alpha)
    cutoff = level / len(p)
    return tuple(i for i, value in enumerate(p) if value <= cutoff)


def _e_inputs(evalues, alpha):
    level = _probability(alpha, "alpha")
    values = tuple(_ordered(evalues))
    if not values or not 0 < level < 1:
        raise ValueError("expected e-values and a level strictly between zero and one")
    if any(
        isinstance(x, (bool, RawContrast, NormalizedGain))
        or not isinstance(x, (int, Fraction))
        for x in values
    ):
        raise TypeError("e-values must be exact")
    values = tuple(Fraction(int(x.numerator), int(x.denominator)) for x in values)
    if min(values) < 0:
        raise ValueError("expected nonnegative e-values")
    return values, level


def e_holm(evalues: Iterable[Number], alpha: Number) -> tuple[int, ...]:
    """Closed tests using the arithmetic mean e-value at each intersection.

    Use simultaneous current capitals, never individual running peaks.
    For a candidate above the cutoff the least excess over all containing
    intersections adds every negative deficit. A candidate below the
    cutoff already fails its singleton test. For anytime FWER the true-null
    intersection mean must itself be dominated by a test supermartingale.
    """
    e, level = _e_inputs(evalues, alpha)
    cutoff = 1 / level
    deficit = sum(max(0, cutoff - z) for z in e)
    return tuple(i for i, z in enumerate(e) if z >= cutoff + deficit)


def e_bh(evalues: Iterable[Number], alpha: Number) -> tuple[int, ...]:
    """One FDR comparison at a single common look. Never use for FWER approval."""
    e, level = _e_inputs(evalues, alpha)
    order = sorted(range(len(e)), key=e.__getitem__, reverse=True)
    k = max(
        (j for j, i in enumerate(order, 1) if level * j * e[i] >= len(e)), default=0
    )
    return tuple(sorted(order[:k]))


def holm(pvalues: Iterable[Number], alpha: Number) -> tuple[int, ...]:
    """Holm step-down. The first true null faces at most alpha / (# true nulls)."""
    p, level = _inputs(pvalues, alpha)
    rejected = []
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        if p[i] > level / (len(p) - rank):
            break
        rejected.append(i)
    return tuple(sorted(rejected))


def fallback(
    pvalues: Iterable[Number],
    alpha: Number,
    weights: Iterable[Number],
    transfers: Iterable[Iterable[Number]],
) -> tuple[int, ...]:
    """Route level only on rejection in a fixed forward acyclic graph.

    Each initial budget equals alpha * weights[i]. The weight sum may be at
    most one. transfers[i][j] is the fraction of i's current budget sent to j
    upon rejection of i. Each row sums to at most one with nonzero entries
    only for j > i. Unused level expires. Nodes at zero level are skipped.

    Before any false approval, every true null's budget is bounded by routing
    all mass through all false nulls and stopping at the first true nulls.
    Those deterministic upper budgets sum to at most alpha. The union bound
    therefore applies even if several paths share the same verification rows.
    """
    p, level = _inputs(pvalues, alpha)
    m = len(p)
    budget = [level * _probability(w, "weight") for w in _ordered(weights)]
    if len(budget) != m or sum(budget) > level:
        raise ValueError("expected one weight per hypothesis with sum at most one")
    graph = tuple(
        tuple(_probability(t, "transfer") for t in _ordered(row))
        for row in _ordered(transfers)
    )
    if len(graph) != m or any(len(row) != m for row in graph):
        raise ValueError("expected a square transfer matrix matching the family")
    for i, row in enumerate(graph):
        if any(row[: i + 1]) or sum(row) > 1:
            raise ValueError(
                "transfers must be strictly forward with row sums at most one"
            )

    rejected = []
    for i, value in enumerate(p):
        if budget[i] > 0 and value <= budget[i]:
            rejected.append(i)
            for j in range(i + 1, m):
                budget[j] += budget[i] * graph[i][j]
    return tuple(rejected)
