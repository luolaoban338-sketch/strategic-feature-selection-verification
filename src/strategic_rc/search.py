"""Subset ridge proposals for arbitrary real-valued feature matrices.

The training criterion is mean squared error plus penalty * ||beta||^2.
Columns, including a constant column if supplied, receive the same penalty.
Only training data enter RidgePath. The caller supplies a deterministic
validation objective and must keep verification and test data out of it.
The selection score conveys no statistical certification.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from math import inf, isfinite, nextafter
from numbers import Integral

import numpy as np


Score = Callable[[np.ndarray], float]


def _array(value, name: str, ndim: int) -> np.ndarray:
    a = np.asarray(value)
    if a.ndim != ndim or a.dtype.kind not in ("iufb" if ndim else "iuf"):
        raise ValueError(f"{name} must be a real array of rank {ndim}")
    a = a.astype(np.float64, copy=True)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite")
    return a


def _nonnegative(value, name: str) -> float:
    value = float(_array(value, name, 0))
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _within(value: float, reference: float, tolerance: float) -> bool:
    """Compare value <= reference + tolerance on the supplied binary64 values."""
    if value <= reference:
        return True
    if not tolerance:
        return False
    gap = value - reference
    if gap != tolerance:
        return gap < tolerance
    # A rounded difference on the boundary can conceal a strict violation.
    # The operands here are finite. The initial infinite incumbent never ties.
    return Fraction(value) - Fraction(reference) <= Fraction(tolerance)


def _columns(keep: Iterable[int], d: int) -> tuple[int, ...]:
    columns = tuple(keep)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or not 0 <= i < d
           for i in columns):
        raise ValueError("column indices must be integers in [0, d)")
    if len(set(columns)) != len(columns):
        raise ValueError("a feature can occur at most once")
    return tuple(sorted(map(int, columns)))


@dataclass(frozen=True)
class Proposal:
    """A directly solved proposal with immutable full-length coefficients."""

    subset: tuple[int, ...]
    penalty: float
    coefficients: tuple[float, ...]
    score: float


class RidgePath:
    """Reuse one training design across subsets and regularization levels.

    The Schur cache requires O(d^2) storage per distinct positive penalty
    requested. Direct solves work on selected columns, including when d > n.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        x = _array(X, "X", 2)
        target = _array(y, "y", 1)
        n, self.d = x.shape
        if not n or not self.d or target.size != n:
            raise ValueError("expected nonempty X (n, d) and y (n,)")
        self._x = x / np.sqrt(n)
        self._y = target / np.sqrt(n)
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._gram = None

    def direct(self, keep: Iterable[int], penalty: float) -> np.ndarray:
        """Solve the restricted augmented least-squares problem by SVD.

        At zero penalty use the minimum-norm least-squares solution. The
        empty subset always gives the zero predictor.
        """
        columns = _columns(keep, self.d)
        lam = _nonnegative(penalty, "penalty")
        beta = np.zeros(self.d)
        if not columns:
            return beta
        k = len(columns)
        design = self._x[:, columns]
        target = self._y
        if lam:
            design = np.vstack((design, np.sqrt(lam) * np.eye(k)))
            target = np.concatenate((target, np.zeros(k)))
        solution, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
        if (lam and rank != k) or not np.isfinite(solution).all():
            raise ArithmeticError("ill-conditioned design, rescale before selection")
        beta[list(columns)] = solution
        return beta

    def grid(self, subsets, penalties):
        """Solve a small common grid in subset-major order.

        Positive penalties give nonsingular restricted Gram systems. The
        identity rows fix omitted coefficients at zero. At zero penalty
        use a thin QR reduction and the training-size SVD rank cutoff.
        """
        subsets = tuple(_columns(s, self.d) for s in subsets)
        penalties = np.array([_nonnegative(p, "penalty") for p in penalties])
        if not subsets or not penalties.size:
            raise ValueError("empty ridge grid")
        masks = np.zeros((len(subsets), self.d), dtype=bool)
        for i, subset in enumerate(subsets):
            masks[i, list(subset)] = True
        fits = np.zeros((len(masks), len(penalties), self.d))
        pos = penalties > 0
        if pos.any():
            gram = self._x.T @ self._x
            rhs = masks * (self._x.T @ self._y)
            blocks = masks[:, None, :] * gram * masks[:, :, None]
            diag = np.where(masks[:, None, :], penalties[pos, None], 1.)
            systems = blocks[:, None] + diag[..., None] * np.eye(self.d)
            fits[:, pos] = np.linalg.solve(systems, rhs[:, None, :, None])[..., 0]
        if not pos.all():
            q, r = np.linalg.qr(self._x, mode="reduced")
            target = q.T @ self._y
            for i, subset in enumerate(subsets):
                if subset:
                    cutoff = np.finfo(float).eps * max(len(self._x), len(subset))
                    beta = np.linalg.lstsq(r[:, subset], target, rcond=cutoff)[0]
                    fits[i][np.ix_(~pos, subset)] = beta
        if not np.isfinite(fits).all():
            raise ArithmeticError("nonfinite grid solution")
        return fits.reshape(-1, self.d)

    def _full(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        if lam not in self._cache:
            with np.errstate(over="raise", invalid="raise"):
                if self._gram is None:
                    self._gram = self._x.T @ self._x, self._x.T @ self._y
                gram, rhs = self._gram
                L = np.linalg.cholesky(gram + lam * np.eye(self.d))
                inv_l = np.linalg.solve(L, np.eye(self.d))
                inverse = inv_l.T @ inv_l
                full = inverse @ rhs
            if not np.isfinite(inverse).all() or not np.isfinite(full).all():
                raise ArithmeticError("nonfinite ridge system")
            self._cache[lam] = inverse, full
        return self._cache[lam]

    def schur(self, keep: Iterable[int], penalty: float) -> np.ndarray:
        """Solve by eliminating excluded columns E for a positive penalty.

        With inverse penalized Gram matrix M and full solution b the answer
        is b - M[:, E] solve(M[E, E], b[E]). The E system is positive
        definite and scaled to unit diagonal before factorization.
        """
        columns = _columns(keep, self.d)
        lam = _nonnegative(penalty, "penalty")
        if not lam:
            raise ValueError("Schur elimination requires positive regularization")
        if not columns:
            return np.zeros(self.d)
        inverse, full = self._full(lam)
        if len(columns) == self.d:
            return full.copy()
        mask = np.ones(self.d, dtype=bool)
        mask[list(columns)] = False
        excluded = np.flatnonzero(mask)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = np.sqrt(inverse.diagonal()[excluded])
            V = inverse[:, excluded] / scale
            L = np.linalg.cholesky(V[excluded] / scale[:, None])
            z = np.linalg.solve(L.T, np.linalg.solve(L, full[excluded] / scale))
            beta = full - V @ z
        if not np.isfinite(beta).all():
            raise ArithmeticError("nonfinite Schur solution")
        beta[excluded] = 0.0
        return beta

    def select(
        self, subsets: Iterable[Iterable[int]], penalties: Iterable[float],
        objective: Score, *, constraint: Score | None = None,
        screen_tol: float | None = None, tie_tol: float = 0.0,
    ) -> Proposal:
        """Minimize a scalar validation score subject to constraint(beta) <= 0.

        Callbacks receive read-only, full-length coefficient vectors. Ties
        within tie_tol of the global feasible minimum are resolved by sorted
        subset then penalty. No feasible proposal raises ValueError.

        By default every candidate gets a direct solve. Optional screen_tol
        must bound absolute Schur errors in BOTH validation scores and
        constraint values. Prune only candidates outside this guard relative
        to a directly evaluated incumbent. All survivors are solved directly.
        A guard violation on a survivor raises. This check cannot certify the
        discarded candidates. Leave screening off without a defensible bound.
        """
        grid = tuple(_nonnegative(v, "penalty") for v in penalties)
        if not grid:
            raise ValueError("empty penalty grid")
        tie = _nonnegative(tie_tol, "tie_tol")
        guard = None if screen_tol is None else _nonnegative(screen_tol, "screen_tol")

        def evaluate(beta):
            beta.flags.writeable = False
            score = float(_array(objective(beta), "objective", 0))
            violation = 0.0 if constraint is None else float(
                _array(constraint(beta), "constraint", 0)
            )
            return score, violation

        best = inf
        records = []
        for keep in subsets:
            columns = _columns(keep, self.d)
            for lam in grid:
                check = guard is not None and lam > 0 and 2 * len(columns) > self.d
                if check:
                    approx, violation = evaluate(self.schur(columns, lam))
                    # Round the pruning limits outwards.
                    cutoff = nextafter(best + tie, inf)
                    if violation > guard or nextafter(approx - guard, -inf) > cutoff:
                        continue
                score, margin = evaluate(self.direct(columns, lam))
                if check and any(
                    not _within(max(x, y), min(x, y), guard)
                    for x, y in ((score, approx), (margin, violation))
                ):
                    raise ArithmeticError("screening guard violated, disable screening")
                if margin <= 0 and _within(score, best, tie):
                    entry = (columns, lam, score)
                    if tie == 0 and score == best:
                        records[0] = min(records[0], entry)
                        continue
                    if not _within(best, score, tie):
                        records.clear()
                    best = min(score, best)
                    records.append(entry)
        if not isfinite(best):
            raise ValueError("no feasible proposal in candidate set")
        cols, lam, score = min(r for r in records if _within(r[2], best, tie))
        coefs = tuple(map(float, self.direct(cols, lam)))
        return Proposal(cols, lam, coefs, score)

    def forward(
        self, k: int, penalties: Iterable[float], objective: Score, *,
        initial: Iterable[int] = (), tie_tol: float = 0.0,
    ) -> Proposal:
        """Greedily add columns, reselecting the penalty at each step.

        Initial columns are mandatory. No claim of global optimality is made.
        """
        cols = _columns(initial, self.d)
        if isinstance(k, bool) or not isinstance(k, Integral) or not len(cols) <= k <= self.d:
            raise ValueError("k must be an integer between the initial size and d")
        grid = tuple(penalties)
        if len(cols) == k:
            return self.select([cols], grid, objective, tie_tol=tie_tol)
        while len(cols) < k:
            choices = (cols + (i,) for i in range(self.d) if i not in cols)
            winner = self.select(choices, grid, objective, tie_tol=tie_tol)
            cols = winner.subset
        return winner

    def neighbors(self, keep: Iterable[int]) -> Iterator[tuple[int, ...]]:
        """Yield the incumbent and all one-swap moves for use with select."""
        cols = _columns(keep, self.d)
        yield cols
        others = sorted(set(range(self.d)) - set(cols))
        for index in range(len(cols)):
            base = cols[:index] + cols[index + 1:]
            for i in others:
                yield tuple(sorted(base + (i,)))
