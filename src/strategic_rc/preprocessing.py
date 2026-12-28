"""Lock the deployed input map on training data or physical bounds."""

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .risk import _frozen
from .search import _array, _nonnegative


@dataclass(frozen=True)
class LockedClip:
    """Clip raw features *before* applying the strategic response model.

    Use transform on training, validation and test arrays and row on each
    verification observation. Costs act in the transformed coordinates.
    The deployed strategic score is clip(x) @ b + b @ G @ b. Clipping
    the agent's final action would require a different response model.
    The box records the exact binary64 limits used by the deployment.
    """

    lower: tuple
    upper: tuple
    _limits: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        lo, hi = (_array(x, "clip limits", 1) for x in (self.lower, self.upper))
        if not lo.size or lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("expected a nonempty ordered box")
        object.__setattr__(self, "_limits", (_frozen(lo), _frozen(hi)))
        for name, x in (("lower", lo), ("upper", hi)):
            object.__setattr__(self, name, tuple(map(Fraction.from_float, x.tolist())))

    @classmethod
    def fit(cls, train_x, *, q=(0.005, 0.995), expansion=0.0):
        """Expand each side by expansion times the training quantile range."""
        x = _array(train_x, "train_x", 2)
        q = _array(q, "q", 1)
        pad = _nonnegative(expansion, "expansion")
        if not x.size or q.size != 2 or not 0 <= q[0] < q[1] <= 1:
            raise ValueError("expected training data and 0 <= q[0] < q[1] <= 1")
        with np.errstate(invalid="raise", over="raise"):
            lo, hi = np.quantile(x, q, axis=0)
            margin = pad * (hi - lo)
            return cls(lo - margin, hi + margin)

    def transform(self, values):
        """Return a new finite binary64 row or matrix, preserving its shape."""
        x = np.asarray(values)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.lower):
            raise ValueError("clip input dimension mismatch")
        x = _array(x, "features", x.ndim)
        return np.clip(x, *self._limits, out=x)

    def row(self, values):
        """Freeze a single clipped row for the exact streaming verifiers."""
        x = self.transform(values)
        if x.ndim != 1:
            raise ValueError("expected one feature row")
        return tuple(map(Fraction.from_float, x.tolist()))
