"""Exact joint power and stopping tradeoffs on small finite observation trees.

Every observed symbol supplies simultaneous scores for all costs. Each cost
has its own predictable stake in [0,c/U]. Prices are in target units, so
initial capital is alpha and the target is one. See JOINT_ORACLE.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as F
from itertools import product

from .continuum import OffsetRectangle
from .exact import ExactSegment, _dot, _items, _vector, as_fraction
from .history import ordered
from .oracle import WorkLimitExceeded

Vector = tuple[F, ...]
Law = tuple[tuple[Vector, F], ...]


def _price(scores: Vector, required: Vector, cap: F, clipped: bool) -> tuple[F, F]:
    """Least capital and a witnessing fraction, including cap and clip kinks."""
    if not cap:
        return max(required), F(0)
    wins = [(-z, r) for z, r in zip(scores, required) if z < 0]
    losses = [(z, r) for z, r in zip(scores, required) if z >= 0]
    capital = max(required) / 2 if clipped else F(0)
    for _, target in losses:
        capital = max(capital, target)
    for a, target in wins:
        capital = max(capital, target / (1 + a * cap))
        # Eliminate the common dollar bet between the win and each loss.
        for z, other in losses:
            capital = max(capital, (z * target + a * other) / (z + a))
    amount = F(0)
    for a, target in wins:
        amount = max(amount, (target - capital) / a)
    return capital, amount / capital if capital else F(0)


@dataclass(frozen=True, eq=False)
class _Tree:
    required: Vector
    power: F
    mean: F
    stakes: Vector = ()
    children: tuple[_Tree, ...] = ()


def _dominates(a, b, initial):
    return (
        a.power >= b.power
        and a.mean <= b.mean
        and (initial or all(x <= y for x, y in zip(a.required, b.required)))
    )


def _step(old, columns, probabilities, cap, clipped, available, budget):
    """Price every tuple of child contracts, then discard dominated ones."""
    width = len(probabilities)
    dimension = len(columns)
    zero = (F(0),) * dimension
    initial = available is not None
    # Keep a work guard even when the pilot or a degenerate law has one action.
    base = dimension * width * (width + 1)
    for _ in range(width):
        base *= len(old)
        if base > budget:
            raise WorkLimitExceeded("joint pricing step exceeds max_work")
    budget -= base
    keep = [] if initial else [_Tree((F(1),) * dimension, F(1), F(0))]
    for children in product(old, repeat=width):
        required, stakes = zip(
            *(
                _price(
                    scores, tuple(tree.required[j] for tree in children), cap, clipped
                )
                for j, scores in enumerate(columns)
            )
        )
        if initial and max(required) > available:
            continue
        power = sum(p * child.power for p, child in zip(probabilities, children))
        mean = 1 + sum(p * child.mean for p, child in zip(probabilities, children))
        candidate = _Tree(required, power, mean, stakes if cap else zero, children)
        budget -= 2 * dimension * len(keep)
        if budget < 0:
            raise WorkLimitExceeded("joint Pareto comparison exceeds max_work")
        if any(_dominates(entry, candidate, initial) for entry in keep):
            continue
        keep = [entry for entry in keep if not _dominates(candidate, entry, initial)]
        keep.append(candidate)
    return keep, budget


@dataclass(frozen=True)
class JointPolicy:
    """A predictable deterministic policy. Past symbols are zero-based indices."""

    law: Law
    alpha: F
    n: int
    m: int
    U: F
    c: F
    multiplier: str
    _root: _Tree = field(repr=False)

    @property
    def power(self) -> F:
        return self._root.power

    @property
    def miss(self) -> F:
        return 1 - self.power

    @property
    def mean_labels(self) -> F:
        return self._root.mean

    def feedback(self, history=()) -> Vector:
        """Fractions before the next observation. Empty means the policy stopped.

        A cost that has crossed is frozen. Supply only the common past. The
        symbol order is that of the supplied finite law.
        """
        node = self._root
        wealth = (self.alpha,) * len(node.required)
        for symbol in _items(history):
            if type(symbol) is not int or not 0 <= symbol < len(self.law):
                raise ValueError("expected a valid symbol index")
            if not node.children or min(wealth) >= 1:
                raise ValueError("history extends beyond stopping")
            scores = self.law[symbol][0]
            balances = []
            for w, z, stake in zip(wealth, scores, node.stakes):
                factor = 1 - stake * z
                if self.multiplier == "clipped":
                    factor = min(factor, F(2))
                balances.append(w if w >= 1 else w * factor)
            wealth = tuple(balances)
            node = node.children[symbol]
        if not node.children or min(wealth) >= 1:
            return ()
        return tuple(F(0) if w >= 1 else stake for w, stake in zip(wealth, node.stakes))


@dataclass(frozen=True)
class Allocation:
    """Choose one complete policy before observing any data, using these masses."""

    choices: tuple[tuple[F, JointPolicy], ...]

    @property
    def power(self) -> F:
        return sum(weight * policy.power for weight, policy in self.choices)

    @property
    def miss(self) -> F:
        return 1 - self.power

    @property
    def mean_labels(self) -> F:
        return sum(weight * policy.mean_labels for weight, policy in self.choices)


def _lower_hull(frontier):
    hull = []
    for point in frontier:
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b.mean_labels - a.mean_labels) * (point.power - b.power) < (
                point.mean_labels - b.mean_labels
            ) * (b.power - a.power):
                break
            hull.pop()
        hull.append(point)
    return hull


@dataclass(frozen=True)
class JointOracle:
    """Deterministic Pareto frontier in increasing order of power and mean cost."""

    frontier: tuple[JointPolicy, ...]

    @property
    def optimum(self) -> JointPolicy:
        return self.frontier[-1]

    @property
    def power(self) -> F:
        return self.optimum.power

    @property
    def miss(self) -> F:
        return self.optimum.miss

    @property
    def mean_labels(self) -> F:
        return self.optimum.mean_labels

    def for_power(self, minimum, *, randomized=False) -> Allocation:
        """Minimize expected paid rows subject to a lower bound on joint power."""
        target = as_fraction(minimum)
        if not 0 <= target <= self.power:
            raise ValueError("requested power is negative or unattainable")
        if type(randomized) is not bool:
            raise ValueError("expected a boolean randomized flag")
        points = _lower_hull(self.frontier) if randomized else self.frontier
        index = next(i for i, pt in enumerate(points) if pt.power >= target)
        high = points[index]
        if not randomized or index == 0 or high.power == target:
            return Allocation(((F(1), high),))
        low = points[index - 1]
        weight = (target - low.power) / (high.power - low.power)
        return Allocation(((1 - weight, low), (weight, high)))

    def for_miss_ratio(self, factor, *, randomized=False) -> Allocation:
        """Minimize mean use with miss at most factor times the best miss.

        At a zero optimal miss, every finite factor still requires zero miss.
        """
        factor = as_fraction(factor)
        if factor < 1:
            raise ValueError("a relative miss allowance must be at least one")
        return self.for_power(max(F(0), 1 - factor * self.miss), randomized=randomized)


def joint_deadline(
    law, *, n, alpha, U, c, multiplier="raw", m=0, max_work=2_000_000
) -> JointOracle:
    """Optimize joint passage at a known finite iid law and fixed deadline.

    law is an ordered sequence of (score vector, positive probability). Each
    symbol is observable as a distinct index, including equal score vectors.
    The total n includes m paid pilot observations at zero stakes. A miss
    costs n rows. A hit costs the first time every cost has already crossed.

    max_work guards priced outcome pairs and Pareto comparisons. Parsing and
    the bit complexity of exact rational arithmetic are outside the guard.
    The function raises WorkLimitExceeded instead of thinning the frontier.
    """
    if type(n) is not int or type(m) is not int or not 0 <= m <= n:
        raise ValueError("expected integers 0 <= m <= n")
    if type(max_work) is not int or max_work <= 0:
        raise ValueError("max_work must be a positive integer")
    if multiplier not in ("raw", "clipped"):
        raise ValueError("expected raw or clipped")
    alpha, U, c = map(as_fraction, (alpha, U, c))
    if not 0 < alpha < 1 or U <= 0 or not 0 < c < 1:
        raise ValueError("require alpha and c in (0,1) and U > 0")
    atoms = []
    for item in _items(law):
        vector, probability = _items(item)
        scores = tuple(as_fraction(z) for z in _items(vector))
        p = as_fraction(probability)
        if not scores or (atoms and len(scores) != len(atoms[0][0])):
            raise ValueError("expected nonempty score vectors of one common dimension")
        if max(scores) > U or not 0 < p <= 1:
            raise ValueError("require scores <= U and positive symbol masses")
        atoms.append((scores, p))
    masses = tuple(p for _, p in atoms)
    if sum(masses) != 1:
        raise ValueError("probabilities must sum to one")
    columns = tuple(zip(*(scores for scores, _ in atoms)))
    d = len(columns)
    eligible = n - m
    trees = [_Tree((F(0),) * d, F(0), F(0))]
    if eligible:
        trees.append(_Tree((F(1),) * d, F(1), F(0)))
    for remaining in range(1, n + 1):
        trees, max_work = _step(
            trees,
            columns,
            masses,
            c / U if remaining <= eligible else F(0),
            multiplier == "clipped",
            alpha if remaining >= eligible else None,
            max_work,
        )
    indexed = tuple(atoms)
    return JointOracle(
        tuple(
            JointPolicy(indexed, alpha, n, m, U, c, multiplier, tree)
            for tree in sorted(trees, key=lambda tree: tree.power)
        )
    )


@dataclass(frozen=True)
class UseBounds:
    """Bounds on the minimum mean paid use, with a feasible policy when known.

    upper=None indicates that even attainability of a power target is open.
    For a relative miss constraint, feasibility follows from optimality and
    the deadline always bounds expected use, even without a witness here.
    """

    lower: F
    upper: F | None
    allocation: Allocation | None


@dataclass(frozen=True)
class JointEnvelope:
    """Whole-cell and representative-cost bounds under the same public U."""

    cells: JointOracle
    representatives: JointOracle | None

    @property
    def power(self) -> tuple[F, F]:
        return (
            self.cells.power,
            self.representatives.power if self.representatives else F(1),
        )

    @property
    def miss(self) -> tuple[F, F]:
        low, high = self.power
        return 1 - high, 1 - low

    def _use(self, low, high, randomized, relative):
        if type(randomized) is not bool:
            raise ValueError("expected a boolean randomized flag")
        root = self.cells.optimum
        if self.representatives is None:
            lower = F(min(root.n, root.m + 1))
        else:
            lower = self.representatives.for_power(
                low, randomized=randomized
            ).mean_labels
        if high > self.cells.power:
            return UseBounds(lower, F(root.n) if relative else None, None)
        policy = self.cells.for_power(high, randomized=randomized)
        return UseBounds(lower, policy.mean_labels, policy)

    def for_power(self, minimum, *, randomized=False) -> UseBounds:
        target = as_fraction(minimum)
        if not 0 <= target <= self.power[1]:
            raise ValueError("requested power is negative or unattainable")
        return self._use(target, target, randomized, False)

    def for_miss_ratio(self, factor, *, randomized=False) -> UseBounds:
        factor = as_fraction(factor)
        if factor < 1:
            raise ValueError("a relative miss allowance must be at least one")
        low, high = self.miss
        return self._use(
            max(F(0), 1 - factor * high), max(F(0), 1 - factor * low), randomized, True
        )


def _budgeted_vector(values, remaining):
    result = []
    for value in ordered(values):
        if len(result) >= remaining:
            raise WorkLimitExceeded("cost certificate exceeds max_work")
        result.append(as_fraction(value))
    return tuple(result)


def joint_cover(
    law, *, n, alpha, U, c, m=0, multiplier="raw", max_work=2_000_000
) -> JointEnvelope:
    """Price an externally certified cover of an arbitrary compact cost family.

    A row is (cell upper scores, attainable representative scores, mass)
    for one observable symbol of the finite iid law. Both vectors use
    persistent column identities. Use empty representative vectors when no
    feasible points are available. In that case the power upper bound is one.

    Each representative must be dominated by the same cell across all
    symbols. This necessary check cannot establish actual cost coverage,
    the upper scores, or representative feasibility. The caller certifies
    these externally. max_work guards certificate checks and each finite
    pricing recursion separately.
    """
    if type(max_work) is not int or max_work <= 0:
        raise ValueError("max_work must be a positive integer")
    U = as_fraction(U)
    if U <= 0:
        raise ValueError("expected a positive U")
    strict = []
    relaxed = []
    budget = max_work
    for row in ordered(law):
        high, observed, mass = ordered(row)
        upper = _budgeted_vector(high, budget)
        reps = _budgeted_vector(observed, budget - len(upper))
        if not upper or (
            strict
            and (len(upper) != len(strict[0][0]) or len(reps) != len(relaxed[0][0]))
        ):
            raise ValueError("expected nonempty cells and consistent column counts")
        budget -= len(upper) + len(reps) + len(upper) * len(reps)
        if budget < 0:
            raise WorkLimitExceeded("cost certificate exceeds max_work")
        p = as_fraction(mass)
        if max(upper) > U or not 0 < p <= 1:
            raise ValueError("require upper scores <= U and positive symbol masses")
        strict.append((upper, p))
        relaxed.append((reps, p))
    if not strict or sum(p for _, p in strict) != 1:
        raise ValueError("probabilities must sum to one")
    # A different dominating column at each symbol could conceal a cost
    # whose entire score vector lies outside every persistent cell.
    size = len(relaxed[0][0])
    for j in range(size):
        if not any(
            all(r[j] <= h[i] for (h, _), (r, _) in zip(strict, relaxed))
            for i in range(len(strict[0][0]))
        ):
            raise ValueError("representative has no common dominating cell")
    args = dict(
        n=n, alpha=alpha, U=U, c=c, multiplier=multiplier, m=m, max_work=max_work
    )
    return JointEnvelope(
        joint_deadline(strict, **args),
        joint_deadline(relaxed, **args) if size else None,
    )


def _grid(interval, parts):
    left, right = interval
    if left == right:
        return (left,)
    return tuple(left + (right - left) * F(i, 2 * parts) for i in range(2 * parts + 1))


def joint_continuum(
    model,
    law,
    *,
    parts,
    n,
    alpha,
    c,
    multiplier="raw",
    m=0,
    full_rectangle=False,
    max_work=2_000_000,
) -> JointEnvelope:
    """Enclose the optimum over a continuum at a finite known observation law.

    Each atom is (feature vector, response, positive probability) in fixed
    symbol order. The conservative account uses the largest score of each
    persistent cell on that symbol. The relaxation uses actual costs at
    all cell corners and midpoints of each axis, under the same U.

    A segment is a full attainable image. For an OffsetRectangle the default
    treats the box as an outer cover only, giving a trivial upper power
    bound. Pass full_rectangle=True only for the full declared rectangle.
    max_work limits cell preparation and each finite optimization separately.
    """
    if type(parts) is not int or parts < 1 or type(max_work) is not int or max_work < 1:
        raise ValueError("positive integer parts and max_work required")
    if type(full_rectangle) is not bool:
        raise ValueError("full_rectangle must be a boolean")
    if isinstance(model, ExactSegment):
        if full_rectangle:
            raise ValueError("full_rectangle applies only to offset rectangles")
        reps = True
        count = 2 * parts + 1
    elif isinstance(model, OffsetRectangle):
        reps = full_rectangle
        axes = (model.candidate_offsets, model.baseline_offsets)
        count = (2 * parts + 1 if reps else parts) ** sum(a < b for a, b in axes)
    else:
        raise TypeError("expected an ExactSegment or OffsetRectangle")
    atoms = _items(law)
    if not atoms:
        raise ValueError("empty observation law")
    if count * len(atoms) > max_work:
        raise WorkLimitExceeded("cost cover exceeds max_work")
    if isinstance(model, ExactSegment):
        grid = _grid((F(0), F(1)), parts)
    elif reps:
        grid = tuple(product(*(_grid(pair, parts) for pair in axes)))
    strict = []
    relaxed = []
    for atom in atoms:
        x, y, probability = _items(atom)
        x = _vector(x, len(model.candidate))
        y = as_fraction(y)
        if isinstance(model, ExactSegment):
            curve = model.curve(x, y)
            worst = tuple(
                -model.U * curve.bounds(F(i, parts), F(i + 1, parts))[0]
                for i in range(parts)
            )
            samples = tuple(-model.U * curve(t) for t in grid)
        else:
            worst = tuple(hi for _, hi in model.score_cells(x, y, parts))
            if reps:
                a, b = _dot(x, model.candidate) - y, _dot(x, model.baseline) - y
                samples = tuple(
                    (a + u) ** 2 - (1 + model.epsilon) * (b + v) ** 2 for u, v in grid
                )
        strict.append((worst, probability))
        if reps:
            relaxed.append((samples, probability))
    args = dict(
        n=n, alpha=alpha, U=model.U, c=c, multiplier=multiplier, m=m, max_work=max_work
    )
    cells = joint_deadline(strict, **args)
    representatives = joint_deadline(relaxed, **args) if reps else None
    return JointEnvelope(cells, representatives)
