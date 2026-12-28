"""Predictable proposals for the reference account and the earlier portfolio.

PredictableUpdate works with raw Z via sequential.Account. The legacy
Plan/Verifier API below it takes normalized gains S = -Z/U.

A stream has one persistent coordinate per cost or cost cell. For cells, pass
bounds valid for EVERY cost in the cell. Coordinate identities must never be
reassigned midstream. The lock includes domain, normalization and cover.
"""
from collections.abc import Mapping, Set
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt

from .exact import SegmentCover, as_fraction, as_gain
from .history import Design, _log_interval, _log2_floor, _outward, _precision, _root

ONS_PRIOR_WEIGHT = 16


@dataclass(frozen=True)
class PredictableUpdate:
    """Lock one optional proposal. Each account owns its own running state.

    The historical maximizer remains the default when this option is absent.
    Setting pilot=0 permits immediate play, including the raw comparator.
    'ons' learns the clipped log multiplier even on a matched raw path.
    'ons_raw' learns the unclipped log multiplier on a raw account.
    proxy_sd is an optional positive validation SD in units of Z/U, locked
    before the first observation. The paid pilot still counts toward n.
    """

    rule: str
    pilot: int | None = None
    eta: F | None = None
    proxy_sd: F | None = None

    def __post_init__(self):
        if self.rule not in ("ons", "ons_raw", "empirical_bernstein"):
            raise ValueError("unknown predictable update")
        if self.pilot is not None and (type(self.pilot) is not int or self.pilot < 0):
            raise ValueError("pilot must count paid observations")
        if self.eta is not None:
            if self.rule == "empirical_bernstein" or as_fraction(self.eta) <= 0:
                raise ValueError("eta is a positive ONS step size")
            object.__setattr__(self, "eta", as_fraction(self.eta))
        if self.proxy_sd is not None:
            sd = as_fraction(self.proxy_sd)
            if sd <= 0:
                raise ValueError("positive finite proxy SD required")
            object.__setattr__(self, "proxy_sd", sd)

    def bind(self, design: Design, U, raw):
        if self.rule == "ons_raw" and not raw:
            raise ValueError("ons_raw requires the raw multiplier")
        return _RunningUpdate(self, design, U)


class _RunningUpdate:
    def __init__(self, spec, design, U):
        self.spec, self.U, self.c = spec, U, design.c
        self.m = design.m if spec.pilot is None else spec.pilot
        if self.m >= design.n:
            raise ValueError("pilot must leave an active draw")
        self.k, self.bits = design.n - self.m, _precision(design.digits)
        self.a, self.curvature = self.c / 2, F(1)
        self.t, self.total, self.residuals = 0, F(0), F(1)
        if spec.proxy_sd is not None:
            from .baselines import direct_plan
            self.k = design.n
            self.a = min(self.c, direct_plan(self.k, spec.proxy_sd, alpha=design.alpha).static)
            self.residuals = spec.proxy_sd**2
            # The rational update stores squared norms.
            self.curvature = max(ONS_PRIOR_WEIGHT*self.residuals/(1-self.a)**2, F(1,10**12))
        if spec.rule == "empirical_bernstein":
            ratio = 1 / design.alpha
            e = _log2_floor(ratio)
            low = _log_interval(ratio / (1 << e), self.bits)[0]
            low += e * _log_interval(F(2), self.bits)[0]
            self.D = max(low, 1 - design.alpha)

    def stake(self):
        if self.t < self.m:
            return F(0)
        if self.spec.rule == "empirical_bernstein":
            if self.t == 0 and self.spec.proxy_sd is not None:
                return self.a / self.U
            v = self.residuals / (1 + self.t)
            return min(self.c, _root(2 * self.D / (self.k * v), self.bits)[0]) / self.U
        return self.a / self.U

    def add(self, z):
        x = z / self.U
        if self.spec.rule == "empirical_bernstein":
            prediction = self.total / self.t if self.t else F(0)
            self.residuals += (x - prediction) ** 2
            self.total += x
        else:
            # During the paid pilot only the simulated action is updated.
            # At the clipping kink use the derivative from the active side.
            ax = self.a * x
            g = -x / (1 - ax) if self.spec.rule == "ons_raw" or ax >= -1 else F(0)
            self.curvature = _outward(self.curvature + g * g, self.bits, True)
            step = (self.spec.eta or F(1)) * g / self.curvature
            projected = min(self.c, max(F(0), self.a + step))
            self.a = _outward(projected, self.bits, False) if 0 < projected < self.c else projected
        self.t += 1


def _ordered(values):
    """Preserve lazy row access and reject ambiguous coordinate containers."""
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping, Set)):
        raise ValueError("Expected ordered observations or coordinates")
    try:
        items = iter(values)
    except TypeError as exc:
        raise ValueError("Expected an ordered iterable") from exc
    yield from items


def _ceil_log2(x):
    k = max(0, x.numerator.bit_length() - x.denominator.bit_length())
    return k + int(2**k < x)


def _positive_count(x):
    if type(x) is not int or x <= 0:
        raise ValueError("Expected a positive integer")
    return x


@dataclass(frozen=True)
class Plan:
    budget: int
    alpha: F = F(1, 20)
    mode: str = "anytime"
    static: F | None = None

    def __post_init__(self):
        _positive_count(self.budget)
        if self.mode not in ("anytime", "fixed", "pair", "open"):
            raise ValueError("Unknown monitoring convention")
        if self.ordinary < 2:
            raise ValueError("At least two ordinary rows required")
        a = as_fraction(self.alpha)
        if not 0 < a < 1:
            raise ValueError("alpha must be in (0,1)")
        object.__setattr__(self, "alpha", a)
        if self.static is not None:
            b = as_fraction(self.static)
            if not 0 <= b < 1:
                raise ValueError("Raw static fraction must be in [0,1)")
            object.__setattr__(self, "static", b)

    @property
    def ordinary(self):
        return self.budget - 2 * (self.mode == "pair")

    @property
    def half(self):
        return self.ordinary // 2

    @property
    def mesh(self):
        return max(3, _ceil_log2(1 / self.alpha))

    @property
    def cap(self):
        return max(2, self.mesh - 3)

    @property
    def base(self):
        return 1 + _ceil_log2(32 / self.alpha)

    @property
    def resolution(self):
        """At least 4 sqrt(m) cells per chart and growing with H."""
        return max(self.mesh, isqrt(16*self.half-1)+1)

    def cover(self, segment, *, parts=None, scale="auto"):
        """Freeze before labels. Explicit parts override the rate-based default."""
        return SegmentCover(segment, self.resolution if parts is None else parts, scale)


def _dictionary(plan):
    """Return weights, initial fractions and checkpoint levels (0 = fixed)."""
    if plan.static is not None:
        return ((F(1), plan.static, 0),)
    terms = [(F(1, 8), F(19, 20 * 2**j), 0) for j in range(7)]
    k = plan.mesh
    terms.extend((F(1, 16*(k-1)), F(j, k), 0) for j in range(1, k))
    level, mass = plan.base, F(1, 32)
    # Once 11L/4 >= m all remaining grids always select 1/2.
    while 11 * level < 4 * plan.half:
        terms.append((mass, F(1, 2*plan.half), level))
        mass /= 2
        level *= 2
    terms.append((2*mass, F(1, 2*plan.half), level))
    return tuple(terms)


def _choose(envelope, level):
    if 11*level >= 4*len(envelope):
        return F(1, 2)

    def admissible(j):
        a = F(1, 2**j)
        return 4*sum(min(F(1), a*x)**2 for x in envelope) <= 11*level

    left, right = 0, 1
    while not admissible(right):
        left, right = right, 2*right
    while right - left > 1:
        mid = (left + right) // 2
        if admissible(mid):
            right = mid
        else:
            left = mid
    return F(1, 2**right)


@dataclass(frozen=True)
class State:
    """Snapshot of the locked monitoring rule.

    evidence is the current minimum wealth on ordinary rows. During the final
    pair it is a calibrated decision statistic that need not be an e-value.
    Use pvalue for the predeclared familywise tests. In fixed mode pvalue
    remains one before the terminal review, even if evidence is large.
    """

    labels: int
    evidence: F
    pvalue: F
    approved: bool
    done: bool


@dataclass(frozen=True)
class _Book:
    accounts: tuple
    cash: F = F(0)

    @property
    def wealth(self):
        return sum(self.accounts, self.cash)

    def amount(self, bets):
        if len(bets) != len(self.accounts):
            raise ArithmeticError("Mismatched accounts and fractions")
        return sum((x*a for x, a in zip(self.accounts, bets)), F(0))

    def split_last_core(self):
        """Finance a new account from half of core j=6, preserving wealth."""
        half = self.accounts[6]/2
        return _Book(self.accounts[:6]+(half,)+self.accounts[7:]+(half,), self.cash)

    def pay(self, s, bets, cap):
        if cap is None:  # One static, raw account.
            return _Book((self.wealth*(1 + bets[0]*s),))
        # The aggregate dollar bet is committed before receiving s.
        old = self.wealth
        total = min(old + s*self.amount(bets), cap*old)
        amounts = tuple(x*min(1+a*s, cap) for x, a in zip(self.accounts, bets))
        cash = total - sum(amounts)
        if cash < 0:
            raise ArithmeticError("Infeasible account allocation")
        return _Book(amounts, cash)


class Verifier:
    """Single-use reference implementation with exact rational wealth.

    Open mode keeps the checkpoint planned by budget and has no deadline.
    After row N+2**j a new fraction 2**(-7-j) is funded for later rows.
    This extension applies only to the adaptive portfolio.
    Pass exact integers, Fraction objects or decimal strings. pvalue is always
    conservative for the selected monitoring convention, including at a stop.
    """
    def __init__(self, plan, coordinates=1):
        self._plan = plan
        accounts, self._bets, self._levels = zip(*_dictionary(plan))
        if sum(accounts) != 1:
            raise ArithmeticError("Capital allocation does not sum to one")
        self._books = tuple(_Book(accounts) for _ in range(_positive_count(coordinates)))
        self._history = []
        self._first = None
        self._state = State(0, F(1), F(1), False, False)

    @property
    def plan(self):
        return self._plan

    @property
    def state(self):
        return self._state

    @property
    def wealths(self):
        return tuple(b.wealth for b in self._books)

    @property
    def next_fractions(self):
        """Effective pre-observation fractions. Empty at a stop or in the pair."""
        if self.state.done or (self.plan.mode == "pair" and self.state.labels >= self.plan.ordinary):
            return ()
        return tuple(b.amount(self._bets)/b.wealth for b in self._books)

    @property
    def account_fractions(self):
        return self._bets

    def observe(self, scores):
        """Update one ordered row of exact scalar scores."""
        return self.observe_bounds((s, s) for s in _ordered(scores))

    def observe_bounds(self, bounds):
        """Update one row. An invalid row leaves the state unchanged.

        The caller must supply valid enclosures of persistent locked cells.
        For the optional final pair apply the same fixed row map twice to
        fresh i.i.d. pairs. A history-dependent pair map need not be valid.
        The power proof requires attained extrema and the exact envelope.
        """
        if self.state.done:
            raise RuntimeError("The decision is locked")
        values = []
        for cell in _ordered(bounds):
            lo, hi = _ordered(cell)
            values.append((as_gain(lo), as_gain(hi)))
            if len(values) > len(self._books):
                raise ValueError("Too many coordinates")
        if len(values) != len(self._books) or any(lo < -1 or hi < lo for lo, hi in values):
            raise ValueError("Invalid cover, score floor or interval")
        t, plan = self.state.labels + 1, self.plan
        if plan.mode == "pair" and t > plan.ordinary:
            b, v = min(self.wealths), 1 + min(lo for lo, _ in values)
            if self._first is None:
                self._first = v
                e = b*max(1, v)
            else:
                u = self._first
                e = b*max(1, u, u*v, v*(1+u)/2)
        else:
            cap = None if plan.static is not None else plan.cap
            self._books = tuple(book.pay(lo, self._bets, cap)
                                for book, (lo, _) in zip(self._books, values))
            e = min(self.wealths)
            if plan.static is None and t <= plan.half:
                self._history.append(max(max(abs(lo), abs(hi)) for lo, hi in values))
                if t == plan.half:
                    self._bets = tuple(_choose(self._history, level) if level else a
                                       for level, a in zip(self._levels, self._bets))
                    self._history.clear()
            extra = t - plan.ordinary
            if (plan.static is None and plan.mode == "open" and extra > 0
                    and extra & (extra-1) == 0):
                # The split is after payment. It cannot change today's evidence.
                self._books = tuple(book.split_last_core() for book in self._books)
                self._bets += (F(1, 2**(6+extra.bit_length())),)
        check = plan.mode != "fixed" or t == plan.budget
        p = min(self.state.pvalue, F(1)/e) if check else F(1)
        approved = p <= plan.alpha
        self._state = State(t, e, p, approved, approved or
                            (plan.mode != "open" and t == plan.budget))
        return self._state


def verify_segment(plan, segment, rows, *, parts=None, scale="auto"):
    """Consume (x,y) pairs lazily using a precommitted exact SegmentCover.

    The default resolution supports the finite radius and open limit.
    With parts fixed, a coarse partition can lose all power. Use parts=1
    and scale='common' to specify the original single-cell convention.
    """
    cover = plan.cover(segment, parts=parts, scale=scale)
    verifier = Verifier(plan, cover.coordinates)
    for row in _ordered(rows):
        x, y = _ordered(row)
        state = verifier.observe_bounds(cover.cells(x, y))
        if state.done:
            return state
    return verifier.state
