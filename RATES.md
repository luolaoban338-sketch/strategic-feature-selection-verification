# Rates of missed passage under a specified law

[Implementation](src/strategic_rc/rates.py) · [Independent checks](tests/test_rates.py) · [Precision and comparison checks](tests/test_rates_revision.py)

These routines analyze the account in the research note. They do not choose bets or authorize approval. The rate and expansion routines take a finite law of the unnormalized score, with negative mean and a positive probability of a positive score. Supply rational probabilities summing exactly to unity. Decimal strings and `Fraction` preserve their intended values. In numerical rate diagnostics floating inputs denote their exact stored numbers. A law estimated from observations needs its own error analysis.

## A comparison at a common deadline

```python
from fractions import Fraction as F
from strategic_rc.rates import (
    historical_rate, check_historical, check_raw, compare_intervals,
    dynamic_terms, joint_expansion,
)

law = [(-1, F(3, 4)), (1, F(1, 4))]
r = F(1)
proposal = historical_rate(law, r)
history = check_historical(law, r, proposal)
raw = check_raw(law, F(1, 5), U=1, c=F(1, 2))
assert compare_intervals(history, raw, pilot_ratio=r) == "historical"
assert compare_intervals(history, raw, pilot_ratio=r, immediate=True) == "raw"

local = dynamic_terms(law)
terms = local.log_miss_terms(n=100, alpha=F(1, 20))
joint = joint_expansion([((-1, -2), F(3, 4)), ((1, 2), F(1, 4))],
                        n=100, alpha=F(1, 20))
```

The limiting ratio `r` is the pilot size divided by the number of active draws. The first comparison gives both methods the same pilot. The second permits the specified raw fraction from the first observation. `compare_intervals` uses a strict separation of the two rational intervals. An overlap returns `unresolved`. The intervals carry the canonical finite score law, the type of rate and the relevant clock. The comparison requires the original exact limiting ratio and the same score law after merging duplicate atoms. Both `compare_intervals` and the numerical `proposal.compare` require a fixed-stake interval from `check_raw`. They reject deadline transforms, untagged scalars and mismatched laws. Keep the monitoring threshold common. Actual passage probabilities at a finite deadline can be compared separately by [finite path enumeration](src/strategic_rc/finite_law.py) where feasible.

## The historical exponent

The companion, pp. LXVII–LXXV, gives the infimum over finite lists and an equivalent scalar dual. An optimizer alone need not yield global evidence. The implementation searches for two independently checkable witnesses. `historical_rate` returns floating proposals. `check_historical` converts the proposed distributions and interval cover into rational bounds. The bounds rely on the variational identities in the companion. The checker ignores the reported floating objective values.

### Upper witness

Take a pilot law and active block laws on the original support. The checker converts their masses and durations to dyadic rationals, enforces unit sums, and recomputes the accumulated energy. It bounds the signed score integral from below using integer square roots. A strictly positive result makes the list feasible. The weighted sum of upper bounds on the relative entropies then bounds the historical exponent from above.

### Lower witness over the whole outer domain

Use $o,u$ for zero and unity, $d(y)=y+y$, and $s(y)=y\cdot y$. Rescaling the score by a positive constant leaves the primal score integral unchanged. Work with scores divided by their maximum absolute value. Write $b$ for the pilot energy and $x$ for the increase during betting. Set $a=\sqrt{b/(b+x)}$, which lies in $(o,u)$. For any $h\ge o$ choose the dual variable $q=h\sqrt{b+x}$. With the companion's transform $\mathcal K$ and inverse $\zeta$, put

$$
k(t)=d(t)\zeta(h/t,\xi),\qquad D(a)=\frac{\int_a^u k(t)\,dt}{s(a)} .
$$

The substitution $y=(b+x)s(t)$ turns the dual integral into $bD(a)$. If $D(a)\ge D_*$ throughout an interval, the companion's scalar objective there is at least

$$
r I_H(b/r)+\xi+bD_*\ \ge\ \xi-r\mathcal K(o,-D_*).
$$

The last inequality evaluates the pilot supremum at $-D_*$. This removes the unknown magnitude of the pilot energy. Each interval may use different dual inputs.

The checker takes a proposed height $k_t$ at every positive node $t$. It computes an upper bound $M$ on the maximum, over these nodes, of

$$
\sum_z P(z)\exp\left(\frac{hz+k_t s(z)/d(u)}{t}\right).
$$

Choosing $\xi=-\log M$ makes every proposed height a simultaneous lower bound. At the origin use $-d(h)/z_+$ with $z_+$ the smallest positive score. Indeed $\zeta(w,\xi)$ is bounded above by the smallest of the affine constraints from single nonzero atoms. Reducing each atom's allowed contribution to an equal share of the available positive mass gives a lower bound with the same slopes. The limiting slope is $-u/z_+$ as $w$ increases. This also gives the zero height when $h=o$.

Convexity of the log transform makes $\zeta$ concave in its first argument. Its perspective $k$ is concave too. The chords through the lower nodes therefore bound the entire integral from below. On a cell $[l,v]$ integrate the chord across $[a,v]$, then sum trapezoids on $[v,u]$. Dividing by $s(a)$ produces a quadratic in $u/a$. Evaluating the endpoints and any interior minimum gives a uniform $D_*$. An unbounded negative estimate can always be replaced at the rate level by the entropy lower bound $o$. The checker requires exact coverage from $o$ to $u$ and takes the least of the cell bounds.

### Precision and stopping

The rational verifier bounds the exponential by $(u-y/m)^{-m}$ for $y<m$, with upward rounding after every squaring. It encloses logarithms by range reduction and the positive series for twice the inverse hyperbolic tangent, including a geometric tail. It recomputes all weak inequalities in rational arithmetic. The initial witness search uses a damped Newton iteration, adaptive subdivision and midpoint quadrature. Convergence of this search is unnecessary for a valid enclosure. `panels` controls the number of integration panels, `cells` caps the outer subdivision and `tol` only requests early exit. Check the returned width. Ill-scaled or nearly degenerate laws may give a broad interval or raise an arithmetic error.

## Fixed and moving raw bets

`raw_rate` evaluates a one-dimensional transform numerically. `check_raw` evaluates an upper bound on the exponential moment at a proposed nonnegative tilt and a relative-entropy upper witness with nonnegative transformed mean. The upper witness follows from the entropy inequality for every nonnegative tilt. The rational implementation encloses the log gains and applies tangent inequalities for arbitrarily small positive stakes. A literal zero stake always misses.

For $v=\lambda Z$ the interval $[v,v/(1-v)]$ encloses $-\log(1-v)$ and its width is quadratic near zero. Intersect it with the logarithm series bounds, add the deadline shift if present and normalize all shifted gains by **one common positive scale**. This preserves the infimum over nonnegative tilts by a change of variable. The stake, products and scaling remain rational through this step. Thus a stake smaller than the smallest representable positive float can still be evaluated. There is no lower cutoff on positive stakes. If rounding would erase a required sign or distinction, the diagnostic raises an arithmetic error. Use `check_raw` for a rational interval.

Omit both `n` and `alpha` for the fixed positive stake exponent. Supplying both evaluates the moving-stake transform on p. LXXVI of the companion, including the barrier divided by the number of eligible draws. This is a large-deviation approximation to the finite-budget rate. Its numerical enclosure does not bound the first-passage approximation error.

## Dynamic optimum and joint costs

`dynamic_terms` solves the centered exponential tilt, then returns its strength, information, tilted variance, standardized scale, skew, squared projection residual and the coefficients $\Gamma,\xi$ on p. XXXVII of the research note. `log_miss_terms` returns the linear, square-root and logarithmic terms separately. The bounded remainder is unknown.

`joint_expansion` takes rows of simultaneous scores with their joint probabilities. It selects independent differences of observation rows by rational elimination. Their evaluations form coordinates on the score span modulo constants. The numerical tilt multiplies each coordinate vector before assigning cells. Closed grid cells have side equal to the reciprocal square root of the eligible budget. The floor and boundary test use exact integer squares for each supplied binary coordinate. Rounding in the fitted coordinates can still change boundary multiplicity. Optional half-open cells change the result by at most the dimension times the logarithm of two in exact arithmetic.

The calculation first subtracts the maximum leading value $H_N$ from all leading terms $B_N$, treating the numerical coefficients as exact dyadic values. Each occupied cell then contributes its largest $(B_N-H_N)+\Gamma\log N$. The log sum of the resulting exponentials is `relative_log_sum`. Dividing this value by $\log N$ gives `effective_gamma`. At large budgets `log_sum` and `leading` can round to the same float. Use the separately retained relative value for comparisons. Errors in the original numerical estimates of information and scale can still grow with the budget.

The joint routine covers a declared finite cost image. A finite grid in an unknown continuum does not establish full coverage. A single computed `effective_gamma` does not establish convergence. The companion gives examples with oscillating coefficients and alternating winners. The dynamic and joint expansion routines are numerical diagnostics. Only `check_raw` and `check_historical` return rational rate enclosures.

## Log losses at a finite deadline

`policy_log_loss` implements the comparison on pp. XXXV–XXXVI for the locked [feedback and composite policies](ALGORITHMS.md). It accepts an exact finite iid score law, including one-sided laws. It sums the probabilities of all paths including the paid pilot before taking logarithms. As in `policy_passage`, the policy sees the lock and the observations so far. Only the outer calculation and the two known-law optima use the supplied distribution. The executable policy receives credit for certified approvals.

Let $p$ be its miss probability, $v$ the minimum miss with the same eligible draws and multiplier, and $w$ the minimum miss with immediate raw betting on the full paid budget. Each minimum uses the full admissible stake interval. The level, score bound and cap stay fixed.

| Field | Quantity |
|---|---|
| `information` | $\log(p/v)$ |
| `clock_penalty` | $\log(v/w)$, including the multiplier difference if the first optimum clips |
| `total` | $\log(p/w)$ computed directly |

Each field holds the exact ratio and rational bounds on its natural logarithm when the denominator is positive. A positive numerator over zero gives positive infinity. Zero over zero gives `None`. The direct total can therefore be informative even when an intermediate ratio is undefined.

```python
from fractions import Fraction as F
from strategic_rc.rates import policy_log_loss

lock = '{"mode":"feedback","U":1,"design":{"n":2,"m":1,"alpha":0.5,"beta":0.25},"settings":{"pilot":1}}'
law = [(-10, F(1, 3)), (1, F(2, 3))]
result = policy_log_loss(lock, law)
assert result.information.ratio == result.clock_penalty.ratio == F(3, 2)
assert result.total.ratio == F(9, 4)
```

This short-budget example checks accounting. The pilot rule holds cash, the matched optimum can bet once, and the immediate raw optimum can bet twice. Enumeration and each oracle recursion have explicit work limits. A single finite-law comparison does not establish an asymptotic adaptation rate.
