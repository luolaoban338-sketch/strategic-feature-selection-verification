# Strategic risk certification after model selection

**Implementation note for the English research manuscript and proof companion**
The reference procedure is the single historical account on page 9 of *Certifying risk in strategic regression*. The verification command uses that account by default. The older portfolio in `evalues.py` is retained for reproducibility.

## Reproduce the checks

Use Python 3.10 or later and the packages in [requirements-advanced.txt](../requirements-advanced.txt). The [algorithm guide](ALGORITHMS.md) covers the additional comparators, their information requirements and the Lean replay. Run from the repository root. In PowerShell,

```powershell
python -B scripts/verify.py
$env:PYTHONPATH = "src"
python -B -m strategic_rc examples/segment.json examples/pairs.jsonl
```

The first command checks the public file manifest and saved Lean evidence, then runs deterministic tests. The second example uses four specified pairs. Its two cost intervals clear the threshold at different looks. The joint upper p-value is `"1/2"` and the first certified joint decision occurs at the fourth pair. This is a hand calculation for the interface. Its parameters carry no recommendation for data analysis.

## Lock the verification problem

Fix the preprocessing, deployment coefficients, feature domain, order of candidates, cost set, error levels, pilot size and deadline before the first verification pair. The conditional iid assumption concerns the stream **after** selection. A fixed order through different strata can violate it. Do not choose the next stake after seeing the current feature. The software cannot establish independence, cost coverage or support bounds from the observed rows.

For inverse cost matrix $G$, predictor $b$ and baseline $b_0$, the score in all new APIs is the **unnormalized** loss difference

$$
f_G(x;b)=x^\top b+b^\top G b,\qquad
Z=(f_G(X;b)-Y)^2-(1+\epsilon)(f_G(X;b_0)-Y)^2.
$$

Both predictors use the same $G$. The closed local null is $\mathbb E Z\ge 0$. Approval over a family of costs requires a crossing at every cost. A finite baseline mean squared error is needed for the comparison of finite risks. For an unbounded response the one-sided score cap still follows from a known bound on the prediction difference.

The command accepts a JSON lock and a JSON Lines stream. Each line holds one `[feature_vector, response]` pair, except in score mode where it holds one scalar. Numbers written as decimals are read exactly. In Python use integers, decimal strings or `Fraction` for verification inputs. A malformed paid row invalidates the run. Discarding it and proceeding would change the sampling law.

| Lock field | Meaning |
|---|---|
| `design` | `n` total paid rows, `m` initial rows with no bet, `alpha` false approval level, `beta` target miss probability, `c` working cap constant, optional `digits` for arithmetic resolution |
| `mode="scores"` | `model` contains the precommitted positive upper bound `U`. Declare `"score_convention": "raw_contrast"` at the top level for scalar files. The programmatic `run` interface defaults to that convention. |
| `update` | Optional on scalar and finite family locks. Select `ons`, `ons_raw` or `empirical_bernstein` as in the [Stage I guide](STAGE_ONE.md). The default is the historical account. |
| `mode="family"` | `model` contains `baseline`, ordered `candidates`, `epsilon`, `lower`, `upper`, a nonempty list of PSD matrices `costs` and `procedure`. Use `holm`, `fixed_sequence`, `e_holm` or `fallback` with the latter requiring `weights` and `transfers`. |
| `mode="segment_family"` | Replace `costs` in the family model with `start`, `end` and `parts`. Each candidate monitors the entire shared segment under the historical rule. |
| `mode="segment"` | `model` contains `parts` and `parameters` as in [the example](../examples/segment.json). All convex combinations of both endpoint matrices are covered |
| `mode="rectangle"` | Replace the segment endpoints by `candidate_offsets` and `baseline_offsets`, each a closed interval enclosing the corresponding quadratic form. `parts` applies per varying coordinate. Set `model.full_rectangle=true` only for a full rectangular target. |
| `raw=true` | Remove lower clipping with the same pilot and historical stakes. The default is false |

Local approvals use `pvalue_upper`. The family rule `e_holm` uses simultaneous lower capital bounds instead. An `unresolved` result indicates that the enclosure straddles the decision threshold. A negative result does not prove unsafety. When `done` is false the stream ended before the stopping rule did. Family decisions use zero-based indices. Only `approved_indices` identifies family approvals. Do not pool approvals across different policies, caps, levels or locks.

## Map from theory to code

| Result | Implementation | Interpretation |
|---|---|---|
| Proposition 1, pp. 2–5 | [bias.py](../src/strategic_rc/bias.py) | Population shift, strict sign reversal, exact triple-median target for a finite law, and grouped sample statistic. Equality of the limiting contrast to zero leaves the decision open |
| Strategic selection | [selection.py](../src/strategic_rc/selection.py), [search.py](../src/strategic_rc/search.py), [exact.py](../src/strategic_rc/exact.py) | `select_segment` minimizes validation loss over the supplied subset and penalty grid, using both endpoints for worst individual MSE. It locks the exact binary values of the selected coefficients. Certification evaluates the full paired contrast over the segment |
| Theorem 1, pp. 6–8 | [sequential.py](../src/strategic_rc/sequential.py), [family.py](../src/strategic_rc/family.py) | Fresh rows, closed cap, optional predictable actions, running maxima including initial wealth, fixed sequence or repeated Holm |
| Theorem 2, pp. 9–14 | [history.py](../src/strategic_rc/history.py), [power.py](../src/strategic_rc/power.py) | Past truncated squares, detection constants, variance threshold and sufficient and necessary budget bounds |
| Raw comparison and stopping, pp. 29–37 | [finite_law.py](../src/strategic_rc/finite_law.py), [oracle.py](../src/strategic_rc/oracle.py) | Exact probability mass on finite trees, bounds on first passage and paid rows, Bellman optimization over a continuous stake interval for a known finite law |
| Shared costs, p. 38 and companion pp. 298–300 | [continuum.py](../src/strategic_rc/continuum.py) | Whole-cell enclosures of the original costwise historical accounts. A coarse partition can delay a decision |

### Historical and raw accounts

```python
from fractions import Fraction as F
from strategic_rc.history import Design
from strategic_rc.sequential import verify_scores

design = Design(n=8, m=2, alpha=F(1, 4), beta=F(1, 5), c=F(1, 2))
scores = (0, 0, -5, -5)
decision = verify_scores(design, 1, scores)
matched = verify_scores(design, 1, scores, raw=True)
immediate = verify_scores(design, 1, scores, raw=True,
                          policy=lambda past: past.cap / past.design.n)
```

A custom policy receives `Past(design, U, scores)` before each observation, including the first. It may return a stake, or a `Bet(stake, clip)` for Theorem 1. Zero is legal. A custom policy specifies its own waiting schedule. It must use only previously available information. The historical account uses a paid pilot and never consults the unknown moment or gap. Its same-stake raw comparator dominates it pathwise. Performance against a specified static stake does not establish superiority over all raw strategies.

For finite costs, `FamilyVerifier` uses one simultaneous upper bound per candidate. All accounts see the same paid rows. Fixed sequence, Holm and fallback receive the maximum running p-value over costs. The closed mean procedure uses the minimum simultaneous current capital instead. See the [family rules](STAGE_ONE.md#cost-and-family-decisions) for level allocation and graph requirements. The finite design splits the miss target across candidate–cost pairs. A union bound gives simultaneous local detection when every required alternative satisfies its gap condition. Transferring that event to approval requires a separate implication for the chosen rule. Custom callbacks must use only information available before each row.

### Planning and known-law benchmarks

```python
from fractions import Fraction as F
from strategic_rc.history import Design
from strategic_rc.power import detection_bounds
from strategic_rc.finite_law import compare_deadline

design = Design(n=8, m=2, alpha=F(1, 4), beta=F(1, 5), c=F(1, 2))
bound = detection_bounds(n=design.n, m=design.m, alpha=design.alpha,
                         beta=design.beta, c=design.c, U=1, p=2, sigma=4)
small = Design(3, 1, F(1, 4), F(1, 5))
result = compare_deadline(small, 1, [(-8, F(1, 3)), (1, F(2, 3))])
```

`standard_gap` and `refined_gap` are sufficient thresholds. The supplied norm bound is for the **score**, including its mean. The inverse power `s` appears only in the analysis. The local converse returns a missing moment term outside the stated witness regime. The planning functions use rounded Decimal arithmetic. They do not decide approval.

`compare_deadline` enumerates the full finite iid tree, charging the full budget on a miss. `optimal_deadline` also gives a feedback policy for a supplied finite law. Its allowed stake interval includes zero, its cap and every intermediate value. The value function is a step function of the remaining target multiplier. Its breakpoints propagate through affine factors and the clipping plateau. Endpoints and intersections suffice to maximize the lower envelope of the attained constraints. The three reported optimum probabilities use clipped and raw betting after the same pilot, and raw betting from the first row. Both exact routines raise `WorkLimitExceeded` when the declared work bound is too small. They do not estimate the unknown law or evaluate the general asymptotic expansions.

## Arithmetic and power

Split the miss allowance equally among the three failure events. Set $\beta_\star=\beta/3$, $L=-\log(\alpha\beta_\star)=\log(3/(\alpha\beta))$, $R=\mathrm{e}L$ and $b=c/U$.

At each active draw $t>m$, choose the largest $\lambda\in[0,b]$ satisfying

$$
\sum_{i<t}\min\{(\lambda Z_i)^2,1\}\le R.
$$

For each possible number of saturated terms, discarding the largest absolute scores minimizes the remaining squared norm. The implementation keeps the total squared norm and the largest required terms. At a given radius $r$, let $S_i$ be the remaining sum of squares after discarding $i<r$ terms. For $S_i>0$, the candidate squared stake is $\min\{b^2,(r-i)/S_i\}$. The cap applies when the number of nonzero terms is at most $r$. Once discarding a term stops increasing the ratio, the next smaller term cannot increase it either. This gives the same maximum as the subset representation in the companion.

Rational series with tail bounds enclose $R$. Integer square roots enclose each stake. After every multiplication the lower wealth rounds down and the upper wealth rounds up on a fixed rational grid in each binary scale interval. Both rounding maps are increasing. Consequently the raw and clipped accounts retain their order even at the numerical boundary.

### Sufficient local precision

The following bound explains `Design.precision_sufficient`. Let $[\ell,h]$ enclose $R$, set $j=\lfloor h\rfloor$ and let $\eta=2^{-(4d+4)}$ be the relative rounding bound for `digits` $=d$ in `history.py`. Suppose $\ell>j$. Both radii then allow the same discard counts. For each $i\le j$,

$$
\sqrt{\frac{h-i}{\ell-i}}\le 1+\frac{h-\ell}{2(\ell-j)}.
$$

Taking the maximum, imposing the common cap and including square-root rounding gives an upper-to-lower stake ratio of at most

$$
r_\lambda=\left(1+\frac{h-\ell}{2(\ell-j)}\right)\frac{1+\eta}{1-\eta}.
$$

For a negative score the exact factor divided by its lower enclosure is at most $r_\lambda$, including on the clipping plateau. For a nonnegative score the denominator is at least $1-c$ and the difference is at most $c(r_\lambda-1)$. Including product rounding gives the per-draw bound $1+v$ with

$$
v=\frac{1+\max\{1,c/(1-c)\}(r_\lambda-1)}{1-\eta}-1.
$$

Write $k=n-m$ and $A=3-2\alpha$. If $kvA\le 2(1-\alpha)$, the accumulated ratio satisfies

$$
(1+v)^k\le\frac{1}{1-kv}\le A.
$$

A software miss then implies that exact terminal wealth is below $A/\alpha$. In the bracket proof each of the two scale failures costs at most $\alpha\beta_\star$. At inverse power $s$ the wealth failure on the bracket costs at most $A^s\beta_\star$. Since $0<s\le 1$ and $A\ge 1$, the total is at most $(2\alpha+A^s)\beta_\star\le 3\beta_\star=\beta$. Thus this arithmetic check suffices to preserve the manuscript's local power implication under its original assumptions. It is separate from checking the population gap. Failure of the precision check leaves the one-sided approval guarantee intact.

### Continuous costs

The implementation bounds entire closed cells directly. This is a sufficient evaluation of the original history rule. For every observed score interval, use the minimum and maximum attainable absolute scores to enclose the next stake by coordinatewise monotonicity. Bound the product of stake and score on their rectangle, then propagate positive factors, wealth and running peaks. The minimum of the cellwise lower peaks is a lower bound on the worst running peak over all costs. It permits different costs to cross on different draws and includes interior extrema missed by endpoint checks.

For a full image, write $L_j,H_j$ for the lower and upper peak bounds in cell $j$. Then the worst p-value is between $1/\min_j H_j$ and $1/\min_j L_j$. For a nonempty unknown subset of an outer rectangle the upper p-value remains valid. The general lower bound becomes $1/\max_j H_j$ because every feasible point has peak at most $\max_j H_j$. A nondegenerate rectangle defaults to `scope="outer_rectangle"` and `margin_resolved=null`. Only declare `full_rectangle=true` if the entire rectangle is the target. A nonempty subset of a singleton equals the singleton.

For a full image `margin_resolved` checks whether the realized lower to upper peak ratio is at least $\beta_\star$. A local precision check alone gives no uniform guarantee on the cell approximation. General compact images require additional access to their geometry.

## Scope of verification

The tests use fixed algebraic inputs. They include direct evaluation of the original constraint, independent high-precision bisection, exhaustive null trees, separate prices for binary success events, an interior-cost failure, and exact threshold ties. The Lean declaration `StrategicRisk.finite_detection` concerns the mathematical historical process. The numerical transfer argument above, the Python implementation and the known-law solver have separate checks. No external data, fitted research results or empirical performance comparisons are part of this release.
