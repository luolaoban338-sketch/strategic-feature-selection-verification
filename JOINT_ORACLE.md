# Joint power and the cost of earlier approval

This note accompanies the [finite-law optimizer](src/strategic_rc/joint_oracle.py) and its [independent checks](tests/test_joint_oracle.py). It concerns the known-law comparison on pages XXXVI–XXXVIII of the research note and the stopping objective on page CCCXLV of the companion. The implementation computes finite-deadline values. The asymptotic formula in the manuscript addresses a different question about the behavior of a sequence of deadlines.

## Inputs and decisions

One draw reveals a symbol with a known positive mass and the score at each cost. Draws are iid. The observable symbol is the index of the row in the supplied law. Use distinct indices for equal score vectors only when the observation distinguishes those outcomes. Every cost may use the full observed history. The accounts use the same multiplier type, upper bound, level and cap. Each account has its own budget-dependent predictable action in the full closed stake interval.

A decision requires every cost to have crossed, possibly on different draws. The program charges all pilot rows and every row through the final required hit, or the entire deadline on a miss. Early abandonment on paths unlikely to succeed is excluded by this definition of sample use. The pilot has zero stakes. Its observed symbols can affect later bets even in a deterministic policy.

```python
from fractions import Fraction as F
from strategic_rc.joint_oracle import joint_deadline

law = [((-2, 1), F(1, 2)), ((1, -2), F(1, 2))]
r = joint_deadline(law, n=2, alpha=F(1, 2), U=1, c=F(1, 2))
assert r.power == F(1, 4)
assert r.mean_labels == 2
stakes_before_first_draw = r.optimum.feedback(())
stakes_after_first_symbol = r.optimum.feedback((0,))
```

The result stores the nondominated deterministic policies in increasing order of power. Its optimum minimizes expected use among the maximizers of joint power. Feedback returns the next fractions from a past sequence of symbol indices. It returns an empty tuple upon stopping and rejects a history extending past a stop. Lock a single policy or draw the independent mixture component before verification. These calculations require the supplied law. They do not fit one to verification data.

```python
from fractions import Fraction as F
from strategic_rc.joint_oracle import joint_deadline

trade = [((-1,), F(1, 5)), ((-2,), F(3, 10)), ((1,), F(1, 2))]
r = joint_deadline(trade, n=2, alpha=F(2, 3), U=1, c=F(1, 2))
fixed = r.for_power(F(21, 40))
mix = r.for_miss_ratio(F(19, 18), randomized=True)
assert fixed.mean_labels == F(17, 10)
assert (mix.power, mix.mean_labels) == (F(21, 40), F(8, 5))
```

A relative miss allowance bounds the miss probability by a specified multiple of the optimal miss. If the latter vanishes, any finite multiple still requires certain success. The returned choices are pairs of probability and complete policy. With randomization disabled there is a single choice. The same solver with a single cost supplies a local stopping frontier.

## Backward pricing

Write $o$ and $u$ for zero and unity, and $d(w)=w+w$. Capitals are measured in target units. At a single cost suppose that matching a chosen joint stopping tree requires child capitals $r_i$ on symbols $i$. Let $b=c/U$ and denote parent capital by $w$. With dollar stake $x$, the parent must satisfy

$$
o\le x\le bw,\qquad w-xz_i\ge r_i.
$$

Clipping adds $d(w)\ge r_i$ for each symbol. For a negative score put $a_i=-z_i$. For $w\ge o$ the linear constraints imply

$$
\begin{aligned}
 w&\ge r_j &&(z_j\ge o),\\
 (u+ba_i)w&\ge r_i &&(z_i<o),\\
 (a_i+z_j)w&\ge z_j r_i+a_i r_j &&(z_i<o,\ z_j\ge o).
\end{aligned}
$$

These bounds and the possible clipping floors suffice. Indeed, take

$$
 x=\max\big(\{o\}\cup\{(r_i-w)/a_i:z_i<o\}\big).
$$

The second row gives the cap. The first and third give feasibility for every nonnegative score. Each negative-score constraint follows from the definition of the maximum. Thus the largest capital lower bound is the exact price. Use $x/w$ as the stake at positive price and zero at zero price. At a pilot step the required capital is simply the largest child requirement.

## Why the frontier recovers actual passage

A tree prescribes a set of prefixes at which all costs must have cleared the threshold. Its leaves are joint successes or deadline failures. A success can be funded with unit capital at each cost. A failure requires zero. At a continuation node choose one child tree for each symbol. Weight its child powers and remaining times by the given symbol masses, charging the current draw once. Price this common tree separately at every cost. Each parent fraction is fixed before the symbol. Any surplus relative to the required capital preserves feasibility, because each factor is positive and the stake is a fraction of capital. A cost that has reached its target can wait at zero stake. Every later requirement is at most unity.

Keep a tree if its prices, power and mean time are undominated. A tree with no larger required capital at any cost, no smaller power and no longer expected duration can replace another in any parent, by monotonicity of the pricing constraints. At the beginning of eligible betting and throughout the pilot the available capital is fixed at $\alpha$ at every cost. There it suffices to retain affordable trees and compare their power and duration.

Every predictable deterministic strategy on the finite observation tree defines its actual successful stopping prefixes. Freeze accounts after crossing. The backward equations then price the resulting tree at no more than the strategy's initial capital. Conversely each affordable tree gives stakes that succeed on at least its prescribed prefixes, possibly even earlier. A strict improvement in either objective at a nondominated root would itself induce an affordable tree dominating that root. Thus the reported root values are exact for actual passage. Equality at the target counts as success.

Conditioning on an independent seed yields a deterministic tree. Consequently achievable mean power and paid use under arbitrary independent randomization are convex combinations of deterministic outcomes. On the lower convex hull of the nondominated frontier a mixture of at most two policies attains the least expected use at any feasible power requirement.

## An arbitrary compact family with a supplied certificate

Use `joint_cover` for a finite known observation law when the attainable cost set has an externally certified finite cover. Each row lists the scores bounding the persistent cells from above, the actual scores at selected feasible costs, and the probability of the observation symbol. Columns retain their identities across all symbols. Empty representative tuples are allowed in every row.

```python
from fractions import Fraction as F
from strategic_rc.joint_oracle import joint_cover

law = [((2, -14), (2, -34), F(1, 3)), ((-14, 2), (-34, 2), F(2, 3))]
r = joint_cover(law, n=2, alpha=F(1, 2), U=2, c=F(1, 2))
assert r.power == (F(4, 9), F(4, 9))
```

In this example the score is $2-(6t-y)^2$ with outcomes $y=0,6$ and cost domain $[0,1/3]\cup[2/3,1]$. The two upper scores are the maxima on the two closed intervals. The two representatives are the outer endpoints of their union. A single enclosing interval would also admit an entire gap of infeasible costs.

The caller must establish that the cells cover the actual family, that their score bounds hold for every symbol, and that a representative column is the score vector of a single feasible cost. The routine checks that each representative has a common dominating cell over all symbols. Rowwise domination by different cells would be insufficient. This consistency check alone cannot verify the supplied geometry. With no representatives the solver retains the certified whole-cell policy and reports the trivial upper power bound. The sample-use and power inequalities below apply to the generic cover as well.

## Enclosing a continuum of costs

```python
from fractions import Fraction as F
from strategic_rc.exact import ExactSegment
from strategic_rc.joint_oracle import joint_continuum

x = (1, 0)
model = ExactSegment([2, 1], [1, 1], 1, x, x,
                     [[0, 0], [0, 0]], [[0, 0], [0, 6]])
law = [(x, 0, F(1, 2)), (x, 6, F(1, 2))]
r = joint_continuum(model, law, parts=4, n=2, alpha=F(1, 2), c=F(1, 2))
assert r.power == (F(1, 2), F(1, 2))
use = r.for_miss_ratio(1)
assert use.lower == use.upper == 2
```

The observation law now lists feature vectors, responses and masses. A common bound $U$ from the declared model fixes the stake cap for both comparisons. For each persistent cell and symbol take the largest score over the whole cell, including any interior extrema. A solution for this pessimistic array provides legal fractions at each actual cost in the cell, using the same past symbol indices. The true multiplier is at least the pessimistic one. Thus the actual joint crossing is at least as likely and the expected duration is at most that of the pessimistic policy. At shared boundaries assign a cost consistently to either neighboring cell.

Restricting the required costs to feasible representatives gives an upper bound on optimal power and a lower bound on minimum duration at any feasible common power. Representatives are grid vertices and midpoints on each coordinate axis. A segment uses its actual cost parameter. An offset rectangle is treated as an outer cover by default. The upper power bound is then unity and the lower time bound is the first eligible draw truncated at the deadline. Enable the representative comparison for a rectangle only if the entire rectangle is the declared target. Arbitrary rectangular corners can be infeasible for a smaller joint cost image.

Let $P_-$ and $P_+$ be the resulting bounds on optimum power. For a miss allowance $a\ge u$, the required power lies between

$$
 \max\{o,u-a(u-P_-)\}\quad\text{and}\quad
 \max\{o,u-a(u-P_+)\}.
$$

Evaluate the cheaper relaxed problem at the smaller target and the pessimistic problem at the larger one. If the latter is unaffordable the deadline still bounds minimum mean use under a relative allowance. For an absolute power target lying strictly above the pessimistic optimum but within the upper bound, feasibility can remain unresolved. In this case the upper time and allocation fields are absent. Equality of the two power bounds resolves optimum power. It need not settle the sample-use optimum. A boundary equality can remain unresolved at every finite resolution.

Both optimizations use exact rational inputs and comparisons. Work can grow extremely quickly with the number of symbols and the horizon. The solver enforces a guard on outcome-pair pricing and dominance comparisons, and each continuum subproblem has its own guard. The guard excludes parsing, bit complexity and general memory overhead. Raising a work limit increases the search permitted. A failed guard returns no approximate optimum.
