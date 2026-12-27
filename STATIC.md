# Exact power at a constant raw stake

[Implementation](src/strategic_rc/static.py) · [Independent tests](tests/test_static.py)

This finite-law comparison implements the first-passage identities and the constant-stake optimization in the proof companion, pages CCLXXII–CCLXXIV. A single stake is chosen for the entire active block, with full knowledge of the supplied law and deadline. It can change across budgets. A feedback policy can instead change its stake after each observation. Those policies are optimized separately in [oracle.py](src/strategic_rc/oracle.py).

## Usage

The two rational-stake algorithms use the Python standard library. Exact optimization and replay of algebraic stakes also require SymPy, tested with version 1.14. To select portable Python arithmetic in a fresh PowerShell session before importing SymPy, use

```powershell
$env:MPMATH_NOGMPY = "1"
$env:SYMPY_GROUND_TYPES = "python"
$env:PYTHONPATH = "src"
```

```python
from fractions import Fraction as F
from strategic_rc.static import constant_passage, best_constant

law = [(-3, F(1, 2)), (1, F(1, 2))]
settings = dict(n=2, alpha=F(3, 4), U=1, c=F(4, 5))
solution = best_constant(law, **settings)
assert solution.stake == F(1, 3)
assert solution.power == F(3, 4)
assert solution == constant_passage(law, stake=solution.stake, **settings)
assert solution == constant_passage(law, stake=solution.stake,
                                     method="convolution", **settings)
```

The ordered law contains pairs of score and probability. The total budget `n` includes an optional paid pilot `m` at unit wealth. Zero pilot length permits an immediate first wager. Every active draw uses the same raw factor. The returned first-hit masses start at the first eligible draw. Expected paid use charges every pilot draw and the entire deadline on a miss.

## The two passage calculations

Write $o,u$ for zero and unity and $D=u/\alpha$ for the wealth target. At fixed stake $\lambda$, each factor $u-\lambda Z$ is positive. The survival calculation propagates masses on exact rational wealth values, coalescing equal products. It removes each product at least $D$ immediately. The mass removed is the first-hit probability at that draw.

For a separate calculation, let $\nu_j$ be the unrestricted distribution of the product through draw $j$ and $\mu_j$ its image under $w\mapsto\max\{u,w\}$. Denote multiplicative convolution by $\star$. Exponentiating the first-maximum identity gives the distribution of the running peak including initial wealth,

$$
 H_o=\delta_u,\qquad H_j=j^{-u}\sum_{i=u}^j\mu_i\star H_{j-i}.
$$

The implementation keeps $\nu_j$ unrestricted. A large product can subsequently decline. Once transformed, each operand of the peak convolution has support above or at unity. Terms at or above the target can be omitted from this convolution when computing only the strict miss mass. Consecutive differences then give the first-hit probabilities.

## Optimizing over a closed interval

Each prefix count vector $a$ yields a polynomial in the stake,

$$
 P_a(t)=\alpha\prod_i(u-tz_i)^{a_i}-u .
$$

Its nonnegative sign marks a hit at that prefix. Every polynomial starts negative at the origin. Simultaneous real-root isolation partitions the full allowed interval at all distinct roots and at its endpoints. Within an open component every decision is constant. At each root all vanishing polynomials count as hits, including even-multiplicity tangencies. Only odd multiplicities reverse the sign for the following component. Grouped count states propagate the surviving mass through every prefix under this sign pattern. No independence of the hit events is used.

The optimizer evaluates roots and one exact rational representative of every intervening open component. It maximizes power, then minimizes expected use, then favors a rational representative. If the selected stake is represented by `AlgebraicStake`, its integer polynomial is ordered by decreasing degree. The interval contains exactly one real root of that polynomial and can be used for exact replay. A midpoint can miss a tangency. `isolation_bits` controls interval width, with no approximation to the event. The tests include a case where replacing the root by the midpoint strictly reduces power. An independent calculation in a real quadratic field checks that case.

These are pointwise results for a specified iid finite law. The evaluation cost can grow rapidly with the number of support points and the deadline. `max_work` limits the grouped transitions, convolution steps, polynomial construction and sign sweeps. The bit complexity and internal costs of symbolic isolation are outside this bound. Exceeding the guard raises `WorkLimitExceeded` without returning a partial optimum.
