# Strategic risk certification | Algorithms and verification

The [reference test](THEORY.md) locks a historical betting rule before verification. Its default command, pilot, score sign and decision threshold are unchanged. Additional accounts allow a predeclared comparison on the same observations. Each decision has its own local level. Choosing the best observed decision afterwards would require a valid family procedure.

## Run a check

Use Python 3.10 or later. Install [the dependencies](../requirements-advanced.txt) in an isolated environment. Run the following in PowerShell from the repository root. The environment settings select portable arithmetic backends.

```powershell
$env:MPMATH_NOGMPY = "1"
$env:SYMPY_GROUND_TYPES = "python"
$env:PYTHONPATH = "src"
python -B scripts/verify.py
python -B -m strategic_rc examples/segment.json examples/pairs.jsonl
python -B -m strategic_rc.advanced examples/feedback.json examples/scores.jsonl
python -B -m strategic_rc.advanced examples/composite.json examples/scores.jsonl
```

The first command invoking Python checks file identities, the archived Lean evidence and the Python suite. Kernel replay has a separate command below. The segment fixture clears at the fourth observation. Both score fixtures clear at their first observation. These are hand-specified software checks. Their settings carry no empirical recommendation.

## Which calculation answers the question?

| Question | Entry point | Inputs and result |
|---|---|---|
| Is approval certified on the stream? | [Reference procedure](THEORY.md) | One precommitted rule, observable scores and a justified upper bound. Approval requires certified passage. |
| Can a policy act with no disclosed law, with a pilot, or with partial tilt information? | [Feedback](ADAPTATION.md) | Numerically evaluated suggestions, checked rational stakes, paid pilot, directed capital bounds. |
| How much power does the implemented comparator lose at a given deadline? | [policy_passage](../src/strategic_rc/advanced.py) | Small finite iid law, exact mass of certified approvals and the known-law optimum at the same clock. |
| What can the strongest constant raw bet achieve? | [Constant stakes](STATIC.md) | Exact first-passage recursion, independent peak convolution and optimization over the closed real interval, including algebraic ties. |
| How early can an optimal joint rule stop? | [Joint optimization](JOINT_ORACLE.md) | Finite observable alphabet, exact deterministic or randomized tradeoffs. Cost covers supply upper and lower bounds. |
| Can scores have a continuous law or unbounded negative tail? | [Mass enclosures](../src/strategic_rc/law_bounds.py) | Certified masses in intervals and explicit missing mass. This gives finite-horizon bounds. |
| Which asymptotic comparison can be certified? | [Rates](RATES.md) | Rational bounds for historical and fixed raw rates under the stated finite-law conditions. Dynamic and joint lower-order terms are numerical diagnostics. |

### Same clock and information

The streaming account takes the original contrast $Z$ of candidate loss minus the tolerated baseline loss. Scalar files require the top-level lock field `"score_convention": "raw_contrast"`. The historical portfolio and the helper `ExactSegment.curve` use $S=-Z/U$. Use `ExactSegment.raw_contrast(x, y, t)` to feed the streaming verifier. See the [interface map](STAGE_ONE.md#input-units).

The bound $Z\le U$ is locked in advance. The total deadline $n$ includes every paid observation. The historical account waits through $m$ rows. The feedback account has its own explicit `pilot` count, defaulting to zero. A composite account starts immediately. Its historical holding alone waits through $m$. All stakes have the common legal interval including zero.

In a feedback lock, `settings` may specify `pilot`, `raw`, `v_star`, `xi` and `dps`. In a composite lock the optional settings are `weights` and `depth`. Unrecognized fields, duplicate keys, illegal stakes, out-of-domain scores and incompatible inputs cause errors. A truncated file with `done=false` is an unfinished prefix. Each score is charged once. A crossing that cannot be separated by the numerical enclosure never authorizes approval.

```python
from fractions import Fraction as F
from strategic_rc.advanced import policy_passage

lock = '{"mode":"feedback","design":{"n":3,"m":1,"alpha":0.6,"beta":0.25,"c":0.9},"U":1}'
law = [(-10, F(1, 3)), (1, F(2, 3))]
result = policy_passage(lock, law)
assert result.pilot == 0
assert result.certified_power <= result.optimal_power
assert result.charged_mean <= 3
```

The outer integrator sees the law. It initializes a fresh policy on every path, using only the lock and scores observed so far. The feedback computation receives no additional distribution information. `certified_power` and `charged_mean` integrate the executable stopping rule. `crossing` encloses passage and mean time under exact settlement of the implemented actions or the exact composite. The full predictable optimum may use the law, act at the first eligible draw and change its actions with the budget. The reported `power_shortfall` includes conservative numerical decisions. A work guard raises an exception instead of presenting an incomplete search as optimal.

### Composite raw rule over costs

[CompositeRaw](../src/strategic_rc/composite.py) implements the construction on companion pages 278–279. The historical holding uses level $\alpha\theta_A$. A second holding uses $c/(U\sqrt n)$. The remaining holding funds a dyadic grid of raw fractions with residual mass in cash. The capital-weighted stake is legal and its wealth is the sum of funded holdings. Only the aggregate threshold triggers approval. The default grid depth increases with the deadline. Fixing depth by hand removes that premise of the general expected-time argument. The asymptotic conclusions in the paper concern real arithmetic.

[CoverAccount](../src/strategic_rc/cover.py) accepts one score interval per persistent cell on every paid row. The modes are `historical`, `matched_raw` and `composite`. `verify_cover` computes the intervals from a PSD segment or offset rectangle. In an external cover, cell identities must remain fixed across rows. Each actual cost must be covered throughout. Extra cells can delay approval. A cost may cross at a different time from its neighbors. A collection of sampled costs alone cannot certify the continuum.

```python
from strategic_rc.cover import CoverAccount
from strategic_rc.history import Design

plan = Design(4, 1, "0.5", "0.5")
account = CoverAccount(plan, U=1, count=2, mode="composite")
state = account.observe([(-120, -100), (-140, -110)])
assert state.approved and state.labels == 1
```

For planning with a known finite observation law, `joint_cover` additionally accepts actual representative scores. Each representative must have a common dominating cell across every symbol. Feasibility of the representatives and coverage of the true family must be justified from the underlying geometry. When feasible points are unavailable, supply empty representative vectors. The resulting power upper bound is unity.

### Bounds beyond a discrete score law

```python
from strategic_rc.law_bounds import cells_from_cdf, deadline_bounds
from strategic_rc.history import Design

def cdf_at_cut(x):
    p = (x + 6) / 7
    return p, p

cells = cells_from_cdf([-6, -3, -1, 1], cdf_at_cut)
bound = deadline_bounds(cells, design=Design(3, 1, "0.25", "0.2"), U=1, fixed=0)
assert bound.ranking == "historical"
```

Here a uniform law has a rational CDF at each cut. The zero stake is an interface check. For a substantive comparison choose the intended fixed raw stake or inspect `best_raw`, which optimizes across the entire predictable class. `immediate=True` removes waiting for the fixed and optimized benchmarks. `ranking` concerns only the supplied fixed stake. Overlapping bounds return `unresolved` unless both powers coincide exactly.

Each cell represents a disjoint subpopulation whose scores lie between its endpoints. Subpopulations may have overlapping score ranges. Certified lower masses suffice. The CDF helper leaves the mass at and below the first cut unassigned. Empirical frequencies alone do not supply certified population masses.

Let $q$ be the total assigned mass. For iid observations the path probability left unassigned is $1-q^n$. The program adds its full possible contribution to the upper power bound and brackets the paid duration between the first eligible draw and the deadline. For the known-law power optimum the paid pilot supplies independent randomization. Only the active block needs conditioning, so the retained mass is $q^{n-m}$ with waiting and $q^n$ under immediate betting. The conditional Bellman value is monotone in the ordered scores by backward induction. Applying it to both endpoint laws brackets the retained value. A historical rule needs its full observed pilot. Its interval recursion uses both extrema of the absolute past scores, then bounds each product of stake and score before updating wealth.

## Lean verification

The [Stage II proof map](../lean/README.md#stage-ii-code-and-proofs) links the current threshold, family, accounting and power calculations to Lean. Install the Python dependencies in `requirements.txt` before using the full replay.

The [run record](../lean/Lean_run.json), [declaration index](../lean/Lean_results.tsv) and [axiom output](../lean/Lean_axioms.log) identify the checked statements. The [replay script](../lean/check_lean.py) checks the foundation source identities, regenerates the rational cases from Python and rebuilds the project modules in a fresh directory. It audits each named theorem and lemma with `#print axioms`. Allowed dependencies are `propext`, `Classical.choice` and `Quot.sound`. Cached Mathlib dependencies and the compiler are part of the trusted environment.

```powershell
python -B -X utf8 lean/check_lean.py --home PATH_TO_TOOLCHAIN_DIRECTORY
```

The directory must be writable for a fresh build. It contains `lean-4.24.0-windows/bin/lean.exe` or `lean/bin/lean`, plus a built Git checkout at `mathlib4` with the revision recorded in the run record and cached dependencies in `.lake`. The command uses the supplied installation offline. The optional `--report` flag regenerates evidence files and may change the release hashes. Omit it to replay a distributed copy.

| Formal component | Checked implication |
|---|---|
| Original foundation | Score bound, conditional safety, historical maximizer, moment controls and the detection theorem `StrategicRisk.finite_detection`. |
| [Price](../lean/Price.lean) and [Cases](../lean/Cases.lean) | Feasibility of a prescribed finite demand tree, soundness of a rational minimum-price certificate over real stakes and kernel evaluation of concrete Python outputs. |
| [Execution](../lean/Execution.lean) | A legal wealth-weighted action, full-path raw wealth identity, clipped comparison and virtual wealth inequalities. |
| [Bellman](../lean/Bellman.lean) | Bounds and ordered-score comparison for the finite-symbol real-action recursion, plus arithmetic for omitted mass. |
| [Adaptation](../lean/Adaptation.lean) | Projected block maximization, pilot gate, last-block feasibility, tolerance and interpolation identities. |
| [Feedback](../lean/Feedback.lean) | Anytime error control for any measurable predictable proposal projected onto the legal interval, under the integrable conditional null and almost-sure score cap. A reported event must imply exact passage. |
| [Cover](../lean/Cover.lean) | Antitonicity of the historical action in absolute past scores, rectangle extrema, propagation under outward rounding and joint passage from cellwise crossings. |
| [Revision](../lean/Revision.lean) | Unit conversion, subset bounds, cap comparison, centered log sums, tilt rescaling, loss decomposition, predictable ONS and empirical Bernstein updates, repeated Holm and closed mean control given the intersection bound. |

The [run record](../lean/Lean_run.json) gives declaration counts by module. It includes 16 concrete positive certificate evaluations. A separate [negative check](../examples/InvalidCertificates.lean) raises each quoted minimum or makes the stake negative. Lean evaluates all 32 modified certificates to false. These separate examples are excluded from the declaration count. The public replay script checks them automatically in the same Lean session as the axiom audit.

The formalization concerns the listed mathematical statements. Python execution, numerical quadrature, root isolation, pruning of the full stopping frontier, computation of the rational rate witnesses and the asymptotic expansions have separate checks or analytic arguments. The project has no end-to-end proof of the Python runtime or of the entire companion.

## Limits of a universal answer

* The four-point construction on page 35 allows the support and disclosed tilted second moment to depend on the deadline. Even with both disclosed, compatible unknown laws can have unbounded worst-case extra loss at a fixed sufficiently large deadline and any finite pilot. The policy implementations keep the information regimes distinct.
* Alternating winners can preclude eventual strict ordering. An oscillating cost image can preclude a limiting logarithmic coefficient. A finite-deadline calculation still has meaning in both cases.
* Without a distribution description, certified mass bounds or cost geometry, the population quantities are unidentified. Threshold ties can keep a valid outer approximation inconclusive. Increasing the work limit does not remove either obstacle.

No experiment, model fit or empirical claim is part of this package.
