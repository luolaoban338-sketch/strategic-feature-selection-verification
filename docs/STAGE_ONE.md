# Certifying strategic regression risk after model selection

**Stage I • Implementation review**

[Reference procedure](THEORY.md) · [Implementation checks](../tests/test_stage_one.py) · [Lean declarations](../lean/Lean_results.tsv)

The question is whether a selected predictor can be approved on fresh observations when deployment changes reported features and the manipulation cost is uncertain. Selection minimizes worst-case validation loss over the supplied candidates. Approval and power analysis use the same paired loss contrast against a locked baseline. The reference account remains the historical rule on page 9 of *Certifying risk in strategic regression*.

## A short review path

From the repository root, in a fresh Python environment with the package installed via `python -m pip install ".[test]"`, run

```bash
python -B scripts/verify.py
python -B -m strategic_rc examples/segment.json examples/pairs.jsonl
python -B -m strategic_rc examples/segment_family.json examples/pairs.jsonl
```

The first command checks the release files, saved Lean evidence, regenerated price certificates and deterministic tests. The second uses the same cost matrix for both predictions. Different cost cells cross at different times. Joint approval occurs on the fourth observation at upper p-value $1/2$. The third uses those same four observations for two candidates with a predeclared forward transfer of the testing budget. Its approved indices are `[0, 1]`. These constructed paths check the algorithms. They carry no empirical claim.

| Research question | Implementation | What the result means |
|---|---|---|
| Can a location substitution reverse the safety decision? | [Proposition 1](../src/strategic_rc/bias.py) | The reported sign reversal requires a positive true contrast and a strictly negative proxy limit. Skewness alone does not imply it. |
| Which models reach verification? | [Selection](../src/strategic_rc/selection.py) and [search](../src/strategic_rc/search.py) | Schur solves and direct refinement support arbitrary dimensions. The optional Pareto order uses validation loss and feature count with deterministic ties. The lock precedes verification. |
| Can approval be monitored continuously? | [Theorem 1](../src/strategic_rc/sequential.py) and [families](../src/strategic_rc/family.py) | Predictable legal bets and a simultaneous score cap give finite-sample error control under the conditional null. Each paid row counts once across all candidates and costs. |
| What gap suffices for detection? | [Theorem 2](../src/strategic_rc/power.py) and [historical action](../src/strategic_rc/history.py) | The detection bound uses conditional iid observations, a score moment and a paid split. It applies to the historical rule with the stated precision conditions. |
| How much power is lost to learning or waiting? | [Policy evaluation](ADAPTATION.md), [log loss](RATES.md) and [joint optimization](JOINT_ORACLE.md) | Small supplied finite laws permit exhaustive first-passage calculations. Interval and asymptotic diagnostics have separate precision and distribution requirements. |

## Input units

Use paired feature–response files whenever possible. For scalar command-line inputs the lock must declare `"score_convention": "raw_contrast"`. The `raw` flag selects a wealth multiplier. It never changes the sign or units of an input.

| Quantity | Producer | Consumer |
|---|---|---|
| $Z=$ candidate loss minus tolerated baseline loss | `model.raw_contrast(x, y, t)` and `model.contrast_cells(x, y, parts)` | `Account`, `verify_scores` and raw-contrast bounds |
| $S=-Z/U$ | `model.normalized_gain(x, y, t)`, `model.curve(x, y)(t)` and `model.cells(x, y, parts)` | Earlier portfolio in `evalues.Verifier` |
| Current test capital | `FamilyState.current_e` | Simultaneous e-value procedures |

The exact scalar results carry unit tags to catch a direct mismatch. Plain numbers after manual arithmetic or external serialization cannot identify their own units. The older floating helpers `FiniteRisk.score` and `SegmentRisk.score` return normalized gains. Keep their output out of raw verification. The paired inputs in the quick start avoid this conversion entirely.

## The reference rule and the optional updates

Let $x=Z/U$ and $a=\lambda U\in[0,c]$ with $0<c<1$. Lock the preprocessing, candidates, cost set, cap, levels, update and observation order using selection information. At each draw settle the previously chosen action with

$$
M_t=M_{t-1}\{1-\max(a_t x_t,-1)\}.
$$

The raw comparator uses $1-a_t x_t$. Under the conditional null, the mean of $x_t$ given the past is nonnegative. Replacing $a_t x_t$ by its maximum with $-1$ can only increase that mean. The factor is at least $1-c$ and its conditional expectation is at most unity. Thus Ville's bound applies to an approval requiring certified passage. This argument allows unbounded negative scores. It requires the cap almost surely and excludes conditioning the current stake on the incoming feature. Comparing two finite MSEs requires a finite baseline MSE.

The default history rule uses all paid observations, waits through $m$ rows and then chooses the largest admissible action satisfying the manuscript's truncated-square constraint. The [two optional update families](../src/strategic_rc/evalues.py) share this same settlement and stopping code. They are available in `scores` and finite `family` modes. Each account has independent update state. Set `update.pilot` to override the paid wait for these proposals, including zero.

Set `update.proxy_sd` to the positive validation standard deviation $s$ of $Z/U$, fixed before verification. Let $a_0$ be the smaller of $c$ and the rational rate returned by [direct_plan](../src/strategic_rc/baselines.py). This rate uses a lower approximation to $\sqrt{2\log(1/\alpha)/n}/s$ capped at $19/20$. With zero pilot, ONS, empirical Bernstein and the static account use the same first stake $a_0/U$ at the shared cap.

- **ONS.** With a locked scale, start at $a=a_0$ and $A=\max\{16s^2/(1-a_0)^2,10^{-12}\}$. Without one, use $a=c/2$ and $A=1$. For each score set $g=-x/(1-ax)$ on the active part of the log multiplier and $g=0$ on the flat part $ax<-1$. Round $A+g^2$ upward to $A'$, project $a+\eta g/A'$ onto $[0,c]$, then round interior actions downward. Pilot scores update the simulated action while actual wealth stays fixed. The `ons` lock learns this clipped objective on either settlement path. `ons_raw` learns the raw log multiplier throughout and requires `raw=true`.
- **Empirical Bernstein.** Predict each normalized score by its preceding sample mean, initially zero. After $t$ observations use $V_t=(A_0+\sum_{i\le t}(x_i-\hat x_{i-1})^2)/(1+t)$. A locked scale gives $A_0=s^2$ and horizon $k=n$. Without one, $A_0=1$ and $k$ counts the draws after the paid pilot. For a lower approximation $D$ to $\log(1/\alpha)$, cap a lower approximation of $\sqrt{2D/(kV_t)}$ at $c$. The locked first action above fixes the rounding at $t=0$.

See [ONS](../examples/ons.json) and [empirical Bernstein](../examples/empirical_bernstein.json) for complete locks using [scalar fixtures](../examples/scores.jsonl). The historical detection theorem is specific to its update. The alternative proposals have their own safety results in [Revision.lean](../lean/Revision.lean).

## Cost and family decisions

Use `family` for shared finite PSD matrices and `segment_family` for a shared continuous PSD segment. Both monitor all candidates from the outset. The approval set is reported in the locked order. A cost at which a candidate is unsafe witnesses its null. Taking the maximum of the running p-values over costs requires every cost to have crossed. The segment enclosure applies to the full paired contrast, including interior extrema.

| Procedure | Evidence and guarantee |
|---|---|
| `fixed_sequence` | Each predecessor must pass. A false approval requires passage by the earliest true null in the locked order. |
| `holm` | At each look, the first rejected true null must have running p-value at most $\alpha/h$, where $h$ is the number of true nulls. A union bound over the entire true-null streams gives anytime FWER control. |
| `fallback` | Fix initial weights of total mass at most unity and forward transfer rows of mass at most unity. Before the first false approval, routing through every false null and stopping at true nulls gives deterministic upper testing budgets of total at most $\alpha$. |
| `e_holm` | Closed tests using arithmetic means of simultaneous current e-values. An approval requires every containing intersection to pass at the same look. Individual running peaks are never averaged. |

For the closed mean procedure, let $E_i$ be the minimum current capital across costs, conservatively rounded downward. The worst intersection containing a candidate above the cutoff $u=1/\alpha$ adds all negative excesses over $u$. Thus approval of $i$ requires $E_i\ge u+\sum_j(u-E_j)_+$. For each true null its capital is bounded by the test supermartingale at a witnessing cost. A false approval requires the true-null intersection mean to cross $u$. Ville's inequality for the corresponding mean of witnessing supermartingales covers all looks. Retain approvals across looks. The separate `e_bh` function is a one-look FDR comparison and cannot be selected as an FWER approval rule.

The local design uses $\alpha$ for fixed sequence and $\alpha/J$ for the other procedures with $J$ candidates. This controls the historical tuning, while decisions use the selected rule at the family level. The finite design divides the miss allowance across candidate–cost pairs. For a segment, each candidate receives a planning share and requires a joint argument over the continuum. Local power alone does not imply family approval.

A declared offset rectangle can be an outer approximation. In that case the upper p-value still supports approval. The lower endpoint must hold for **any nonempty feasible subset** and the full-image margin flag is withheld. The [geometry guide](THEORY.md#continuous-costs) gives the formulas. Coverage of a cost set estimated from an external pilot remains a separate statistical requirement.

## Power comparisons and release checks

The historical detection radius involves both the score moment and the upper endpoint. With $p\in(1,2]$, $\|Z\|_p\le\sigma$, $L=\log(3/(\alpha\beta))$ and both split proportions bounded below as in Theorem 2, the scale is

$$
\max\left\{\sigma(L/n)^{(p-1)/p},\frac{UL}{cn}\right\}.
$$

Finite response variance alone need not supply a finite second moment of the score. At the same stakes and clock, raw wealth dominates clipped wealth pathwise. The comparison tools also allow immediate raw play, budget-dependent stakes, zero and arbitrarily small positive stakes. The finite-law log-loss calculation integrates over the paid pilot and eligible draws before taking a logarithm. It reports the matched optimum and the immediate raw optimum separately. There is no general exponential superiority claim.

| Reviewed failure | Release check |
|---|---|
| Score conversion and rectangle scope | [Exact unsafe-model and shared-cost witnesses](../tests/test_release_regressions.py) |
| Cap-sensitive action and tilted-parameter handoff | [Independent bounds for the centered action, precision replay and disclosure tags](../tests/test_feedback_revision.py) |
| Cancellation in the joint log term and underflow for positive raw bets | [Centered grid sums, rational bounds and moving thresholds](../tests/test_rates_revision.py) |
| Large integer output | [Exact scalar serialization with the interpreter limits unchanged](../tests/test_release_regressions.py) |
| Sequential and family procedures | [Exhaustive null trees, an infinite-variance analytical tail sum and direct intersection checks](../tests/test_stage_one.py) |

The [Lean replay](ALGORITHMS.md#lean-verification) checks the formal statements and records their axioms. The [new module](../lean/Revision.lean) includes the ONS and empirical Bernstein safety implications, the repeated Holm witness, score conversion, subset enclosures and identities used in the numerical repairs. It proves the e-Holm shortcut equivalent to testing all containing intersections, and transfers a true-intersection crossing bound to anytime family control. The forward graph argument above has separate executable checks. The formal claims do not extend to the full Python runtime, general transcendental computations or all higher-order asymptotic expansions.

The next research stage covers empirical calibration, baseline comparisons, budget allocation and external data. This release records deterministic software checks and formal results only.
