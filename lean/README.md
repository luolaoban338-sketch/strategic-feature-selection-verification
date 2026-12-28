# Lean 4 proofs for strategic risk certification

[Proposition 1](#proposition-1) · [Theorem 1](#theorem-1) · [Theorem 2](#theorem-2) · [Replay the proofs](#replay-the-proofs) · [Repository home](../README.md)

Each theorem link opens its statement. Check the local `variable` declarations above it for shared assumptions. The [declaration index](Lean_results.tsv) lists the module, source line, full Lean name and axioms for each of the 387 audited theorems and lemmas. The page references below follow *Certifying risk in strategic regression*. The [foundation record](foundation/Lean_run.json) retains the original source identities. The [current replay](Lean_run.json) checks the Lean files independently of the manuscripts.

## Stage II code and proofs

The eight new modules add 141 declarations. The 27 fixed arithmetic checks are included in that count. Start with [ReplayBridge](ReplayBridge.lean) for the links between the algorithms, then check the premises of each underlying result.

| Code | Lean result | Meaning |
|---|---|---|
| [Normalized scores and two passes](../src/strategic_rc/stream_batch.py) | [Normalization](WealthBounds.lean#L65), [prefix bounds](WealthBounds.lean#L131), [largest squares](WealthBounds.lean#L206), [residual sums](WealthBounds.lean#L320), [stake test](WealthBounds.lean#L372) | Directed operations enclose a product prefix. Keeping the largest squares and a separate residual sum gives the exact truncated-square feasibility criterion when the slot count exceeds the radius. |
| [Precision recheck](../src/strategic_rc/stream_batch.py) | [First eligible threshold](Threshold.lean#L14), [two lower certificates](Threshold.lean#L37), [exact passage](ReplayBridge.lean#L19), [floor gap](Threshold.lean#L91) | At a registered representable level, rounding the recheck down retains any crossing established by either lower certificate. Exact fallback on the same enclosed product recovers its passage event at every deadline. |
| [First family decision](../scripts/run_benchmarks.py) | [Monotone screen](JointDecision.lean#L25), [first passage](JointDecision.lean#L130), [Fallback first set](ReplayBridge.lean#L57) | A comparison of whole rejection sets can skip a redundant recheck. With exact resolution on disputed looks, both the charged prefix and the complete first rejection set agree. |
| [e-Holm](../src/strategic_rc/multiple_test.py) | [Closure](Revision.lean#L368), [screen cap](JointDecision.lean#L63), [crossing inequality](JointDecision.lean#L143), [anytime FWER](JointDecision.lean#L208) | At each look the current lower bounds are dominated by the true-null witness processes. Summing those nonnegative supermartingales gives the crossing bound, even with dependence. Separate running maxima are ineligible here. |
| [Fallback](../src/strategic_rc/multiple_test.py) | [Forward graphs](Fallback.lean#L230), [chain](Fallback.lean#L279), [screen](Fallback.lean#L302), [joint transfer example](Fallback.lean#L338), [screened FWER](ReplayBridge.lean#L67) | A first false rejection has a witness under deterministic routed budgets whose sum is bounded by the initial level. This uses a locked order and locally anytime-valid p-values at fixed levels. The chain uses reciprocal peaks and forwards the entire released budget. |
| [Finite-budget power](../src/strategic_rc/power.py) | [Passage bound](PowerCeiling.lean#L205), [upward rounding](PowerCeiling.lean#L368), [covered passage](ReplayBridge.lean#L89), [cost coverage](PowerCeiling.lean#L238) | The upper bound also applies to a conservative approval over cells via one fixed witness. The numerical calculation preserves the upper bound through both caps and repeated squaring. |
| [Selection and reporting](../scripts/summarize_stage2.py) | [Tolerance boundary and minimax gate](Threshold.lean#L98), [paired contrasts and risk accounting](Accounting.lean) | Deterministic equal-stratum and discordance identities, the sign of recovery with a positive denominator, counting any erroneous approval and charging the pilot once. These do not validate statistical assumptions about empirical standard errors. |
| [Python generator](replay_cases.py) | [Exact replay statements](ReplayCases.lean) | The kernel independently evaluates rational inequalities for observations on both sides of a threshold, underflow recovery, cancellation, a two-candidate closed test, a three-node transfer and power outputs. |

### Precision and statistical assumptions

The numerical proofs model finite real operands and elementary operations with explicit directed bounds. They require the stated stake and score enclosures. A registered threshold must survive downward conversion for the exact passage conclusion. The family resolver compares rational values at disputed looks, including a transferred threshold of 80/3. ONS, EB and Static use the same locked rational rate on the first draw. ONS and EB use binary64 for feedback and later bets. Static keeps the rational rate. The [arithmetic tests](ReplayCases.lean) check each first draw at a score of −20 and its two binary64 neighbors with a cap of 19/20. The historical and composite rechecks use finite-precision lower certificates. Even an exact product recheck cannot recover information lost when a score interval was widened.

For the upper bound, condition on selection and fix a witness cost. Require positive scale $U$, integrable adapted scores bounded above by $U$, conditional mean at least $-Δ$ with $Δ≥0$, and predictable stakes between $0$ and $c/U$ with $0≤c<1$. If the first $m$ stakes vanish, passage by $n$ has probability at most $\min\{1,\alpha(1+cΔ/U)^{n-m}\}$ for $0≤m≤n$. The argument locks in one unit at the first crossing. It permits raw scores or one-sided clipping and needs no second moment. Set $m=0$ for betting from the first pair. A mixture can deduct only a common waiting period. This upper bound is separate from the sufficient detection condition in [Theorem 2](#theorem-2).

The proof boundary includes the mathematical rules and the recorded arithmetic examples. Python control flow in general, CPython Decimal, NumPy, Numba, hardware rounding, nonfinite machine states, data acquisition, plotting and experimental outcomes retain software or empirical checks. The [build record](Lean_run.json) binds the checked obligations to source hashes. Hashes identify the revision and do not imply semantic equivalence.

## Proposition 1

**When can a location estimate reverse a risk decision?** Manuscript pp. 2–5.

| Lean source | Formal statement |
|---|---|
| [Risk.lean · `population_shift`](foundation/Risk.lean#L64) | Decomposes the difference between the true population contrast and its proxy into a location shift and a baseline-risk shift. |
| [Risk.lean · `approval_limit`](foundation/Risk.lean#L98) | If the proxy components converge in probability and the correction vanishes, approval probability tends to one when the signed shift exceeds the true contrast and to zero when it falls short. |
| [Risk.lean · `reversal_interval`](foundation/Risk.lean#L28) | Gives the exact open interval for a positive true contrast and a negative proxy contrast in the stated constant-gap setting. |

**Scope.** The Lean decomposition assumes a bounded, measurable prediction difference and the stated integrability conditions. The manuscript also discusses the more general integrable case. The limit theorem takes convergence of the estimators as input and leaves equality undecided. Skewness alone does not imply a reversal.

**Reproduce.** [Run the shared check](#replay-the-proofs) once. Find `kernel OK Risk` in the output and `StrategicRisk.population_shift`, `StrategicRisk.approval_limit` and `StrategicRisk.reversal_interval` in the new `Axioms.log`. [View the recorded entries](Lean_axioms.log#L2-L6).

## Theorem 1

**When can a selected model be approved early?** Manuscript pp. 6–8.

| Lean source | Formal statement |
|---|---|
| [Risk.lean · `score_cap`](foundation/Risk.lean#L21) | Bounds the paired squared loss contrast using the prediction difference and a positive tolerance. |
| [Safety.lean · `anytime_ae`](foundation/Safety.lean#L18) and [`anytime_independent`](foundation/Safety.lean#L52) | Bounds the probability of ever crossing the approval threshold by the chosen level. The second statement derives the conditional null from nonnegative marginal means and independence of each new score from the past. |
| [Risk.lean · `family_control`](foundation/Risk.lean#L310) and [Revision.lean · `holm_anytime`](Revision.lean#L330) | Transfers local bounds to a finite family. Repeated Holm uses a first true-null witness and a bound covering all looks. |
| [Revision.lean · `ons_safe`](Revision.lean#L247) and [`eb_safe`](Revision.lean#L280) | After conditioning on selection, each proposal permits any fixed $a_0\in[0,c]$ and $A_0>0$ for its initial action and squared norm. Measurable updates and projection give anytime safety when the reported event implies passage. |
| [Revision.lean · `eholm_closure`](Revision.lean#L368) and [`eholm_anytime`](Revision.lean#L402) | Proves the closed-mean shortcut and derives familywise control given the crossing bound for the true-null intersection mean. |

**Scope.** The local result assumes integrable scores adapted to the filtration, nonnegative conditional means under the null and an almost-sure upper bound $U>0$. Each stake in $[0,c/U]$ with $0\le c<1$ and each positive clipping threshold must be chosen from the past. [Joint passage](Cover.lean#L73) requires a valid cover and cellwise bounds. The sampling protocol and coverage of the true cost remain application requirements.

**Reproduce.** [Run the shared check](#replay-the-proofs) once. Look for `kernel OK Safety` and `kernel OK Revision`. Check `StrategicRisk.anytime_ae` and `Certification.Revision.holm_anytime` in the new `Axioms.log`. Compare the recorded [local](Lean_axioms.log#L145-L146) and [family and update](Lean_axioms.log#L238-L246) entries.

## Theorem 2

**What gap gives the historical account high power by a fixed deadline?** The main formal result is the single-candidate, single-cost bound on manuscript p. 9.

| Lean source | Formal statement |
|---|---|
| [Bridge.lean · `finite_detection`](foundation/Bridge.lean#L151) | Proves that the probability of passage by the deadline is at least $1-\beta$ under the displayed sufficient gap. The last hypothesis `hΔ` gives the required gap. |
| [Detection.lean · `chosen_max`](foundation/Detection.lean#L501) and [`predictable`](foundation/Detection.lean#L557) | Establishes maximality and predictability of the stake chosen from past truncated squares. |
| [Detection.lean · `theta`, `constant` and `radius`](foundation/Detection.lean#L571-L576) and [`historical_power`](foundation/Detection.lean#L801) | Defines the gap threshold and proves the power implication from the bracket and conditional one-step inequalities. |
| [Endpoints.lean · `historical_inputs`](foundation/Endpoints.lean#L186), [Inverse.lean · `inverse_moment`](foundation/Inverse.lean#L189) and [Bridge.lean · `conditional_inverse`](foundation/Bridge.lean#L22) | Supplies the moment-based bracket and the inverse-moment estimates for the conditional argument. |

**Scope.** Fix the verification law after selection. The scores have a common law and each new score is independent of the past. The score has an almost-sure upper bound and an $L^p$ bound for $1<p\le 2$. The pilot and active blocks both count toward the budget and meet the stated minimum proportions. The negative mean gap must reach the constant times the radius. A moment bound on the response alone need not give the required score moment.

[Same-stake raw dominance](foundation/Safety.lean#L71) and [a conditional rate comparison](foundation/Extensions.lean#L292) are separate results. The basic detection theorem does not establish the full asymptotic comparisons, dynamic optimality expansions, or the numerical accuracy of Python strategies.

**Reproduce.** [Run the shared check](#replay-the-proofs) once. Look for `kernel OK Detection`, `kernel OK Endpoints`, `kernel OK Inverse` and `kernel OK Bridge`. Find `StrategicRisk.finite_detection` in the new `Axioms.log`. [View the recorded entry](Lean_axioms.log#L151).

## Replay the proofs

**One offline command checks all three results together.** The [replay script](check_lean.py) uses Git, Python with the [repository dependencies](../requirements.txt), Lean 4.24.0 and a built Mathlib checkout. It regenerates the small rational [price certificates](Cases.lean) and [Stage II cases](ReplayCases.lean) from the local code. Install the Python requirements first. No datasets, training runs or manuscript files are needed.

### Prepare the environment

Use a writable directory outside the repository. In the command below, replace `PATH_TO_LEAN_HOME` with the directory containing **both** the compiler and Mathlib. Paths are relative to that directory.

| Required component | Expected location |
|---|---|
| Lean 4.24.0 | `lean-4.24.0-windows/bin/lean.exe` on Windows or `lean/bin/lean` on Unix |
| Clean Mathlib Git checkout at [the pinned revision](https://github.com/leanprover-community/mathlib4/commit/f897ebcf72cd16f89ab4577d0c826cd14afaafc7) | `mathlib4/` at `f897ebcf72cd16f89ab4577d0c826cd14afaafc7` |
| Compiled Mathlib and its dependencies | `mathlib4/.lake/build/lib/lean/` and `mathlib4/.lake/packages/*/.lake/build/lib/lean/` |

The replay reads existing compiled dependencies. It does not download the compiler or build Mathlib. The [run record](Lean_run.json) includes the compiler identity, source hashes, module counts and audit hashes.

### Run from the repository root

```sh
python -B -X utf8 lean/check_lean.py --home "PATH_TO_LEAN_HOME"
```

The first output line prints the new build directory. The order of the 25 `kernel OK` lines can vary. A successful run exits with status zero and ends with

```text
Kernel rejected all 32 invalid certificates
Axiom audit OK 387 theorems and lemmas
```

Open `Axioms.log` in that **new build directory** and search for the declaration names listed under the result of interest. For example, in PowerShell, substitute the printed build directory below.

```powershell
$build = "PATH_TO_PRINTED_BUILD_DIRECTORY"
Select-String -LiteralPath (Join-Path $build "Axioms.log") -SimpleMatch -Pattern "StrategicRisk.population_shift","StrategicRisk.anytime_ae","StrategicRisk.finite_detection"
```

The script checks each audited declaration with `#print axioms` and permits only `propext`, `Classical.choice` and `Quot.sound`. Lean also checks that each of the [32 altered certificates](../examples/InvalidCertificates.lean) evaluates to false. Those examples are counted separately.

Leave `--report` off to preserve the published evidence. The [Python test command](../scripts/verify.py) checks saved Lean records and runs deterministic software tests. A fresh Lean kernel check uses the command above.

### Independent negative checks

Run `python -B -X utf8 lean/check_mutations.py --home "PATH_TO_LEAN_HOME"` to replay the arithmetic examples with a single Lean worker and only Mathlib arithmetic tactics. The script alters eight claims in memory and requires an unsolved false goal at each affected theorem. An import failure, a syntax error or an unrelated failing theorem fails the check. This separate check changes no release files.
