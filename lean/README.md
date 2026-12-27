# Lean 4 proofs for strategic risk certification

[Proposition 1](#proposition-1) · [Theorem 1](#theorem-1) · [Theorem 2](#theorem-2) · [Replay the proofs](#replay-the-proofs) · [Repository home](../README.md)

Each theorem link opens its statement. Check the local `variable` declarations above it for shared assumptions. The proof follows `:= by` or `:=`. The [declaration index](Lean_results.tsv) lists the module, source line, full Lean name and axioms for each of the 246 audited theorems and lemmas. The page references below follow *Certifying risk in strategic regression*. Page references use Arabic numerals. The [foundation record](foundation/Lean_run.json) retains the hashes of the original audit copies. The revised manuscripts keep the same page boundaries. The [current replay](Lean_run.json) checks the Lean sources independently of the manuscripts.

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
| [Risk.lean · `family_control`](foundation/Risk.lean#L310) and [Revision.lean · `holm_anytime`](Revision.lean#L321) | Transfers local bounds to a finite family. Repeated Holm uses a first true-null witness and a bound covering all looks. |
| [Revision.lean · `ons_safe`](Revision.lean#L246) and [`eb_safe`](Revision.lean#L277) | Proves anytime safety for the optional online Newton and empirical Bernstein proposals with measurable rounding and projection. The reported event must imply actual passage. |
| [Revision.lean · `eholm_closure`](Revision.lean#L359) and [`eholm_anytime`](Revision.lean#L393) | Proves the closed-mean shortcut and derives familywise control given the crossing bound for the true-null intersection mean. |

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

**One offline command checks all three results together.** The [replay script](check_lean.py) uses Git, Python 3.10 or later, Lean 4.24.0 and a built Mathlib checkout. It regenerates the small rational [certificate examples](Cases.lean) from the local source. No datasets, training runs or manuscript files are needed.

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

The first output line prints the new build directory. The order of the 17 `kernel OK` lines can vary. A successful run exits with status zero and ends with

```text
Kernel rejected all 32 invalid certificates
Axiom audit OK 246 theorems and lemmas
```

Open `Axioms.log` in that **new build directory** and search for the declaration names listed under the result of interest. For example, in PowerShell, substitute the printed build directory below.

```powershell
$build = "PATH_TO_PRINTED_BUILD_DIRECTORY"
Select-String -LiteralPath (Join-Path $build "Axioms.log") -SimpleMatch -Pattern "StrategicRisk.population_shift","StrategicRisk.anytime_ae","StrategicRisk.finite_detection"
```

The script checks each audited declaration with `#print axioms` and permits only `propext`, `Classical.choice` and `Quot.sound`. Lean also checks that each of the [32 altered certificates](../examples/InvalidCertificates.lean) evaluates to false. Those examples are counted separately.

Leave `--report` off to preserve the published evidence. The [Python test command](../scripts/verify.py) checks saved Lean records and runs deterministic software tests. A fresh Lean kernel check uses the command above.
