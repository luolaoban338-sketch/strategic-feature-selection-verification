# Certifiable Strategic Feature Selection

**[Stage II.1 paper code](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/paper)** · [Lean 4 proofs](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/lean/README.md) · [Python](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/paper/src/strategic_rc) · [Reproduction guide](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/STAGE_TWO.md) · [中文指南](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/docs/README.zh-CN.md)

Cert-SFS ranks candidate models using validation risk and the number of labels available for verification. A sequential test compares the proposed replacement with the incumbent at each admissible manipulation cost.

## Start with the paper branch

The [21-page study](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/a186fe13f18d483549b3ad6b59eb4eb72b6efb07) uses the `paper` branch. This default branch keeps earlier studies and their original workflows. For a clean checkout of the paper code, run the following in a Python 3.11+ environment.

```bash
git clone --depth 1 --single-branch --branch paper https://github.com/luolaoban338-sketch/strategic-feature-selection-verification.git sfs-paper
cd sfs-paper
python -m pip install -r requirements.txt
python -B -X utf8 scripts/verify.py
```

The checks use deterministic test cases and archived proof records. For a fresh Lean kernel replay, see [Replay the proofs](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/lean/README.md#replay-the-proofs).

| Find a result | Source on `paper` |
| --- | --- |
| Proposition 1, Theorem 1 and Theorem 2 | [Proof map and scope](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/README.md#from-the-paper-to-the-code) · [Lean index](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/lean/Lean_results.tsv) |
| Tables 1 and 2 | [Heavy-tailed loss and queue denominators](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_statistics.py) · [Endpoint and Static comparisons](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_diagnostics.py) |
| Budget comparisons and risk decomposition | [Matched decisions](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paired_tables.py) · [Model changes at 4,000 labels](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_diagnostics.py) |
| Figures 1–4 and manuscript checks | [Plotting](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/plot_figures.py) · [PDF and table checks](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/check_paper.py) |

### Rebuild the exhibits

With a completed Stage II.1 run and Tectonic on PATH, use [the paper reporting script](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_report.py) in the checkout above. Replace `../saved-run` with the directory containing the receipt, protocol and CSVs. Choose a new output directory.

```bash
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

For a [new benchmark](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/STAGE_TWO.md#run-all-four-benchmarks), pass its `--run` directory to this same reporting command when the benchmark finishes. The benchmark exporter and notebook retain the earlier summary conventions. The paper command applies the revised uncertainty estimates and reports exposed queues separately. Original split records, the optional diagnostic traces and the manuscript stay private.

## Earlier studies

[Stage II](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/main/STAGE_TWO.md) · [Stage I](STAGE_ONE.md) · [Study index](STUDIES.md) · [Data attribution](NOTICE.md)

<details>
<summary>Previous Stage II implementation, proofs and commands on main</summary>


## [Lean 4 proof sources](lean/)

[Reproduce the proofs](lean/README.md#replay-the-proofs) · [387 declarations](lean/Lean_results.tsv) · [Axiom audit](lean/Lean_axioms.log) · [Build record](lean/Lean_run.json)

**[Stage II proof guide](lean/README.md#stage-ii-code-and-proofs)** · [Threshold recovery](lean/ReplayBridge.lean#L19) · [e-Holm](lean/JointDecision.lean#L208) · [Fallback](lean/Fallback.lean#L230) · [Finite-budget power ceiling](lean/PowerCeiling.lean#L205)

| Result | Open the Lean source | What Lean checks | Reproduce |
|---|---|---|---|
| **Proposition 1** | [Risk.lean](lean/foundation/Risk.lean#L64) · [Approval limit](lean/foundation/Risk.lean#L98) | Bias from replacing the conditional mean, and the limiting decision away from a tie. The decomposition assumes a bounded prediction difference. | [Steps and scope](lean/README.md#proposition-1) |
| **Theorem 1** | [Safety.lean](lean/foundation/Safety.lean#L18) · [Holm](lean/Revision.lean#L321) | Anytime false approval control with predictable bets and an almost-sure score cap under the conditional null. Repeated Holm control follows from local anytime bounds. | [Steps and scope](lean/README.md#theorem-1) |
| **Theorem 2** | [Bridge.lean](lean/foundation/Bridge.lean#L151) · [Detection radius](lean/foundation/Detection.lean#L571-L576) | Finite-sample power of the historical rule for one candidate and one cost, given the sampling, moment, budget split and gap conditions. | [Steps and scope](lean/README.md#theorem-2) |

The [25 modules](lean/) verify mathematical statements, including the new Stage II algorithms under explicit arithmetic and statistical assumptions. Lean also checks [27 arithmetic examples from Python](lean/ReplayCases.lean). The audit leaves the Python interpreter, numerical libraries, machine rounding and complete experimental pipeline outside the formal proof.

## [Stage II benchmark](STAGE_TWO.md)

**[Rebuild the four figures and paired tables from saved records](STAGE_TWO.md#paper-exhibits-from-saved-records)**

[One command](scripts/paper_report.py) · [Vector plots](scripts/plot_figures.py) · [Paired comparisons](scripts/paired_tables.py) · [Local PDF checks](scripts/check_paper.py)

Use this path with a completed Stage II run to reproduce the 21-page edition's exhibits without fitting any models. Checking the compiled draft is optional and runs locally. The manuscript and original split files are private.

[Run the benchmark](scripts/run_benchmark.py) · [Prepare data](scripts/download_data.py) · [Analysis notebook](notebooks/Stage_II.ipynb) · [Python tests](tests/) · [中文说明](README.zh-CN.md)

With Python 3.11 or later, install the dependencies once. Choose separate external directories for inputs, a new run and a new or empty report folder.

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/run_benchmark.py --data ../sfs-data --run ../sfs-run --out ../sfs-report --workers 8 --seed 26122702 --splits 400 800 1400 2000 2800
```

This command downloads and verifies the inputs, runs all four benchmarks and exports CSVs, LaTeX tables and vector figures. To inspect the implementation without downloading data or launching a study, run `python -B -X utf8 scripts/verify.py`. See [reproduction options and version history](STAGE_TWO.md) for the frozen v2 sources and the current numerical update.

**Evidence status.** The [current code](STAGE_TWO.md#decision-audit) adds threshold rechecks, per-cell traces, family decisions and a larger matched comparison. Deterministic tests cover these changes. The [frozen v2](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/ae4d984c363eb084225f33df60d86e4ad7102883) records support the earlier comparison only. The full study has not been rerun on this revision. Use the [comparison guide](STAGE_TWO.md#interpreting-comparisons) to separate approval, label use and deployed loss.

## Strategic risk certification

[Stage II reproduction](STAGE_TWO.md) · [Stage I review](STAGE_ONE.md) · [Quick start](#quick-start) · [Reference test](THEORY.md) · [Algorithms](ALGORITHMS.md) · [Earlier studies](LEGACY.md)

When deployment changes how people report their features, a model can look better on validation data and still increase risk. This package separates **choosing a model** from **certifying its risk on fresh observations**. It supports continuous features and lets the same unknown manipulation cost affect both the proposed model and its baseline.

## What an approval means

Fix the candidate, baseline, tolerance, cost family and sampling protocol before verification. At each cost $G$, the paired score is

$$
Z_G = (X^\top b + b^\top G b - Y)^2
       - (1+\epsilon)(X^\top b_0 + b_0^\top G b_0 - Y)^2.
$$

A negative mean favors the candidate. The default rule uses past scores to choose each stake before the next pair is observed. The lower-clipped account must cross its threshold at **every** declared cost. Costs can cross at different times. Monitoring ends at certified approval or the paid deadline.

Error control requires a valid upper bound on the score, the stated conditional sampling assumptions and a predeclared family procedure for multiple candidates. A guarantee over the declared costs transfers to the actual cost only if the family covers it. See [assumptions and arithmetic](THEORY.md) before interpreting a decision.

## Quick start

Use Python 3.10 or later in a fresh environment. From the repository root run

```bash
python -m pip install ".[test]"
python -B scripts/verify.py
python -B -m strategic_rc examples/segment.json examples/pairs.jsonl
```

The example locks a cost segment and reads ordered feature–response pairs. Its two cells cross at different times. The first joint approval is at the fourth pair with upper p-value `"1/2"`. The inputs are a hand calculation for checking the implementation.

**Input units in version 0.2.** Prefer feature–response pairs. For a scalar file, explicitly set `"score_convention": "raw_contrast"` in the lock and supply $Z$. The legacy curve returns $-Z/U$. Use `model.raw_contrast(x, y, t)` for the streaming account. The `raw` switch controls the multiplier only.

The verification script runs the deterministic Python suite, checks the saved Lean evidence and regenerates price certificates from the solver. It needs no unpublished manuscript or research data. For a fresh kernel run with Lean 4.24.0 and the recorded Mathlib revision, follow the [offline replay instructions](ALGORITHMS.md#lean-verification).

## Code map

| Task | Source and guide |
|---|---|
| Lock a bounded input map, then screen proposals by verification cost | [preprocessing.py](src/strategic_rc/preprocessing.py) · [selection.py](src/strategic_rc/selection.py) |
| Compare fixed, adaptive and location-based methods | [baselines.py](src/strategic_rc/baselines.py) · [calibration.py](scripts/calibration.py) · [benchmark implementation](scripts/run_benchmarks.py) |
| Replay covered scores and export saved results | [stream_batch.py](src/strategic_rc/stream_batch.py) · [tables](scripts/summarize_stage2.py) · [figures](scripts/plot_stage2.py) |
| Evaluate strategic loss and worst-case risk on a cost segment | [risk.py](src/strategic_rc/risk.py) · [exact.py](src/strategic_rc/exact.py) |
| Search subsets by ridge regression and lock the selected proposal | [search.py](src/strategic_rc/search.py) · [selection.py](src/strategic_rc/selection.py) |
| Check when a robust location statistic reverses a mean-risk decision | [bias.py](src/strategic_rc/bias.py) |
| Run the historical e-process and stop at certified passage | [history.py](src/strategic_rc/history.py) · [sequential.py](src/strategic_rc/sequential.py) |
| Lock an ONS or empirical Bernstein update | [Predictable updates](src/strategic_rc/evalues.py) · [Stage I guide](STAGE_ONE.md) |
| Verify several candidates on one continuous cost segment | [Segment family example](examples/segment_family.json) · [Family verifier](src/strategic_rc/family.py) |
| Apply candidate and cost-family procedures | [multiple_test.py](src/strategic_rc/multiple_test.py) · [family.py](src/strategic_rc/family.py) · [cover.py](src/strategic_rc/cover.py) |
| Plan sample sizes and compare finite-budget power | [power.py](src/strategic_rc/power.py) · [finite laws](src/strategic_rc/finite_law.py) · [mass bounds](src/strategic_rc/law_bounds.py) |
| Compare raw stakes, feedback and joint stopping policies | [constant stakes](STATIC.md) · [partial information](ADAPTATION.md) · [joint optimization](JOINT_ORACLE.md) · [rates](RATES.md) |
| Inspect reproducible checks | [tests](tests/) · [Lean sources](lean/) · [input examples](examples/) |

The earlier [portfolio](src/strategic_rc/evalues.py) and [baseline helpers](src/strategic_rc/baselines.py) are available for comparison. The primary command uses the historical rule. Immediate raw betting is allowed in the comparison tools. With identical stakes, raw wealth dominates clipped wealth on every path. The package makes no general claim that clipping increases power.

## Scope of this release

This release covers the core algorithms, deterministic checks and formal statements in the [declaration index](lean/Lean_results.tsv). The Lean audit covers the listed mathematics. Numerical routines and Python execution have separate tests. The [Stage II guide](STAGE_TWO.md) documents the new data loader, verification-aware search, and scripts for regenerating the four figures and two tables. Raw data, empirical files and manuscript sources are kept outside this repository.

The [historical overview](LEGACY.md), [study index](STUDIES.md) and [attribution notes](NOTICE.md) preserve the earlier simulation work. The original root-level `verify.py` replays those published tables. Use `scripts/verify.py` for the current package.

</details>
