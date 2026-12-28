# Strategic feature selection under uncertain manipulation costs

**[Lean 4 proofs](lean/README.md)** · [Python algorithms](src/strategic_rc/) · [Reproduce the figures and tables](STAGE_TWO.md#paper-exhibits-from-saved-records) · [中文指南](docs/README.zh-CN.md)

When people can change their reported features, a model's error depends on the cost of doing so. This code selects a candidate on training and validation data, then tests it against the incumbent at the same cost using fresh observations. Approval requires evidence across the declared cost set.

## From the paper to the code

| Result | Lean source | Python implementation | What the proof covers |
| --- | --- | --- | --- |
| [Proposition 1](lean/README.md#proposition-1) | [Risk](lean/foundation/Risk.lean#L64) | [Location bias](src/strategic_rc/bias.py) | The bias identity, the approval limit away from a tie given convergence, and the interval of strict reversal |
| [Theorem 1](lean/README.md#theorem-1) | [Safety](lean/foundation/Safety.lean#L18) · [Cover](lean/Cover.lean#L73) | [Sequential test](src/strategic_rc/sequential.py) · [Cost cover](src/strategic_rc/cover.py) | Anytime error control and transfer to a finite cover given valid lower bounds |
| [Theorem 2](lean/README.md#theorem-2) | [Detection](lean/foundation/Detection.lean#L501) · [Bridge](lean/foundation/Bridge.lean#L151) | [Stakes](src/strategic_rc/history.py) · [Power bounds](src/strategic_rc/power.py#L175) | A sufficient finite-budget detection condition at one cost under the stated moment and sampling assumptions |

The [proof index](lean/Lean_results.tsv) lists 387 declarations. The [Stage II proof guide](lean/README.md#stage-ii-code-and-proofs) covers numerical threshold checks, e-Holm, Fallback and finite-budget limits. The minimax converse and asymptotic analysis use the paper's analytic proofs.

## Check the implementation

To download just this version and run the checks, use Python 3.11 or later in a fresh environment.

```bash
git clone --depth 1 --single-branch --branch paper https://github.com/luolaoban338-sketch/strategic-feature-selection-verification.git sfs-paper
cd sfs-paper
python -m pip install -r requirements.txt
python -B -X utf8 scripts/verify.py
```

This checks file hashes and saved Lean evidence, regenerates arithmetic examples and runs deterministic Python tests. It needs no research data. For an independent kernel replay, follow the [Lean instructions](lean/README.md#replay-the-proofs).

## Reproduce the paper

The Stage II.1 benchmark searches all 255 nonempty subsets of eight screened features. It ranks the fitted models for the verification budget and uses a common betting cap of 0.95. The [protocol](STAGE_TWO.md) describes the paired 2,000- and 4,000-label comparisons on credit and income, the cap sensitivity analysis and the training-only feature bounds.

- **With saved records**, [paper_report.py](scripts/paper_report.py) rebuilds the [four vector figures](scripts/plot_figures.py) and [paired tables](scripts/paired_tables.py). It reports [error denominators and heavy-tail summaries](scripts/paper_statistics.py) and [matched Endpoint, Static and selector diagnostics](scripts/paper_diagnostics.py). An optional [local check](scripts/check_paper.py) compares them with a supplied PDF.
- **For a new study**, see the [benchmark protocol](STAGE_TWO.md#run-all-four-benchmarks). The original split files and manuscript are private.

[Technical notes and examples](docs/README.md) · [Data sources and attribution](NOTICE.md) · [Historical studies](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/e7d2888b46f5684776fc642468926ebed44ee55f/STUDIES.md)
