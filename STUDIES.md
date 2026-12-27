# Study index

[Current package](README.md) · [Historical overview](LEGACY.md) · [中文概览](README.zh-CN.md) · [Report library](reports/) · [Attribution](NOTICE.md)

Dates refer to the study records. The folder names preserve links between notebooks and result tables. Open the HTML files from a downloaded copy.

## From feature selection to verification

| December 2026 | Question | Start here |
|:--|:--|:--|
| 18 | How can a proxy with a zero direct coefficient help? Why keep 25 features? | [Figure 3](outputs/sfs_fig34_20261218/notebooks/Figure_3_zh.ipynb) · [Figure 4](outputs/sfs_fig34_20261218/notebooks/Figure_4_zh.ipynb) · [Interactive figures](outputs/sfs_fig34_20261218/explorer_zh.html) · [Risk functions](src/strategic_risk.py) |
| 19 | What if the estimated costs of manipulation are wrong? | [Robust selection](outputs/sfs_robust_20261219/) · [Nominal cap](outputs/sfs_cap_20261219/) · [Budget](outputs/sfs_budget_cap_20261219/) · [Transfer](outputs/sfs_transfer_20261219/) · [Lecture notes](reports/SFS_完整中文讲义_20261219.pdf) |
| 20 | Does choosing rows and features together help? | [Study](reports/SFS_Selection_and_Verification_20261220.pdf) · [Figure 3 selection](outputs/sfs_rows3_20261220/selection.py) · [Figure 4 samples](outputs/sfs_rows4_20261220/) · [Search](outputs/sfs_search_20261220/) · [Screening](outputs/sfs_screen3_20261220/) |
| 21 | What changes when proposals use the same labels? | [Study](reports/SFS_Selection_and_Screening_20261221.pdf) · [Paired results](outputs/sfs_results4_20261221/) · [Mechanism](outputs/sfs_trials_20261221/) · [Frame](outputs/sfs_frame_20261221/) · [80-pattern allocation](outputs/sfs_pattern_20261221/) |
| 22 | How should a fixed budget cover a finite frame? | [B4 report](reports/SFS_Fixed_Budget_Verification_20261222.pdf) · [Mathematical note](reports/SFS_Verification_Mathematical_Note_20261222.pdf) · [Design](outputs/sfs_budget4_20261222/) |
| 23 | How do reference bounds affect the risk and return of approval? | [B5 bounds](reports/SFS_Reference_Bounds_20261223.pdf) · [B6 trade-offs](reports/SFS_Risk_Return_20261223.pdf) · [B7 robustness](reports/SFS_Robustness_20261223.pdf) |
| 24 | Can training information help choose the verification rule? | [B8 report](outputs/sfs_b8_20261224/SFS_Verification_20261224.pdf) · [B9 derivation](outputs/sfs_b9_20261224/proof.md) · [B10](outputs/sfs_b10_20261224/) · [B11](outputs/sfs_b11_20261224/) · [B12](outputs/sfs_b12_20261224/) · [Direction budget](outputs/sfs_b8_delivery_20261224_v1/direction_budget.md) |
| 25 | Does identifying the direction of outliers justify spending verification labels? | [B13 report](outputs/sfs_b13_20261225/SFS_Budget_20261225.pdf) · [Methods](outputs/sfs_b13_20261225/METHODS.md) · [Protocol](outputs/sfs_b13_20261225/protocol.json) · [Paired results](outputs/sfs_b13_20261225/tables/) · [Perfect-information diagnostic](outputs/sfs_b13_direction_20261225/README.md) |

B9 and B10 reuse B8 material. B11 uses fresh training blocks. B12 examines verification changes on B11 candidates. B13 uses fresh blocks, while its direction diagnostic reuses them. Counts across these studies must not be added as independent replications.

## Analysis notebooks

The check in [verify.py](verify.py) runs these seven notebooks on the published inputs, in order. To run one manually, set the working directory to its own folder.

| Study | Notebook | Inputs |
|:--|:--|:--|
| B4 | [Budget and independent verification](outputs/b4_notebook_20261222/Figure4_recheck.ipynb) | [Tables](outputs/sfs_budget4_20261222/tables/) |
| B5 | [Reference bounds](outputs/b5_notebook_20261223/Figure4_bounds.ipynb) | [Tables](outputs/sfs_b5_20261223/tables/) |
| B6 | [Risk and return](outputs/b6_notebook_20261223/Figure4_tradeoff.ipynb) | [Tables](outputs/sfs_b6_20261223/tables/) |
| B7 | [Robustness](outputs/b7_notebook_20261223/Figure4_robustness.ipynb) | [Tables](outputs/sfs_b7_20261223/tables/) |
| B8 | [Matched verification rules](outputs/b8_notebook_20261224/Figure4_verification.ipynb) | [Tables](outputs/sfs_b8_20261224/tables/) |
| B11 | [Adaptive routing](outputs/b11_notebook_20261224/Figure4_adaptive.ipynb) | [Tables](outputs/sfs_b11_20261224/tables/) |
| B13 | [Direction pilots](outputs/b13_notebook_20261225/Figure4_budget.ipynb) | [Tables](outputs/sfs_b13_20261225/tables/) |

## Inspect the numerical code

The optional [requirements](requirements-legacy.txt) record the numerical package versions used for the public checks on Python 3.14. The upstream Figure 3 and 4 notebooks use the environment from the [upstream project](NOTICE.md).

```bash
python -m pip install -r requirements-legacy.txt
python -B src/strategic_risk.py
python -B outputs/sfs_frame_20261221/test_frame.py
python -B outputs/sfs_frame_20261221/test_partial.py
python -B outputs/sfs_b13_20261225/test_methods.py
python -B outputs/sfs_b13_20261225/alarm_model.py --check
```

The [B13 model](outputs/sfs_b13_20261225/model.py) includes the frame constructor, proposal search, training-based rule choice, disjoint pilots and verification, and population and test scoring. The [grid solver](outputs/sfs_b13_20261225/grid.py) and [numerical kernels](outputs/sfs_b13_20261225/kernels.py) implement the 25-of-30 search. [Paired estimators](outputs/sfs_b13_20261225/analysis.py) and [independent counterfactual checks](outputs/b13_direction_stats_20261225/check.py) cover the downstream analysis.

Given an upstream checkout with byte-identical inputs, the command below validates the frame and four allocations without training. Replace the last argument with the checkout root containing `data` and `notebooks`.

```bash
python -B outputs/sfs_b13_20261225/model.py /path/to/strategic-feature-selection
```

For research use, `simulate_block(frame, block)` is the in-memory entry point for one block. It performs four expensive searches and returns proposals, encoded decisions, alarms and scores. It does not write a run archive. The historical parallel scheduler, archive builder and machine-specific execution controls are outside the public snapshot. Use the published [block table](outputs/sfs_b13_20261225/tables/blocks.csv) for the verified analysis path.
