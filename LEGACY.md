# Strategic feature selection and verification

[中文说明](README.zh-CN.md) · [Study index](STUDIES.md) · [Latest report](outputs/sfs_b13_20261225/SFS_Budget_20261225.pdf) · [Recompute the comparison](outputs/b13_notebook_20261225/Figure4_budget.ipynb)

How much predictive performance can a model gain when people may change their reported features? This repository follows a series of simulations from reproducing Figures 3 and 4 of [Strategic Feature Selection](https://arxiv.org/abs/2606.18867v2) through joint sample and feature selection to independent verification of proposed model changes.

## Should a pilot use some of the 3,840 verification labels?

The main comparison uses the same label pool for every strategy. Direct A90 uses training information to choose a verification rule and spends all 3,840 labels on verification. A pilot first looks for the direction of outliers, then applies a rule to the remaining labels. Pilot labels are never reused.

**Direct A90 retained the most predictive gain among the four primary strategies.** With a 960-label pilot, the change in false approvals was uncertain. Both larger pilots raised the estimated false-approval rate, with adjusted intervals above zero. These results concern this design and an equal mixture of symmetric, positive and negative outliers during verification.

| Strategy | Pilot | Verification | False approvals per 10,000 ↓ | Mean W ↓ | Gain over A × 10,000 ↑ |
|:--|--:|--:|--:|--:|--:|
| **Direct A90** | 0 | 3,840 | **1.186** | **0.218108** | **27.60** |
| S960 | 960 | 2,880 | 1.297 | 0.218171 | 26.97 |
| S1536 | 1,536 | 2,304 | 1.643 | 0.218233 | 26.35 |
| S2178 | 2,178 | 1,662 | 1.879 | 0.218331 | 25.38 |
| Direct D80, secondary comparator | 0 | 3,840 | 1.736 | 0.218165 | 27.03 |

A is the reference model. W is the maximum population mean squared error across nominal conditions and two single-group shocks. A decision counts as a false approval if **any** approved proposal exceeds the reference nominal risk by more than 1%, even if a later proposal replaces it. All decision opportunities enter the denominator.

![Paired changes for the three pilots relative to full-budget A90. Positive values favor a pilot.](outputs/sfs_b13_20261225/figure/paired.png)

The unit of inference is one of 4,096 independent blocks. Each block contains 256 conditional decisions. The 960-label change was +0.111 false approvals per 10,000, with an approximate simultaneous 95% interval of [−0.142, +0.365] across 36 contrasts. The plot reverses that risk sign to show approvals avoided. The study **did not establish** that absolute risk stays below 2.5 per 10,000. Switching the comparator to D80 changes the trade-off.

[Primary contrasts](outputs/sfs_b13_20261225/tables/primary.csv) · [D80 comparison](outputs/sfs_b13_20261225/tables/d80.csv) · [Upper bounds](outputs/sfs_b13_20261225/tables/limits.csv) · [Post hoc direction analysis](outputs/sfs_b13_direction_20261225/README.md)

## Check the results locally

Run this from the repository root with Python 3.10 or newer, with assertions enabled. The check uses the standard library and needs no network connection.

```bash
python -B -X utf8 verify.py
```

The script checks [file hashes](SHA256SUMS), reconstructs four allocations, executes the code cells of seven analysis notebooks and checks three supplementary calculations. It uses the included tables. No model fitting, Jupyter server or raw input archive is required. The two annotated replication notebooks are separate.

For an interactive view, download the repository and open [the Chinese budget explorer](outputs/sfs_b13_20261225/index.html) locally. GitHub shows the HTML source. The [study index](STUDIES.md) also explains how to inspect the simulation code and check the upstream inputs.

## Scope and provenance

This is a standalone research snapshot covering **18–25 December 2026**. It contains selected source code, protocols, tables, figures, notebooks and reports. It excludes original subject-level inputs, binary run archives and local execution infrastructure. The public checks reproduce the tabulated comparisons. They do not regenerate the historical training runs. Some reports describe files from the original research bundles. See the index for the corresponding public files.

The starting point is [Jivat Neet Kaur’s upstream repository at 9ca0c91](https://github.com/jivatneet/strategic-feature-selection/tree/9ca0c91dd2d3757b1522a6b5be0feecc37aee406). The annotated notebooks retain upstream code under the [original MIT license](outputs/sfs_fig34_20261218/LICENSE). The extensions, verification studies and interpretations here are separate research work. See [attribution and data notes](NOTICE.md).
