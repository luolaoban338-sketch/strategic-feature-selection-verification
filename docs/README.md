# Technical guides

[Paper overview](../README.md) · [中文指南](README.zh-CN.md) · [Lean replay](../lean/README.md#replay-the-proofs)

## Implementation

| Question | Guide | Entry point |
| --- | --- | --- |
| Which risk is tested and under what assumptions? | [Reference procedure](THEORY.md) | [Risk score](../src/strategic_rc/risk.py) |
| How are supports selected and a candidate locked? | [Selection and verification](STAGE_ONE.md) | [Search](../src/strategic_rc/search.py) · [Selection](../src/strategic_rc/selection.py) |
| How do several candidates share a stream? | [Algorithms](ALGORITHMS.md) | [Families](../src/strategic_rc/family.py) · [Multiple testing](../src/strategic_rc/multiple_test.py) |
| How can I check published calculations or run the benchmark? | [Reproduction](../STAGE_TWO.md) | [Report](../scripts/paper_report.py) · [Benchmark](../scripts/run_benchmark.py) |

## A four-observation example

Run the following from the repository root in a fresh environment. The example reads [fixed inputs](../examples/pairs.jsonl) and a [cost segment](../examples/segment.json). Its two cells cross at different times. Joint approval occurs at the fourth observation with an upper p-value of `1/2`.

```bash
python -m pip install ".[test]"
python -B -m strategic_rc examples/segment.json examples/pairs.jsonl
```

For a family of candidates use [segment_family.json](../examples/segment_family.json). See the [input conventions](STAGE_ONE.md#input-units) before supplying scalar scores.

## Further analysis

These notes cover additional calculations with their own information and distributional assumptions. Page references in the technical notes and Lean guide refer to the earlier theory manuscripts. The links on the [paper overview](../README.md) identify results by name.

- [Constant raw stakes](STATIC.md) and [finite-law passage rates](RATES.md)
- [Predictable policies with partial information](ADAPTATION.md)
- [Joint power and early approval](JOINT_ORACLE.md)

The [earlier simulation archive](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/e7d2888b46f5684776fc642468926ebed44ee55f/STUDIES.md) keeps the earlier studies and notebooks together. The [legacy dependencies](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/e7d2888b46f5684776fc642468926ebed44ee55f/requirements-legacy.txt) apply only to that archive.
