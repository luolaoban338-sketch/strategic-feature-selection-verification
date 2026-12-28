# 论文代码阅读指南

[英文首页](../README.md) · [Lean 源码](../lean/) · [Python 实现](../src/strategic_rc/) · [复现说明](../STAGE_TWO.md)

## 从论文定位代码

| 结果 | 形式化证明 | Python 实现 |
| --- | --- | --- |
| Proposition 1　位置替代产生的偏差与严格反转区间 | [Risk](../lean/foundation/Risk.lean#L64) · [适用条件](../lean/README.md#proposition-1) | [偏差计算](../src/strategic_rc/bias.py) |
| Theorem 1　序贯误批控制及连续成本覆盖 | [Safety](../lean/foundation/Safety.lean#L18) · [Cover](../lean/Cover.lean#L73) | [序贯检验](../src/strategic_rc/sequential.py) · [成本单元](../src/strategic_rc/cover.py) |
| Theorem 2　给定矩条件下的单成本有限预算功效充分条件 | [Detection](../lean/foundation/Detection.lean#L501) · [Bridge](../lean/foundation/Bridge.lean#L151) | [历史赌注](../src/strategic_rc/history.py) · [功效界](../src/strategic_rc/power.py#L175) |

[Lean 索引](../lean/Lean_results.tsv)列出 387 条声明。[扩展证明](../lean/README.md#stage-ii-code-and-proofs)包括数值门槛复核、e-Holm、Fallback 和有限预算上界。极小极大反向结论与渐近分析仍依赖论文中的解析证明。

## 核查代码

在仓库根目录使用 Python 3.11 或更高版本，在独立环境中执行以下命令。

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/verify.py
```

该命令检查文件摘要和已有 Lean 证据，重新生成算术样例并运行确定性测试，无需实验数据。单独运行 [Lean 内核复核](../lean/README.md#replay-the-proofs)需要准备指定版本的 Lean 和 Mathlib。

## 核对图表和稿件

使用已有完整记录和 Tectonic 生成四张矢量图及配对表。输出目录须为新目录。

```bash
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

如需对照本地 21 页稿，安装 PyMuPDF 后在同一命令中加 `--pdf ../private/main.pdf`。加 `--source ../private` 可同时核对本地引文和编译日志。详见[分步命令](../STAGE_TWO.md#paper-exhibits-from-saved-records)。

Stage II.1 在训练集上确定公开数据的裁剪区间，信用数据以次月未违约为正类。每次枚举 255 个非空子集和 7 个岭惩罚值，按核验预算排序。主实验的赌注上限统一为 0.95。Credit 与 ACS 使用相同留出集比较 2,000 和 4,000 个核验标签。`fair.csv` 另存固定候选下的 0.50 和 0.95 对照。本版论文请用 `paper_report.py` 从保存的运行记录生成新报告。该命令在原始配对核验之后处理重尾绝对风险、联合错误数和暴露队列数，并核对同一提案上的 Endpoint、Static 与 ONS。冻结的基础汇总脚本与笔记本保留旧口径。完整核查还要用 `--paths` 指向此前保存的分歧路径，详见[复现说明](../STAGE_TWO.md)。

[技术文档](README.md) · [数据来源](../NOTICE.md) · [历史研究归档](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/e7d2888b46f5684776fc642468926ebed44ee55f/STUDIES.md)
