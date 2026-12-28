# 可认证的战略特征选择

**[Stage II.1 论文代码](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/paper)** · [Lean 4 证明](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/lean/README.md) · [中文说明](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/docs/README.zh-CN.md) · [复现流程](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/STAGE_TWO.md)

21 页英文稿对应 [`paper` 分支的 a186fe1 版本](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/a186fe13f18d483549b3ad6b59eb4eb72b6efb07)。默认分支保留早期研究。请从下面的独立目录进入论文版本，在 Python 3.11 或更高版本的环境中执行核查。

```bash
git clone --depth 1 --single-branch --branch paper https://github.com/luolaoban338-sketch/strategic-feature-selection-verification.git sfs-paper
cd sfs-paper
python -m pip install -r requirements.txt
python -B -X utf8 scripts/verify.py
```

- [三项理论结果的证明与代码对照](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/docs/README.zh-CN.md)列出各项 Lean 证明覆盖的范围。重新运行证明内核请看[复核步骤](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/lean/README.md#replay-the-proofs)。
- [主表统计](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_statistics.py)处理重尾损失和联合错误分母。[配对诊断](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_diagnostics.py)核对 Endpoint、Static、ONS 和预算筛选造成的模型变化。
- [论文报告程序](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/blob/paper/scripts/paper_report.py)从已完成的运行记录生成四幅图和配对表。需安装 Tectonic，将下方的输入路径换成含有收据、协议和 CSV 的目录，输出使用新目录。

```bash
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

如果从头运行基准，请在结束后将同一运行目录传给上述命令。基础导出和 Notebook 保留早期统计口径。原始划分记录、逐步诊断与论文稿件保留在本地。

## 早期工作

[Stage II](STAGE_TWO.md) · [Stage I](STAGE_ONE.md) · [研究索引](STUDIES.md)

<details>
<summary>展开 main 分支早期版本的说明、证明和命令</summary>


[Lean 源码与复现](lean/README.md) · [当前算法](src/strategic_rc/) · [Stage II 基准](STAGE_TWO.md) · [单元测试](tests/) · [分析 Notebook](notebooks/Stage_II.ipynb)

**[Stage II 形式化核验](lean/README.md#stage-ii-code-and-proofs)** 包括[数值漏批复判](lean/ReplayBridge.lean#L19)、[e-Holm 联合控制](lean/JointDecision.lean#L208)、[Fallback 额度转移](lean/Fallback.lean#L230)和[有限预算功效上界](lean/PowerCeiling.lean#L205)。共 25 个模块、387 条定理和引理，其中有 27 条由实际 Python 输出生成的精确算术命题。通用证明有明确的舍入和抽样前提，未形式化验证浮点硬件、Python 解释器或研究实验。

## 使用已保存的记录复核 21 页稿件

[一键入口](scripts/paper_report.py) · [四张矢量图](scripts/plot_figures.py) · [配对分析](scripts/paired_tables.py) · [论文核查](scripts/check_paper.py) · [依赖和分步命令](STAGE_TWO.md#paper-exhibits-from-saved-records)

已有完整 Stage II 记录时，在安装仓库依赖和 Tectonic 后运行以下命令。输出路径必须是新目录。该入口只读已有记录，不拟合模型或重新抽样。

```bash
python -B -X utf8 scripts/paper_report.py --run ../saved-run --out ../paper-report
```

如持有本地稿件，安装 PyMuPDF 后可在同一命令中加 `--pdf ../private/main.pdf` 核查图、表、排版和链接。另加 `--source ../private` 可检查书目及编译日志。TeX 依赖已缓存时加 `--cached` 进行离线绘图。仓库不含英文稿、原始逐次记录或本地输出。该流程复核已保存的研究结果，无法测量后续算法改动的影响。

## 运行完整基准

使用 Python 3.11 或更高版本。先安装依赖，再从仓库根目录运行。输入、实验记录和导出目录须相互独立，运行目录须为新路径。

```bash
python -m pip install -r requirements.txt
python -B -X utf8 scripts/run_benchmark.py --data ../sfs-data --run ../sfs-run --out ../sfs-report --workers 8 --seed 26122702 --splits 400 800 1400 2000 2800
```

该命令从数据准备运行到图表导出。`--splits` 控制总预算 4,000 下分给验证集的标签数，余下标签用于核验。仅检查代码和既有 Lean 证据时运行 `python -B -X utf8 scripts/verify.py`。完整的 Lean 内核重检有[独立入口](lean/check_lean.py)。

复现原 v2 记录请使用[冻结版本](https://github.com/luolaoban338-sketch/strategic-feature-selection-verification/tree/ae4d984c363eb084225f33df60d86e4ad7102883)。新版增加了[门槛复核和逐单元追踪](STAGE_TWO.md#decision-audit)。已知反例已通过回归测试。保守区间仍可能晚于精确路径批准。完整研究尚未用新版重跑。

保留原静态对照。新增[共同上限比较](STAGE_TWO.md#interpreting-comparisons)固定划分、核验顺序和选模方式，分别考察批准、标签消耗及部署损失。原记录仅支持较小的配对比较。运行时请指定全新或空白的报表目录，保留原始数据缓存可供离线复用。

## 早期研究记录

目前的[模块化代码与运行说明](README.md)和[算法核查说明](ALGORITHMS.md)已独立发布。下文只记录早期模拟研究。

[English](LEGACY.md) · [分阶段成果目录](STUDIES.md) · [最新中文解读](outputs/sfs_b13_20261225/READ_ME.md) · [英文报告](outputs/sfs_b13_20261225/SFS_Budget_20261225.pdf)

本仓库收录 2026 年 12 月 18 日至 25 日的研究成果。研究从复现《Strategic Feature Selection》的图 3 和图 4 出发，依次讨论操纵成本估计有偏差时如何选特征，能否联合选择训练样本与特征，以及如何用有限的独立标签核验新模型。

## 3,840 个核验标签怎样分配？

**在这次模拟的三个先判方案和主要对照中，把全部标签留给 A90 核验，预测收益最高。** A90 用已有的训练信息选择核验方法。先判方案先拿一部分新标签判断异常方向，再用剩余标签核验，即使没有报警也不回收先判标签。

下表按双侧、正向、负向异常等权汇总。误放指一次决策中曾放行至少一个常规总体误差超过参照模型 A 的 101% 的提案，之后被替代也计入。预测收益等于相对 A 降低的最坏情形总体均方误差，乘以 10,000。

| 方案 | 先判标签 | 核验标签 | 每万次误放 ↓ | 预测收益 ↑ |
|:--|--:|--:|--:|--:|
| 全量 A90 | 0 | 3,840 | 1.186 | 27.60 |
| S960 | 960 | 2,880 | 1.297 | 26.97 |
| S1536 | 1,536 | 2,304 | 1.643 | 26.35 |
| S2178 | 2,178 | 1,662 | 1.879 | 25.38 |
| 另一个全量对照 D80 | 0 | 3,840 | 1.736 | 27.03 |

![三种先判方案相对全量 A90 的配对变化](outputs/sfs_b13_20261225/figure/paired.png)

先判 960 个标签时，相对全量 A90 每万次误放增加 0.111 次，36 项比较校正后的近似同时 95% 区间为 [−0.142, +0.365]，差异仍不明确。先判 1,536 和 2,178 个标签时，相对全量 A90 的误放风险都上升。换成 D80 对照，960 档出现少误放与少获得预测收益之间的取舍。

研究有 4,096 个独立区组，每组包含 256 次条件决策。当前证据未能确认误放风险低于每万次 2.5 次。这些结果限于指定的模拟分布、规则和分配方式。

- [计算方法与区间](outputs/sfs_b13_20261225/METHODS.md)解释分配、核验和误放定义。
- [交互页](outputs/sfs_b13_20261225/index.html)可以调整异常方向占比、误放代价及全量对照。请先下载仓库，再用浏览器打开本地文件。
- [先判次次正确的假设分析](outputs/sfs_b13_direction_20261225/README.md)拆分方向判断错误与标签成本，属于事后诊断。
- [英文复算笔记](outputs/b13_notebook_20261225/Figure4_budget.ipynb)和[主要比较表](outputs/sfs_b13_20261225/tables/primary.csv)保留可核对的数值。

## 如何复算

在仓库根目录下使用 Python 3.10 或以上版本运行以下命令。请保留 Python 断言。

```bash
python -B -X utf8 verify.py
```

程序仅用标准库，先检查文件指纹，再重建四种配额、执行 7 本分析笔记并复核 3 项补充计算。无需下载原始输入或重新训练模型。另有 2 本图 3 和图 4 中文注释笔记，保留上游代码和执行结果，单独列在[成果目录](STUDIES.md)中。

公开版保留了研究代码、结果表、图表、报告和复算材料。批量训练记录、大型二进制中间文件和原始输入没有随仓库分发。为方便跨机器使用，公开版方案使用相对路径，引用这些方案的复算笔记同步更新了校验值。研究数值表按原文件保留。上游来源和适用许可见[来源说明](NOTICE.md)。

</details>
