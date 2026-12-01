# scripts 管理与能力归并记录

日期：2026-10-26（Asia/Shanghai）。工作区：`/home/eai/Navigation/CMNav`，分支：`proto/pipeline`。

任务：落实《代码结构与命名规范》第 11 节，避免每次实验都新增一份训练、评测或报告实现。记录级别：工程迁移的 `pilot`，保留迁移前后源码；本轮没有运行科研实验。

规则来源：[代码结构与命名规范](代码结构与命名规范.md)、[Agent 执行规则说明](Agent执行规则说明.md)、[实验与结果记录规范](实验与结果记录规范.md)。

## 1. 完成范围

| 项目 | 迁移前 | 迁移后 |
| --- | --- | --- |
| `scripts/*.py` 文件数 | 24 | 24，保留旧名称兼容调用 |
| 脚本文本行数（含空行/注释） | 7,472 | 569 |
| 训练、评测、分析、报告入口 | 大量业务位于脚本，存在脚本间导入 | 21 个薄兼容入口，共 234 行，单个至多 21 行 |
| 数据与任务准备 | 3 个独立工具 | 保留，共 335 行 |
| 新实验入口 | 分散调用多个脚本 | 固定注册表 `cmnav experiment`，21 个能力/profile 组合 |
| 参数与历史条件 | 参数、固定历史条件和实现混合 | 参数配置、条件清单和显式 JSON 契约分别维护 |

文件名未删除是为了让已记录的命令逐步迁移。业务迁入包内并提取公共部分后，脚本只导入对应能力；这不是全项目代码量减少的指标。准备工具包括 `prepare_mp3d_data.py`、`download_test_data.py`、`build_supported_navigation_tasks.py`。

完整旧入口映射见 [scripts/README.md](../scripts/README.md)。本轮没有创建新的实验 Python 脚本；临时检查命令及日志归属于本次迁移产物。

## 2. 实际能力归属

| 能力 | 主要实现 | 共享方式与边界 |
| --- | --- | --- |
| 调用与配置 | `experiments.py`、`configuration/experiment.py` | 固定注册表，声明式 YAML/JSON；配置不能指定任意导入或 shell 命令 |
| 重放训练/checkpoint | `workflows/gcml_training.py` | 共享输入校验、模型构建与训练调用，保留两类保存协议 |
| 冻结评测 | `workflows/gcml_evaluation.py`、`evaluation/frozen_gcml.py` | 共享冻结条件、记录与对照检查；完整目标和机制条件显式区分 |
| 教师门控比较 | `workflows/gcml_gate_comparison.py` | 教师子目标权限及硬门/软门比较顺序独立保留 |
| 固定 Q 的 G 拟合 | `workflows/gcml_readout.py`、`methods/linear_readout.py` | 求解器、拟合编排、指标与文字报告分别维护；保留原 NumPy float64 SVD 与已有张量求解器的数值区别 |
| 多条件调度 | `workflows/condition_scheduling.py` | 读取条件清单，调用相同训练/评测能力，保留依赖和设备约束 |
| 读取、诊断、比较 | `analysis/` | 导航/候选记录、图诊断、可用性、训练及采集质量按职责组织 |
| 图表与报告 | `reporting/` | 分开分析、图表、文字；不同协议保留对应模板及契约 |
| 来源与归档 | `runtime/gcml_artifacts.py`、`runtime/source_snapshot.py` 等 | 输入指纹、冻结张量、源码恢复、状态与发布逻辑复用 |

现有 `diagnose-gcml-navigation`、`diagnose-gcml-subgoals` 等 CLI 保持可用。统一入口不改变模拟器真值、经验图辅助、教师目标的权限含义。

## 3. 后续实验怎么执行

在所属工作区使用所属环境：

```bash
cd /home/eai/Navigation/CMNav
.env/bin/python -m cmnav experiment --list
.env/bin/python -m cmnav experiment --operation train-gcml --profile replay -- --help
.env/bin/python -m cmnav experiment --config configs/experiments/train_gcml_3000.yaml --describe
```

流程约定：

1. 先寻找已有能力和输入格式；更换维度、种子、轮数、checkpoint、噪声或输出路径，使用新配置或条件记录。
2. 用 `--describe` 查看解析后的工作目录和参数。它不执行能力，也不验证模型质量。
3. GPU 运行使用 `.env-gpu/bin/python`；配置选择新的结果目录后，去掉 `--describe` 执行。要求 CUDA 的协议在设备不可用时失败，不默默切换 CPU。
4. 同时记录统一调用目录与实际训练/评测结果目录。分析和报告只读这些结果，报告指定新的输出位置。
5. 只有确实出现新算法、统计、格式或独立职责，才增加包内能力；继续复用数据和运行基础设施。旧脚本在已知调用者迁移完成后再考虑删除。

本轮提供三份未执行的配置示例：

- `configs/experiments/train_gcml_3000.yaml`：同一重放训练实现，3000 维、20 轮、GPU0。
- `configs/experiments/train_gcml_5000.yaml`：同一重放训练实现，5000 维、20 轮、GPU1。
- `configs/experiments/analyze_full_goal.yaml`：读取历史完整目标记录，显式声明 5 任务、64 候选，并指定新分析目录。

这些是入口和配置示例，不代表新实验结果，也未批准或启动新的参数扫描。示例引用现有历史输入，复制到其他 worktree 时必须修改并核对输入路径。

## 4. 保留的语义及显式变化

- CML/GCML 核心学习和规划机制未在本轮调整；保留 CPU/CUDA、种子、任务顺序、预算、冻结模型和对照约束。是否数值等价仍需后续运行验证。
- 固定经验曝光次数、历史任务/候选数、cohort、维度基准和旧默认 run 路径移入明确契约。新能力不能通过删除校验来接受含义不同的数据。
- 维度报告从协议读取维度列表、任务数及实际参数；子目标和机制报告仍适配其声明的历史格式。统一分发不代表所有模板都可用于任意新研究。
- GCML 报告从记录区分开始时 `no_plan` 与完成若干图边后 `no_plan`，不再把所有 `no_plan` 写为零步。
- 新报告拒绝替换已存在的同名产物。部分旧分析保留显式 `--overwrite`，后续实验应选择新目录，保留原始观察和结论。
- 固定读出 profile 包含源节点/汇点监督配对，因此提前拒绝无汇点图；学习率生成的条件名必须唯一；追加参考解要求源实验已完成。这些是输入与产物校验，不是学习规则变化。
- 本轮没有更改环境、重新采集数据、重训模型或重跑导航；未修改历史实验输出，也没有操作 `proto/data` 工作区。

## 5. 来源与记录

统一入口的每次实际调用使用：

```text
outputs/experiment_invocations/<UTC时间戳_随机后缀>/
  invocation.json        # 参数、输入配置身份、实现、解释器和完成/失败状态
  input_config.*         # 使用 --config 时保存原文件；解析后变动会被拒绝
  source/
    source.tar.gz
    source_manifest.json
```

能力自己的输出目录保留对应训练/评测/报告格式，调用状态 `completed` 只表示流程完成。`--list`、`--help`、`--describe` 不生成调用记录。

源码归档包含全部包内 Python、`pyproject.toml`、`configs/contracts/` 与 `configs/experiments/` 下非 `*.local.*` 的 JSON/YAML，及显式传入的包外入口。直接调用旧脚本不经过统一记录层，但迁移的各能力保留自身来源记录。源码快照不复制大数据，数据身份仍由能力的输入清单记录。

本次工程迁移的恢复入口：[`outputs/script_management/20261026T122532Z/`](../outputs/script_management/20261026T122532Z/)。

- `before.tar.gz`、`before_hashes.json`、`git_status.txt`、`git_diff.patch`：修改前源码及工作树状态，包含当时未跟踪实现；未以旧 commit 替代实际基线。
- `script_inventory.json`：迁移前脚本行数与依赖。
- `architecture_check.json`：当前 AST、脚本依赖方向和注册处理函数检查。
- `cli_checks.json`：命令帮助、能力列表和配置解析的完整输出。
- `after.tar.gz`、`after_hashes.json`、`change_manifest.json`：迁移后源码、文档与本轮相对基线的文件变化。
- `package_snapshot/`：使用新归档能力保存的包、契约和实际脚本来源。

`docs/` 仍被 Git 忽略，未改变现有跟踪策略；本轮归档显式保存这些规范和记录。工作树原有修改保留，未提交或重置已有工作。

## 6. 本轮检查与限制

| 检查 | 实际范围/结果 |
| --- | --- |
| Python AST | 117 个包与脚本文件可解析 |
| 脚本依赖 | 未发现包依赖脚本或脚本间业务导入 |
| 注册表 | 21 个注册处理函数均在对应模块定义 |
| CLI | 顶层帮助、能力列表、21 个新入口帮助、21 个兼容入口帮助、3 份配置解析，共 47 条命令退出码为 0 |
| 科研实验 | 未运行训练、导航、分析重算或新结果报告 |
| 测试与数值回归 | 未新增或运行测试；未验证迁移后训练数值/动作序列与历史完全一致 |

因此当前可以确认入口及静态结构已整理，不能宣称迁移后全部科研流程已经过真实执行。下次实际实验前，应针对所用能力进行必要的小规模数值与输入契约核对，并在新运行中记录；无需为目录整理重跑整批 GPU 实验。

此次依赖检查尚未安装为持续强制检查。后续 agent 仍需显式读取三份规范并遵守准入规则。
