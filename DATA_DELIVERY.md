# CMNav 研究数据开发版交付

2026-10-22。版本 `mp3d_oracle_dev_v1` 已封存，主工程线可以直接用原有 `TrajectoryReader` 读取。交付包含一个 MP3D 场景的连续经验、32 个普通开发任务，以及 13 个通过实际执行验证的组合机制任务。它用于接口接入和机制开发，不是最终评测集或 CML 导航成绩。

2026-10-23 的多种子、双 GPU 和四场景扩展结果见 [DATA_SCALE_REPORT.md](DATA_SCALE_REPORT.md)：新增默认 72 条轨迹与 132 个按会话定义的组合任务实例。每个会话独立绑定记忆与任务；本页首轮封存版本及其原始输入保持不变。

## 消费入口

工作目录为 `/home/eai/Navigation/CMNav/.worktrees/proto-data`，分支 `proto/data`。所有新数据均位于该工作区内；主工作区只提供只读资产和官方任务输入。

| 用途 | 入口 |
| --- | --- |
| 总交付清单 | [release.json](data/research_deliveries/mp3d_oracle_dev_v1/release.json) |
| 默认学习与场景记忆输入 | [learning.json](data/research_deliveries/mp3d_oracle_dev_v1/learning.json) |
| 普通导航开发任务 | [ordinary_development.json](data/research_tasks/20261022_pilot_v1/ordinary_development.json) |
| 组合机制开发任务 | [mechanism_development.json](data/research_tasks/20261022_pilot_v1/mechanism_development.json) |
| 数据质量与完整性 | [quality.json](data/research_audits/20261022_pilot_release_v1/quality.json) |
| 任务筛选和来源 | [suite.json](data/research_tasks/20261022_pilot_v1/suite.json) |
| 特权证据重放结果 | [replay.json](data/research_replays/20261022_pilot_v1/replay.json) |
| 协议及后续扩展规则 | [DATA_PROTOCOL.md](DATA_PROTOCOL.md) |

原始经验目录：

```text
/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_runs/20261022T151658Z_13aac381
```

学习入口只引用连续 RGB-D／动作轨迹。世界位姿、共享锚点身份、follower 状态、任务证据与重放日志属于特权审计侧。普通任务和机制任务中的世界坐标由环境使用；正式策略只接收 A/B/C 协议允许的 PointGoal，不接收目标图像或目标真值节点。

本批经验全部指定为场景记忆构建数据。通用参数训练划分为 `unassigned`，不把相邻帧或重叠窗口随机划分后声称独立泛化。模型若使用审计字段作监督，需另建明确的监督协议。

## 采集和质量

| 指标 | 本次结果 |
| --- | ---: |
| 场景 | `17DRP5sb8fy` |
| 轨迹／reset | 6／6 |
| 真实动作／RGB-D 观测 | 960／966 |
| 每条轨迹 | 160 动作、161 观测，均预算截断 |
| 传感器 | 256×256 RGB，float32 米制深度，HFOV 90°，高度 1.25 m |
| 动作配置 | 前进命令 0.25 m，左右转向 30° |
| 前进／左转／右转 | 318／547／95 |
| 扫描动作 | 399，占总动作 41.56% |
| 实际三维路径长度 | 79.882 m |
| 前进碰撞 | 1／318，0.3145% |
| 前进后位移不超过 1 mm | 0／318 |
| 最长连续无平移 | 18 动作，包含正常转向 |
| 路标失败／恢复动作 | 0／0 |
| 采集耗时 | 26.08 秒，GPU 1 RTX 4090，不含规划和审计 |
| 原始运行目录 | 336,651,008 字节，约 321.06 MiB |

所有轨迹通过文件哈希、T+1 对齐、边界、全部图像和深度数组检查。没有伪造 STOP，也没有丢弃失败前进。旧版深度启发式数据使用不同的采集权限和预算，本次结果不能当作同条件策略对照。

采样 256 次后得到 110 个三维格子去重候选点；其中 80 个在测地 0.5 m 内有实际访问，比例为 72.73%。这是固定候选集合的覆盖，不能解释成房屋面积覆盖。候选邻域共观察到 594／1320 个方向桶。24 个路标均作为初始位置或抵达位置被访问；相邻抵达事件之间记录了 22 段有方向的实际经过。

采集范围是面积约 50.896 m² 的最大 NavMesh 连通区域，面积约 1.143 m² 的另一连通区域未采集。实际 Y 范围为 0.072–0.267 m，不支持跨楼层探索结论。经验审计图有 1 个弱连通分量、5 个经真实位姿验证的跨轨迹接续；弱连通不意味着所有方向均可达。同轨迹路标重访事件为 4 次，7 对轨迹共享至少一个候选邻域，具体间隔和视角差异在质量报告中。

![实际轨迹投影](data/research_audits/20261022_pilot_release_v1/paths.png)

[RGB 抽样预览](data/research_audits/20261022_pilot_release_v1/preview.gif) 每条选取 16 帧；完整数据没有降采样。

## 任务和组合证据

普通任务从官方 train 分片的 81,967 个任务中，以种子 271828 抽取候选并选择 32 个。已检查 ID 和近重复起终点；本次前 32 个均通过，没有根据经验覆盖筛选。原始官方 episode 内容保留，原文件未修改。这些任务已用于开发，应与未来最终评测任务及其近重复定义隔离。

组合候选是不同原始轨迹的起点与终点，共 30 个。筛选结果完整保存在审计文件：

| 结果 | 数量 |
| --- | ---: |
| 接受且真实重放通过 | 13 |
| 没有满足要求的多来源图证据 | 9 |
| 某条原始完整经历已包含有序起终点 | 4 |
| 不可达或测地距离小于 1 m | 4 |

接受集合中，7 个任务的最少来源段数为 2，6 个为 3；证据中涉及 2 或 3 条原始轨迹。任务测地距离为 5.17–16.76 m，证据动作数含 STOP 为 160–428。这里的最少来源段数相对于登记接续关系的经验图定义，不是对所有可能视觉关联的全局必要性证明。

经验图只使用真实动作边和经过验证的同位姿身份连接。全部原始完整轨迹另经宽松起点匹配排除检查，不能通过切窗口把已出现路线伪装成新组合。任务目标按测地成功区域匹配，不要求目标朝向。

13 条证据路线逐步实际执行并主动 STOP，全部到达成功区域。重放与所引用原始经验逐步比较，最大位置偏差为 0，最大四元数夹角约 0.00000242°。这验证了数据所声称的路径可执行性，不是视觉关联、CML 学习或自主规划的成功率。证据文件创建时的 `pending` 状态保留不改写；最终验证结果以独立 `replay.json` 及交付清单为准。

接续处的 5 对 RGB-D 帧完全一致。这一开发设计便于严格验证物理接续，也使地点匹配较容易；后续需要增加不同进入视角和位置扰动的对照，不能据此声称解决了一般视觉重定位。

证据验证额外消耗 3,935 动作、13 次 reset、4.07 秒。整个本轮实际模拟器交互为 **4,895 动作、19 次 reset**；其中只有 960 动作进入预探索学习经验。重放日志不得并入记忆或训练数据。

## 最小读取和主线兼容性

已使用主工程线 `/home/eai/Navigation/CMNav/.env/bin/python` 和其原有 `TrajectoryReader` 实际读取成功；无需合并本分支的采集代码。

```python
import json
from pathlib import Path
from cmnav.trajectories import TrajectoryReader

root = Path("/home/eai/Navigation/CMNav/.worktrees/proto-data")
manifest = json.loads((root / "data/research_deliveries/mp3d_oracle_dev_v1/learning.json").read_text())
for entry in manifest["trajectories"]:
    reader = TrajectoryReader(Path(entry["path"]))
    for transition in reader.transitions():
        obs = transition["obs"]          # 只有 rgb 和 depth
        action = transition["action"]
        next_obs = transition["next_obs"]
        # 根据本方法协议进行特征提取或场景记忆构建。
```

实际可运行的窗口读取示例：

```bash
cd /home/eai/Navigation/CMNav/.worktrees/proto-data
/home/eai/Navigation/CMNav/.env/bin/python -B scripts/read_research_delivery.py \
  --manifest data/research_deliveries/mp3d_oracle_dev_v1/learning.json
```

两份任务文件也已用主线环境的官方 `PointNavDatasetV1.from_json` 加载，分别为 32 和 13 个唯一 ID，全部引用存在的场景资源：

```python
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1

tasks = PointNavDatasetV1()
tasks.from_json(
    (root / "data/research_tasks/20261022_pilot_v1/mechanism_development.json").read_text(),
    scenes_dir="/home/eai/Navigation/CMNav/data/scene_datasets",
)
# 将 tasks.episodes 接入导航运行器。RGB-D、目标接口、STOP 与预算按协议配置。
```

## 版本和复现

采集源码提交 `06aaa91`，任务生成与重放提交 `91947c3`，最终质量审计提交 `d65d3e2`，封存提交 `a0e2aff`。各阶段记录完整提交、源码哈希和配置；原始运行另含 Python 依赖快照。正式封存包含 2,004 个输入文件的大小和 SHA-256。`verify` 会检测文件修改、增添和删除；这是内容校验与只读消费约定，不是文件系统写保护。

```bash
cd /home/eai/Navigation/CMNav/.worktrees/proto-data
.env/bin/python -B -m cmnav.research_data verify \
  --delivery data/research_deliveries/mp3d_oracle_dev_v1
```

配置模板为 `configs/oracle_collection.yaml`。本机 `configs/oracle_collection.local.yaml` 指向 `configs/mp3d_data.local.yaml`，后者只读引用主工作区场景与官方任务，`project_root` 仍为数据工作区。已保存的实际配置也在原始运行的 `audit/plan.json` 中。复现采集会产生新目录：

```bash
.env/bin/python -B -m cmnav.research_data collect \
  --config configs/oracle_collection.local.yaml \
  --plan data/research_plans/791d422e66904f7787777c6001f9260a.json
```

随后使用 `python -m cmnav.research_data audit/tasks/replay/freeze`，为各阶段指定新的输出目录；命令帮助列出必填参数。不得覆盖已完成的原始运行和已封存交付。全量 **224 项测试通过**，包括动作异常计数、错误 STOP、接续审计、原始经历排除、文件篡改检测和封存前验证。

一次交付尝试因清单键排序产生误报，已修复并加入回归测试。未通过的封存尝试保留在 `data/research_deliveries/.failed_mp3d_oracle_dev_v1_inventory_order/`，含失败说明，不是消费入口；原始经验无需重采。

## 后续研究和正式版本

首轮已经交付可读取的基础经验和条件明确的机制开发任务。开发参数仍需消融：扫描占 41.56% 预算，应比较朝向经验收益与空间覆盖代价；候选邻域尚有 30 个未访问；当前严格接续来自精确重复位姿，对自然重访的关联难度覆盖有限。

多场景扩展时先准备 MP3D Habitat 资产并按场景划分通用训练、开发与最终评测。分别冻结每场景预探索预算、任务集合、模型适应权限和采集规则。对多个可导航区域分配独立 reset，不引入虚假运动连接。评测场景可允许有限预探索，但不能回流训练或使用最终任务结果调采集参数。

主工程线应从同一份原始经验构建各方法记忆，使用固定快照、任务内扩图后丢弃增量，并保留 Frozen Map。导航日志需记录新增关系；机制集上的在线成功须区分预存关系利用和现场发现。最终版本的场景数量、正式预算和参数将在开发证据充分后另行冻结。
