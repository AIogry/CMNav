# 2026-10-25 数据预算实验与参考图交付

`proto/data` 已完成 P0 固定独立审计、P1 两个大场景的 6/12/24 条预算实验，以及 P2 原始经验参考图。验收使用文件契约、确定性图搜索和模拟器物理重放，不依赖 GCML 当前成功率。未训练或评价 GCML，也未冻结正式 61 个 train 场景的训练预算。

## 消费入口

- [统一目录 index.json](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_catalog_v1/index.json)：18 个条件，每个 `session_key` 绑定自己的 `learning_manifest`、`task_suite`、环境配置与审计。
- [预算与成本 summary.json](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_catalog_v1/summary.json)、[覆盖曲线 PDF](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_catalog_v1/coverage_curve.pdf)。目录含 SHA256 seal。
- [固定点与完整审计](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_fixed_audits/20261025_budget_v1/summary.json)。
- [参考图诊断入口](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_graph_diagnostics/20261025_v1/index.json)及[从原始来源重建后的验证](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_graph_diagnostics/20261025_source_reverification_v1/verification.json)。
- [执行记录](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_ladder_v1/spec.json)与[配对分析](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_ladder_v1/budget_analysis/summary.json)。原 `20261025_independent_workplan_v1.json` 保留执行前的 `prepared_not_launched` 历史状态，实际完成情况以执行批次为准。

每个场景、seed 应选一个预算条件构建场景记忆。不同预算包含相同前缀，不应叠加为独立样本；不同 seed 的记忆也不能混合后继续沿用原组合任务标签。所有会话仍是 development，通用参数训练划分未分配。

## 数据量与真实交互成本

复用两个场景的六个 6 条基线，新增各三个 seed 的 12 条和 24 条条件，共 12 个会话。采集器仍为 `oracle_waypoints_v1`：官方 `ShortestPathFollower` 执行真实动作，自定义真值辅助路标、重访和接续规划；本轮仅改变轨迹总条数，候选点、路标、起点、扫描、传感器和动作参数保持对应一致。

| 项目 | 本轮新增物理记录 |
| --- | ---: |
| 轨迹 / 真实采集动作 | 216 / 34,560 |
| RGB-D 观测 | 34,776（每条 160 动作、161 观测） |
| 原始运行字节 | 11,788,383,335（10.98 GiB） |
| 采集 reset | 216 |
| 证据重放任务 / 动作 / reset | 834 / 207,871 / 834 |
| 采集与重放合计 | 242,431 动作、1,050 reset |

重放动作包含证据路线及末尾真实 STOP，未计入默认学习经验。每卡一个会话并行。两档采集组共 1,225.78 秒（20.43 分钟），审计、任务生成、重放和封存两组共 273.05 秒（4.55 分钟）；不含独立 CPU 审计、分析及人工检查间隔。这是本次批次实测时长，不是与串行随机配对的加速率测量。

18 对预算比较（每个 scene/seed 的 6→12、6→24、12→24）全部通过：必需计划字段、完整共有动作、位姿、RGB-D 文件和身份连接一致，包括 D7 的跨 GPU 条件。18 条件实际累计采集 40,320 动作；扣除条件间已验证的重复前缀后，六个 24 条会话包含 144 条、23,040 动作，其中相对六个基线会话真正新增的是 **108 条记录、17,280 动作**。这里仅扣预算前缀，仍保留正常重访与同 seed 内相关性，不称独立样本。

## 固定分母下的覆盖收益

每场景先以独立审计种子抽取 4,096 次 NavMesh 点，按 0.25 m 三维格去重；仅审计最大连通区域。pRb 的固定分母为 2,030 点，D7 为 3,207 点。采集规划器不能读取这些点。点到实际观测位置的测地距离不超过 0.5 m 算访问，朝向另分 12 桶；高度按固定 2 m 区间检查，不称语义楼层。

| 场景与指标（三 seed 均值） | 6 条 | 12 条 | 24 条 |
| --- | ---: | ---: | ---: |
| pRb 位置覆盖 | 37.83% | 58.65% | 63.76% |
| D7 位置覆盖 | 14.42% | 30.06% | 38.48% |
| pRb 点-朝向覆盖 | 14.69% | 22.91% | 28.04% |
| D7 点-朝向覆盖 | 4.05% | 7.77% | 11.44% |

![固定审计点覆盖随轨迹预算变化](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_catalog_v1/coverage_curve.png)

增加预算确实有收益，但边际收益下降。每新增 1,000 动作访问的新点，pRb 从 6→12 档的 440.28 点降至 12→24 档的 53.99 点；D7 从 522.57 点降至 140.63 点。不同场景分母不同，点数主要用于场景内比较。

pRb 末 12 条轨迹中，每条唯一访问点集合与之前轨迹的重叠合计为 6,405/6,716（95.37%）。这是轨迹-点访问重叠，不是重复动作率或卡住率。24 条仍有高度区间欠覆盖，不能把更多同路段扫描当作空间缺口已消除。三 seed 仅为开发重复，不构成充分统计检验；覆盖也不是整屋面积比例。

## 运动质量与保留的问题

12 个会话全部完整并封存；前进碰撞 **31/17,746（0.175%）**，前进位移不超过 1 mm 为 **0**。204 个经认证的 reset 接续点均为 RGB-D 字节一致。这验证精确状态复现，不代表自然不同视角重访已被视觉模型识别。

共有 **21 次 `segment_budget` 路标失败**，触及既定单路段 96 个导航动作上限，随后实际执行 42 次恢复转向。没有 `no_progress` 或 follower 错误；这些路标失败被完整保留并计费，没有导致会话被替换或轨迹提前截断。低碰撞不能替代对这类预算限制的分析。

[逐事件诊断](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_ladder_v1/waypoint_budget_diagnostics.json)确认：21 个窗口均恰好执行 96 次导航动作，最后 24 步仍缩短测地距离 3.94–5.69 m，重建停滞计数最大仅 6 步；窗口内有 5 次前进碰撞，但无前进零位移。扣除 12/24 条重复前缀后是 19 个事件。最接近目标的一次余距 0.209438 m，略大于 0.2 m 到达半径时触发上限。证据表明上限截断了仍有进展的路段；需要单独保持起点位姿与目标不变的延长上限对照，不能把它们统称为卡住，也不能直接承诺加上限必然成功。

## 组合任务与参考图

任务对每个实际提供的完整记忆重新筛选，未合并会话。三个 seed 合计如下；分母随轨迹数按 n(n−1) 增长。

| 场景 | 6 条接受/候选 | 12 条接受/候选 | 24 条接受/候选 |
| --- | ---: | ---: | ---: |
| pRb | 33/90 | 97/396 | 300/1,656 |
| D7 | 35/90 | 119/396 | 318/1,656 |

新增 12 个会话共 **834 个按会话定义的机制任务实例**，全部实际重放通过。这些不是 834 个独立、未经筛选的官方任务。任务总数增长不能单独证明质量改善：12 条档接受率为 216/792，24 条档为 618/3,312，分母与相关性均不同。

原六基线的 68 个固定任务在 12、24 条记忆中全部仍满足整条经历排除和登记图多来源条件。保留分析引用原物理重放及一致前缀，不声称该分析重新执行了物理重放。新任务的 834 次物理重放另有完整证据与成本。

普通任务沿用每场景独立选定的 32 个官方开发任务：新增会话中共有 384 个任务实例，但仅 **64 个不同的 `(scene_id, episode_id)`**。普通任务不反馈采集规划，仍不充当最终评测集。

P2 从六个旧基线导出 5,796 个观测节点（含 terminal）、5,760 条成本为 1 的真实单向动作边、60 条成本为 0 的有向认证身份边。共有 **288 个精确节点查询**，240 可达、48 在给定经验图中不可达；六类各 48 个，涵盖同起终、零动作身份、短路、长路、跨轨迹和不可达。

0-1 BFS 与独立 heap Dijkstra 的完整起点距离映射一致；来源重建验证拒绝伪造边、错误身份凭据及缺失源文件。查询均为 `graph_only`，没有为这些新查询另做物理重放。经验图不可达不等于环境物理不可达，原始真值图也不是 GCML 已学会的抽象图。

## 读取与验证

默认学习入口只含 RGB-D 和真实动作；真值位姿、固定点、身份边、任务证明和查询答案均为特权诊断，不自动成为训练监督。数据 schema 仍为 1；RGB 为 uint8 H×W×3，深度为米制 float32 H×W。

主线已将 reader 移至 `cmnav.data.trajectories`，本分支仍为 `cmnav.trajectories`。读取示例已兼容两者，仅在新模块本身不存在时回退。可用主线环境直接运行：

```bash
/home/eai/Navigation/CMNav/.env/bin/python \
  /home/eai/Navigation/CMNav/.worktrees/proto-data/scripts/read_research_delivery.py \
  --manifest /home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_ladder_v1/budget_pRbA3pwrgk9_104759_24/delivery/learning.json
```

[消费者验证报告](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_batches/20261025_budget_ladder_v1/consumer_compatibility.json)确认全部 216 条轨迹的契约、首尾帧与窗口读取，以及官方 loader 对 384 个普通任务实例和 834 个机制任务实例的加载。实际 reader 路径和 SHA 随报告保存。首次验证脚本误把深度形状写成 H×W×1，其失败报告完整保留在批次的 `failed_consumer_compatibility_shape_assumption/`；纠正验证假设后重验通过，未修改采集数据。

全项目测试 **251 passed**。固定审计另验证完整数组、原始计划哈希、点集、来源和 seal；预算配对分析保存 83,985 个来源文件哈希。六个参考图在强化来源验证后再次全部通过，原封存文件没有改变。

## 下一步

pRb 已准备 **路标上限 16→32** 的三 seed 单因素对照：[执行前计划](/home/eai/Navigation/CMNav/.worktrees/proto-data/data/research_plans/20261025_landmark32_pilot_v1.json)。仍为每会话 24×160 动作，候选点 256、0.75 m 去重格、1.5 m 间距、连接点上限 8、扫描和选择策略不变；CPU 规划实际生成 32 个分散路标和 8 个连接点，候选、几何、初始位姿及前 16 个分散路标保持一致。连接点位置可随路标集合派生变化。

该对照 **尚未采集**，预计 3 个会话、72 条、11,520 个新动作，证据重放另计。它检验增加路标是否改善同预算覆盖，不预设优于其他策略；同时观察 96 动作路段上限的影响，不能把两个因素同时修改后归因于路标数量。D7 保留独立判断。

另外先以本次 19 个去重失败窗口准备有界的路段上限诊断，固定原起点、朝向和目标，单独改变上限并核对共有动作前缀。这是特权执行诊断，不把其追加动作悄悄并入旧学习记忆，也不在原数据上改写失败标签。

之后再分别检查候选密度、扫描调度和自然重访，稳定后进入约 10–12 个 train 场景的确认试点。GCML 调试不阻塞这些数据工作；训练效用、自然视觉关联和最终训练充分性仍待主线验证。
