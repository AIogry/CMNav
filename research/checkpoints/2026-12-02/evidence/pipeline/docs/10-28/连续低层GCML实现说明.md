# 连续空间低层 GCML：首版实现说明

日期：2026-10-28。状态：代码已实现并静态审阅，未运行校准、导航实验或测试。

## 1. 本次实现的范围与来源

本次提供可单独调用的连续空间低层，为后续拓扑 landmark 高层提供位置到位置的规划接口。输入是已知二维坐标、场景边界和矩形障碍，输出是连续坐标组成的空间路径。坐标可以取任意实数，并非离散图节点编号；计算中仍使用有限步长的数值积分。

核对的官方来源为 [LH-cbicr/GCML 的 gcml_grid_cell.ipynb](https://github.com/LH-cbicr/GCML/blob/ff76859b71a2bc2056b50f5e052475351c007f76/gcml_grid_cell.ipynb)，固定提交 `ff76859b71a2bc2056b50f5e052475351c007f76`。源文件 SHA-256 与适配差异保存在 [来源契约](../../configs/contracts/gcml_spatial_reference.json)，MIT 许可在 [licenses/GCML-MIT.txt](../../licenses/GCML-MIT.txt)。官方 notebook 仅下载并阅读，没有直接执行。

**该空间示例与此前抽象图的 Q/V/W/G 训练机制不同。** 它通过解析网格细胞编码构造状态，用有限差分校准方向读出 W，再从目标与当前位置的编码差得到连续方向。没有学习得到的 G、V 或按轨迹更新的 W。Notebook 中 plateau/place-cell 权重用于另一个响应可视化，不参与导航；`gcml_tiling.ipynb` 对应物体拼块组合，不是空间网格导航。本实现遵循已核实的空间示例，不据此声称复现了原论文的所有连续空间实验。

因此，本版的动作是 **二维连续方向**，四个评分只是 Up/Down/Left/Right 基底，既不是抽象图出边，也不是 Habitat 的转向/前进指令。已知坐标使重新编码成为可能；视觉定位、障碍发现、机器人运动学和 MP3D 控制接入不在本次范围中。

## 2. 模型计算

对位置 \(p=(x,y)\)，第 \(i\) 个网格细胞为

\[
g_i(p)=\frac{2}{3}\sum_{j=0}^{2}\cos\left[
\frac{4\pi}{s_i\sqrt{3}}u_j^T R(\theta_i)(p-\phi_i)\right],
\quad u_j=(\cos(j\pi/3),\sin(j\pi/3)).
\]

默认生成 1000 个细胞，尺度均匀分布于 `[0.02, 8]`，相位位于 `[0,4]²`，朝向位于 `[0,π/3]`。导航保留尺度最大的 10%，所以默认**实际导航编码是 100 维**。改变池大小时取 `ceil(n_grid_cells × retained_fraction)`，此舍入规则明确写在配置中。坐标、尺度和积分步长使用同一种自定义距离单位。

在场景完整矩形范围的 50×50 网格上编码，计算每个轴的前向有限差分均值：

\[
D_x=\operatorname{mean}\frac{g(x+\Delta x,y)-g(x,y)}{\Delta x},\qquad
D_y=\operatorname{mean}\frac{g(x,y+\Delta y)-g(x,y)}{\Delta y},
\]

\[
W=[D_y,-D_y,-D_x,D_x]\in\mathbb R^{d\times4}.
\]

校准网格覆盖障碍内的坐标，与官方示例一致；W 不包含障碍合法性标签。目标位置、任务路线和最短路都不参与校准。本版没有 optimizer、epoch 或轨迹采样训练。

推理为

\[
u=(g(p_g)-g(p))^T W,\qquad \tilde u=u+\sigma\epsilon,\quad\epsilon\sim\mathcal N(0,I_4),
\]

\[
v=\operatorname{normalize}([\tilde u_R-\tilde u_L,\ \tilde u_U-\tilde u_D]),
\quad p' = p+h v.
\]

零向量返回零方向；每步积分后按实际新坐标重新编码。没有潜空间 V 累积、最近节点吸附或学习到的 G 门控。模型计算使用 PyTorch buffers，支持 `float32`/`float64` 和显式 CPU/CUDA 设备；默认 `float64`，更接近官方 NumPy 的数值精度。PyTorch 的随机初始化不承诺与 NumPy 同一个整数 seed 逐值一致。

## 3. 规划与几何规则

规划器生成有限数量的候选，每条最多一定数量的积分提议。默认 16 条、每条 2000 步、步长 0.05、到达容差 0.1、连续原地 40 步终止。完整提议受阻时依次尝试 x/y 轴滑移，再尝试原位移的 `0.5/0.25/0.1`。所有候选线段都经过完整碰撞检查；零滑移不会挡住后面的有效方案。

- 地图是明确提供的已知几何，方法标记为 `geometry_assisted`。不把这一能力称为学习得到的地图或 G。
- 矩形障碍是闭集，相切也算碰撞。`clearance` 为矩形的 L∞ 膨胀及外边界内缩，不是圆形机器人的精确欧氏偏置。
- 到达需要距离在容差内，且终点到目标的线段可通行，避免隔墙误报。该线段不会追加到路径；保存真实终点，不瞬移到目标。
- 从成功候选中选取实际折线长度最短者；同长再按提议步数、候选编号排序。这只是候选间比较，没有最短路最优保证。
- 没有成功候选返回 `no_candidate` 和空的选中路径；失败候选仍完整保存，分别标明 `stalled` 或 `depth_exhausted`。这些状态不表示证明了目标不可达。
- 每个候选有独立噪声流，增加候选数不会改变已有候选的噪声前缀；不同 GPU/批大小的浮点路径不承诺逐位相同。

噪声是**原始评分的绝对尺度**。示例配置用 `noise_std: 30`，来自官方障碍示例的数值，但本版没有加入其手工墙面势场，因此不能视为同条件复现，更不能视为已调优参数。不得直接与此前离散 GCML 的 `.02` 等噪声比较。可在同一 checkpoint 下单独改变噪声与预算。

## 4. 文件职责与公共接口

| 文件 | 责任 |
| --- | --- |
| [methods/spatial_gcml.py](../../src/cmnav/methods/spatial_gcml.py) | 编码、W 校准、评分、方向合成、模型保存/读取 |
| [memory/spatial_map.py](../../src/cmnav/memory/spatial_map.py) | 不可变连续地图，点/线段/路径合法性与长度 |
| [planning/spatial_gcml.py](../../src/cmnav/planning/spatial_gcml.py) | 候选生成、几何积分、预算、停止及选路 |
| [data/spatial_tasks.py](../../src/cmnav/data/spatial_tasks.py) | 严格 JSON 问题协议及任务读取 |
| [evaluation/spatial_planning.py](../../src/cmnav/evaluation/spatial_planning.py) | 独立重算选中路径的合法性、长度与成功 |
| [workflows/spatial_gcml.py](../../src/cmnav/workflows/spatial_gcml.py) | 校准/规划流程、来源记录与产物写入 |
| [experiments.py](../../src/cmnav/experiments.py) | 统一注册 `spatial-gcml/calibrate` 和 `spatial-gcml/plan` |

底层复用入口为 `SpatialGCMLPlanner(model, spatial_map, config).plan(start, goal, seed=...)`。高层以后通过 landmark 的坐标映射提出局部请求，使用结果中的成功状态、路径和失败原因；不需要直接访问模型 W 或修改低层规划循环。本次没有占位的层间框架，也没有迁移旧的离散层次实现。

模型 checkpoint 保存编码池、保留索引、W、原始校准域、分辨率和固定来源。加载使用 PyTorch `weights_only=True`，检查 schema、形状、有限值、索引与来源。校准域必须与规划地图边界一致；域内障碍可以变化，因为 W 不学习障碍。地图本身的身份由独立指纹保存。

## 5. 配置与运行方式

[示例问题](../../configs/contracts/spatial_gcml_example_problem.json) 人工指定一个 4×4 的二维区域、中央带通道的墙和五个位置查询：局部、穿门、下方绕行、反向绕行、对角。它是开发配置，不是 MP3D 数据，也没有形成新的实验结果。实际场景输入后续放在 `data/`，运行时冻结到对应 `outputs/`。

在 `/home/eai/Navigation/CMNav` 下，可先仅查看调用参数：

```bash
.env-gpu/bin/python -m cmnav experiment --config configs/experiments/calibrate_spatial_gcml.yaml --describe
.env-gpu/bin/python -m cmnav experiment --config configs/experiments/plan_spatial_gcml.yaml --describe
```

实际运行时去掉 `--describe`，先执行校准再规划。默认 `cuda:0`，可配置为 `cuda:1`；请求的 GPU 不可用时会明确失败，不自动退回 CPU。每次使用新的 `output`，并让规划配置引用对应的 `model.pt`；已有目录拒绝覆盖。这些命令本轮没有执行。

每次运行保存：

- `problem.json`、`inputs.json`：冻结的问题配置及来源 SHA-256；规划还记录 checkpoint 的路径与 SHA-256。
- `config.json`、`model_config.json`、`runtime.json`：完整参数、实际设备、精度与环境；规划另有 `planner_config.json`。
- `source.tar.gz`、`source_manifest.json`：源码、声明式契约与许可快照。
- 校准的 `model.pt`；规划的 `planning/task_0000.json` 等任务文件。
- `summary.json`、`manifest.json`：任务评测、运行状态、时间和产物哈希；异常保留 `error.txt`。

任务文件保存所有候选坐标路径及终止原因。默认逐步记录：原始四方向评分、噪声、加噪评分、合成方向、拟议坐标、实际坐标、碰撞拒绝次数、滑移/缩步方式和目标距离。`--no-trace` 可去掉逐步评分明细，仍保留候选路线与统计。无成功候选时也保留这些信息，便于分清评分问题、几何卡住和预算耗尽。

## 6. 当前完成度与下一步

本轮完成可调用的低层实现与标准入口；只做源码静态审阅和语法/配置静态检查，没有运行测试、校准、规划或 GPU 实验，没有新增成功率结论。

下一步应先单独验证连续低层：空旷区域方向读出、带障碍局部路径、模型保存读取一致性与完整失败记录。基础行为清楚之后，再接 landmark 坐标和高层子目标调用；其中低层可完成范围、不同子目标间的状态衔接与总预算应另行明确。
