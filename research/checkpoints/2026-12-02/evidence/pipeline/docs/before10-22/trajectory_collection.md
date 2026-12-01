# 探索轨迹采集与离线读取

更新日期：2026-10-22（Asia/Shanghai）。本文说明第一版采集接口和文件契约。已通过全量 209 项测试，以及真实 MP3D 的 2 条 × 64 动作采集与重复一致性验证；结果见 [验证记录](milestone_02_validation.md)。默认 10 条 × 500 动作的开发采集也已完成并通过读取审计，见 [开发采集记录](mp3d_pilot_10x500.md)。

正式研究选择见 [轨迹协议](trajectory_protocol_v1.md)。本模块负责生成与读取探索经验，不包含 CML 训练、地图关联或导航 baseline。

## 1. 首版采集条件

- 使用 MP3D 训练集中的场景；目前本地只有 `17DRP5sb8fy`。
- 配置中的开发默认值是每场景 **10 条轨迹，每条 500 个动作**，已完成一批单场景采集。这仍是试采配置，尚未作为正式实验预算冻结。
- 从该场景官方训练 episodes 中按固定种子、不放回抽取起点记录，保留其初始朝向。这是**官方任务起点分布**，不等于对 NavMesh 面积均匀采样。不同 episode 仍可能有相同或邻近的物理起点。
- 每条轨迹独立 reset。reset 两侧不生成转移；起点真值只用于环境初始化，不提供给探索策略。
- `depth_walk_v1` 使用 RGB-D 接口进行目标无关探索，当前规则主要读取深度。不读取 PointGoal、模拟器位姿、碰撞标志或最短路径。
- 首版要求未归一化深度、`min_depth=0`、避障阈值小于 `max_depth`。深度会被 Habitat 裁剪：零值按未知处理，最大值可能饱和，不能一律看作精确表面距离。
- 每次动作调用都消耗预算，包括转向、碰撞、无位移和重复访问。发出 `MOVE_FORWARD` 不表示实际移动了固定距离。
- 达到采集预算时标为截断，不插入 STOP 动作。碰撞和重复帧正常保留。
- 起点清单与配置在采集前保存。不得根据最终导航评测结果挑选起点或临时补采，再把结果当作固定数据条件下的比较。

这套采集权限独立于导航时的 Fixed、Estimated、Oracle PointGoal 设置。首版探索轨迹不保存目标输入；之后的目标导航任务另行管理。

## 2. 使用命令

先激活项目环境并进入项目目录：

```bash
conda activate /home/eai/Navigation/CMNav/.env
cd /home/eai/Navigation/CMNav
```

生成一次固定起点清单：

```bash
cmnav plan-collection --config configs/mp3d_collect.yaml
```

命令打印清单的绝对路径，保存位置为 `data/collection_plans/<UUID>.json`。生成清单不等于已经执行轨迹采集。

使用该清单采集；将 `<manifest_path>` 替换为上一步打印的实际路径：

```bash
cmnav collect --config configs/mp3d_collect.yaml --plan <manifest_path>
```

采集命令打印本次运行目录。检查其中一条完整轨迹的元数据与数量：

```bash
cmnav trajectory-info --path <trajectory_directory>
```

`trajectory-info` 使用正式离线读取器，打开时会检查完成状态、全部文件校验值、索引与转移边界；它不能把未完成的数据自动修复为完整轨迹。

`collect` 会重新计算起点选择并核对配置与资产指纹；不匹配时拒绝执行，需要显式生成新清单。采集中断后不自动重试或替换起点；同一清单再次执行会建立新的运行目录。当前预检最多支持一次指定 32 个场景，更大规模需分批规划。

## 3. 目录与权限边界

所有文件保存在项目的 `data` 内：

```text
data/
  collection_plans/
    <UUID>.json
  trajectories/
    <UTC_UUID>/
      dataset.json
      trajectories/
        traj_000000/
          metadata.json
          observations.jsonl
          transitions.jsonl
          manifest.json
          frames/
            000000.rgb.png
            000000.depth.npy
            000001.rgb.png
            000001.depth.npy
            ...
        ...
      audit/
        plan.json
        config.json
        habitat_config.json
        traj_000000.jsonl
        ...
```

`<UTC_UUID>` 是运行目录标识，时间部分使用 UTC。公开学习记录与诊断记录分别管理：

| 文件 | 内容与使用方式 |
| --- | --- |
| `dataset.json` | 本次采集的总体记录与状态；逐条轨迹仍以自己的完成 manifest 为准 |
| 轨迹 `metadata.json` | 采集运行 ID、场景 ID、轨迹 ID、源 episode 引用、策略种子、起点采样方式、传感器和动作配置、清单指纹，以及记录器生成的计数与完成状态 |
| `observations.jsonl` | 连续观测索引与 RGB、深度文件路径 |
| `transitions.jsonl` | 动作、源与后继观测索引、终止或截断标记、结束原因 |
| 轨迹 `manifest.json` | schema 版本、完成状态、每个学习文件的 SHA-256 与字节数 |
| `audit/` 和原始起点清单 | 环境初始化位姿、模拟器位姿、碰撞诊断及完整运行配置；不进入默认学习读取接口 |

学习记录中的 `source_episode_id` 是来源引用，不意味着读取器可以据此加载官方 episode 的目标或真值起点。算法应使用读取器返回的允许字段。

## 4. 观测与动作对齐

一条轨迹固定为：

```text
o_0 --a_0--> o_1 --a_1--> ... --a_(T-1)--> o_T
```

- T 个动作对应 T+1 次观测。初始观测 `o_0` 没有前驱动作。
- 每次 `append(action, observation, ...)` 中的观测是该动作执行后的结果。
- 允许的动作名称是 `MOVE_FORWARD`、`TURN_LEFT`、`TURN_RIGHT`、`STOP`。
- STOP 必须显式标为 `terminated=True`。预算耗尽用 `truncated=True`，动作保留为实际执行的最后一个移动或转向命令。
- 终止和截断不能同时为真。边界必须有非空 `end_reason`；非边界不设置结束原因。
- 一条完整轨迹至少有一个转移，只有最后一个转移可以是边界。边界后不能追加观测或跨 reset 继续写入。
- 异常中断调用 `abort(reason)`，保留部分文件用于排错；默认读取器拒绝这些部分数据。

## 5. 原始数值与文件契约

`TrajectoryWriter` 的观测字典必须**恰好**包含 `rgb`、`depth`。额外的目标、指标和真值字段会被拒绝。

| 字段 | 写入要求 | 存储与读取 |
| --- | --- | --- |
| `rgb` | `uint8`，形状 `H×W×3` 或 `H×W×4` | PNG；保留 RGB 或 RGBA 通道，不降采样 |
| `depth` | `float32`，形状 `H×W` 或 `H×W×1`，以米为单位，有限且非负 | NPY；统一存为 `H×W`，禁止 pickle |

RGB 与深度空间尺寸必须一致，同一轨迹的尺寸和 RGB 通道数固定。深度数值不替换为可视化图像；读取器不把零深度自动转换成有效距离。传感器的深度定义、范围、相机参数和动作设置随采集配置记录。

自定义元数据必须是有限的普通 JSON 值，不能直接放入 NumPy 数组或 `Path`。必须提供非空 `trajectory_id`、`scene_id`。`schema_version`、状态、计数、形状、深度单位和边界字段由记录器维护，调用方不传入这些保留字段。目标、真值、GPS、Compass 和评测指标等诊断字段也不能放入学习元数据。

记录器逐帧写入，不把整条轨迹的图像保存在内存。`finish()` 在最终边界后关闭记录、生成所有文件的校验值，最后原子写入完成 manifest。没有该 manifest 的目录不能当作发布数据使用。完整数据发布后保持不变；修改配置或语义应生成新数据版本。

## 6. Python 离线接口

```python
from pathlib import Path
from cmnav.data.trajectories import TrajectoryReader

reader = TrajectoryReader(Path("<trajectory_directory>"))

print(reader.metadata)  # 返回元数据的副本
print(reader.summary)   # status、observation_count、transition_count
print(len(reader))      # 动作/转移数量 T，不是观测数量

initial = reader.observation(0)  # {"rgb": ndarray, "depth": ndarray}
last = reader.observation(len(reader))

for transition in reader.transitions():
    obs = transition["obs"]
    action = transition["action"]
    next_obs = transition["next_obs"]
    terminated = transition["terminated"]
    truncated = transition["truncated"]
    end_reason = transition["end_reason"]

for window in reader.windows(length=8, stride=4):
    # window 是连续 8 个转移的列表，涉及 9 个时间索引上的观测。
    # 每个元素与 transitions() 返回的字典结构一致。
    pass
```

打开读取器时一次性检查 schema、完成状态、全部文件大小与哈希、路径、T+1 对齐和边界。图像与深度按需加载，访问时继续检查类型和形状。读取器打开期间，磁盘文件必须保持不变。

每次返回的数组独立，不共享可写缓存；修改返回数组不影响之后的读取。读取器不加载 `audit/`、官方 episode 或场景真值。

每个转移还返回 `collection_id`、`trajectory_id`、`index`、`observation_index` 与 `next_observation_index`，用于追溯窗口来源。`trajectory_id` 在单次采集内唯一，跨运行应连同 `collection_id` 使用；手工写入且未提供采集 ID 时，`collection_id` 为 `None`。

窗口永远限制在当前轨迹内，不跨 reset；不足指定长度时不生成残缺窗口。训练和验证需要**先按研究问题划分完整轨迹或场景，再各自生成窗口**。`windows()` 本身不负责制定数据集划分。

## 7. 当前边界与后续工作

- 本页的默认值用于开发；正式预算、探索策略选择及冻结的数据版本需要在试采后记录。
- 本模块没有实现视觉特征、节点合并、估计位姿、CML/GCML 更新或导航性能评测。
- 首轮导航实验已经确定为固定预探索快照、任务内允许在线扩展地图、任务结束丢弃更新、共享神经网络参数冻结，并保留 Frozen Map 消融。采集与读取提供这些实验的经验来源，不代表对应算法已经完成。
- 连续窗口和可重放轨迹也不等于严格组合规则数据集；第一批数据不承担该科学主张。
