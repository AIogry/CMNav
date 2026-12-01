# 场景记忆存储与任务生命周期

更新日期：2026-10-22（Asia/Shanghai）。实现：[src/cmnav/memory.py](../src/cmnav/memory.py)。

该模块提供可调用的快照保存、加载、隔离工作副本和提交接口。它不实现 CML、节点关联、视觉定位或神经网络训练；目前也不自动接入导航运行器。

## 1. 两个独立配置维度

| 配置 | 行为 |
| --- | --- |
| `map_mode="online"` | 允许替换当前任务的场景记忆工作副本 |
| `map_mode="frozen"` | 禁止 `update()`，用于 Frozen Map 消融 |
| `retention="reset"` | 结束后丢弃工作副本，禁止提交 |
| `retention="persistent"` | 允许通过 `finish(commit=True)` 显式产生新快照 |

第一轮主设置使用 `online + reset`；Frozen Map 消融使用 `frozen + reset`。持续模式本身不会自动更新地图或学习参数，也没有自动的“最新记忆”指针：下一任务由调用方选择加载哪个快照 ID。

`Frozen Map` 只约束通过该接口管理的场景记忆。当前定位、目标估计、动作历史与规划状态应由调用方单独管理，每个任务重置；它们可以在两种地图模式下正常更新。

## 2. 状态与来源元数据

`state` 必须是字典，允许嵌套的字符串键字典、列表、JSON 标量，以及数值或布尔 NumPy 数组。JSON 浮点标量须有限；不接受循环引用、任意 Python 对象、对象数组、元组或 NumPy 标量。矩阵、嵌入和索引数组可直接使用 `np.ndarray`。

每个快照必须提供以下元数据，值均为非空字符串：

| 字段 | 含义 |
| --- | --- |
| `scene_id` | 场景身份 |
| `method_id` | 方法及其实现版本标识 |
| `goal_protocol` | `A`、`B` 或 `C` |
| `data_version` | 构建预探索记忆所用的数据版本 |
| `model_version` | 共享模型和其依赖的版本标识 |
| `protocol_version` | 输入权限、坐标和更新约定的协议版本 |

可以附加 JSON 元数据，如配置摘要、资产校验值和探索轨迹集合指纹。版本命名应能追溯到具体内容，不能在改变含义后继续沿用旧名字。

`begin_task()` 强制提供完整的 `expected_metadata`，逐项检查必填上下文和调用方提供的附加约束。不允许在任务执行时省略检查。`load_snapshot()` 的上下文检查可省略，适用于离线检查快照文件；若提供，也需包含全部必填字段。

这些检查验证调用方声明的一致性，不能推断数组里是否包含未经授权的真值。输入隔离、真值监督声明和方法实现仍需遵守 [轨迹协议](trajectory_protocol_v1.md)。

## 3. 第一轮实验：任务内更新，结束丢弃

以下展示存储接口用法，不是已完成的 CML 算法或已运行的实验：

```python
import numpy as np

from cmnav.memory.snapshots import SceneMemoryStore

store = SceneMemoryStore("/home/eai/Navigation/CMNav/data/memory")
metadata = {
    "scene_id": "17DRP5sb8fy",
    "method_id": "prototype-v1",
    "goal_protocol": "A",
    "data_version": "exploration-dev-v1",
    "model_version": "encoder-v1",
    "protocol_version": "trajectory-v1",
}

# 实际方法应将已构建的预探索记忆写入这里。
base_id = store.create_snapshot(
    {"node_ids": [], "features": np.empty((0, 32), dtype=np.float32)},
    metadata,
)
session = store.begin_task(
    base_id,
    task_id="navigation-0001",
    expected_metadata=metadata,
    map_mode="online",
    retention="reset",
)
try:
    state = session.read()       # 独立副本，修改不会自动写回。
    # state = method.update_map(state, permitted_observation)
    session.update(state)       # 显式提交给当前任务工作副本。
    result = session.finish()   # 丢弃工作副本，不改动 base_id。
except Exception:
    session.abort("navigation failed")
    raise
```

下一导航任务仍传入相同的 `base_id`。改变 `map_mode="frozen"` 后，读取照常进行，`update()` 会抛出 `PermissionError`。运行器应根据模式决定是否调用地图更新算法，不能捕获错误后悄悄换用其他未受约束的地图对象。

调用方还需冻结共享神经网络参数以及会跨任务变化的统计量；本模块不会调用模型的推理模式、不管理优化器，也不能防止外部对象被修改。若某个场景专属学习矩阵归属场景记忆，将它显式放入 `state`；若是通用编码器权重，则单独管理并遵守冻结规则。

## 4. 显式持续记忆

```python
session = store.begin_task(
    base_id,
    task_id="navigation-0002",
    expected_metadata=metadata,
    map_mode="online",
    retention="persistent",
)
working = session.read()
# 按方法已声明的规则更新 working。
session.update(working)
result = session.finish(commit=True)
next_id = result["final_committed_snapshot_id"]
```

提交产生新的快照，记录父快照与 session 身份，原快照不变。下一任务需要显式使用 `next_id`。即便 `retention="persistent"`，不带 `commit=True` 的 `finish()` 仍丢弃更新。`retention="reset"` 配合 `commit=True` 会报错。

`abort(reason)` 总是丢弃任务工作状态。失败任务是否值得提交属于未来实验协议，当前模块不做自动判断。

## 5. API 与文件布局

| API | 结果 |
| --- | --- |
| `SceneMemoryStore(root)` | 创建或打开存储目录 |
| `create_snapshot(state, metadata)` | 返回新快照 ID |
| `load_snapshot(id, expected_metadata=None)` | 返回独立的状态副本 |
| `begin_task(id, task_id, expected_metadata=..., map_mode=..., retention=...)` | 返回隔离的 `MemorySession` |
| `session.read()` | 返回当前工作状态副本 |
| `session.update(state)` | 验证并复制传入状态，替换工作副本 |
| `session.finish(commit=False)` | 关闭任务并返回生命周期结果 |
| `session.abort(reason="aborted")` | 关闭任务并记录异常丢弃 |
| `session.log_path` | 生命周期记录路径，关闭后仍可查看 |

```text
data/memory/
  snapshots/<snapshot_uuid>/
    manifest.json
    state.json
    arrays.npz
  sessions/<session_uuid>/
    lifecycle.json
```

快照使用新的 UUID 路径，先写临时目录，再原子发布。载荷文件有 SHA-256 校验；数组加载使用 `allow_pickle=False`。状态读取和更新均复制数据，包括数组，避免通过共享引用改变基准快照或绕过 Frozen Map。

任务日志包含起始快照、模式、上下文、更新次数、时间、结束状态和提交后的快照 ID。同名任务的不同运行有各自 session UUID，日志不会互相覆盖。任务关闭后再调用读取、更新、结束或取消会报错。

## 6. 当前边界

- 这是通用场景记忆基础设施，没有 CML 更新算法、节点类型约束或真实导航接入；`online` 表示允许方法更新工作副本。
- 工作副本驻留内存，`update()` 记录生命周期而不保存可恢复的中间地图检查点。进程退出时未提交的工作副本丢失，日志保留为 active，不能自动视为完成。
- 跨文件发布不是数据库事务。若新快照已写完而结束日志写入失败，接口可重试 `finish(commit=True)`；若取消则记录 orphan 快照。进程崩溃后不会自动让后续任务加载该残留快照。
- 快照经 API 保持不可变，校验用于发现内容损坏，不构成文件系统权限或来源认证机制。
- 修改地图需要显式完整替换状态，目前没有增量磁盘存储、跨线程并发更新协调或大规模地图优化。
- 2026-10-22 已完成该模块的 CPU 单元验证：44 项测试全部通过，用时 0.32 秒。此结果验证存储和生命周期接口；尚未接入真实导航运行器、CML 更新算法或共享神经网络。

## 7. 验证记录

测试文件：[tests/test_memory.py](../tests/test_memory.py)。在项目根目录运行：

```bash
.env/bin/python -m pytest tests/test_memory.py --basetemp data/validation/unit-memory -q
```

结果：`44 passed in 0.32s`。验证范围包括：

- NumPy 数组及嵌套状态的保存、重新加载、类型保持和副本隔离。
- 必填上下文、场景与方法版本不匹配，以及 A/B/C 目标协议之间的隔离。
- `online + reset` 任务内更新、结束丢弃、拒绝跨任务提交和下一任务恢复原快照。
- Frozen Map 拒绝修改，读取副本也无法间接修改记忆。
- 显式持续提交、新旧快照隔离、父快照记录及下一任务读取新快照。
- 任务中止、关闭后操作拒绝、同名任务日志隔离、校验和损坏检测及非法状态拒绝。

以上为通用记忆接口的单元测试，不代表已经验证 CML 学习效果、视觉定位或导航性能。
