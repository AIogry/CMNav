# 第二阶段：采集与离线读取验证

日期：2026-10-22（Asia/Shanghai）。运行目录时间为 UTC。

## 结论

首版“固定起点计划 → 真实 MP3D 探索 → 完整轨迹保存 → 离线读取与窗口生成”已通过小规模运行验证。记忆存储、任务内更新隔离、Frozen Map 与显式持续提交通过 CPU 单元测试。

本次验证对象是代码与数据契约；不包含 CML/GCML 算法、导航训练、正式 baseline 或探索覆盖率实验。没有发现需要修改现有实现的失败。新增了回归测试、验证配置和审计脚本。

## 1. 自动化测试

```bash
cd /home/eai/Navigation/CMNav
.env/bin/python -m pytest -q --basetemp=data/validation/unit-all \
  --junitxml=data/validation/pytest_results.xml
```

结果：**209 passed in 1.69s**。

| 测试组 | 数量 | 内容 |
| --- | ---: | --- |
| 原有配置、环境检查与记录 | 40 | 原有接口回归 |
| 完整轨迹写入与读取 | 84 | T+1 对齐、边界、类型、真值隔离、损坏/部分数据拒绝、窗口来源、副本隔离 |
| 采集计划、策略和循环 | 41 | 固定种子、预算、来源指纹、配置拒绝、无目标输入、异常处理 |
| 场景记忆 | 44 | 快照、上下文匹配、Online+reset、Frozen Map、持久提交、损坏检测 |

结果文件：[测试日志](../data/validation/pytest_results.log)、[JUnit XML](../data/validation/pytest_results.xml)。

首次测试命令因验证临时目录的父目录尚未建立而在 fixture 初始化阶段失败；建立目录后重跑原有 40 项通过，最终全量 209 项通过。该准备问题未涉及业务代码修改。

## 2. 真实环境采集

- 环境：项目 `.env`，Python 3.9.23，Habitat-Lab / Habitat-Sim 0.3.3，GPU 1 / RTX 4090。
- 场景：MP3D `17DRP5sb8fy`。
- 配置：[mp3d_collect_verify.yaml](../configs/mp3d_collect_verify.yaml)，每次 2 条轨迹 × 64 个动作。
- 固定起点清单：[12e7a9418cb04986afcf726de0f65be3.json](../data/validation/collection_plans/12e7a9418cb04986afcf726de0f65be3.json)。
- 第一轮：[20261021T220847Z_807dcc43](../data/validation/collection_runs/20261021T220847Z_807dcc43/dataset.json)。
- 相同清单的重复运行：[20261021T220910Z_26be4c2b](../data/validation/collection_runs/20261021T220910Z_26be4c2b/dataset.json)。

两次均正常结束，每次 128 个动作、130 次观测。合计 256 个动作和 260 次观测属于两次重复运行，不能当作 4 条独立采集经历用于统计泛化。

| 第一轮轨迹 | 源 episode | 动作 / 观测 | 前进 / 左转 / 右转 | 不同 RGB 帧 | 碰撞次数（审计） |
| --- | --- | --- | --- | ---: | ---: |
| `traj_000000` | `48199` | 64 / 65 | 31 / 22 / 11 | 60 | 5 |
| `traj_000001` | `27793` | 64 / 65 | 48 / 7 / 9 | 55 | 17 |

碰撞、无位移动作及重复观测正常保留并计数。相机图像为 256×256 RGB uint8，深度为 256×256 float32；深度值有限，位于配置的米制范围内。最大深度可能是裁剪饱和值。

## 3. 产物检查

审计脚本：[scripts/audit_collection.py](../scripts/audit_collection.py)。它明确读取诊断真值，只用于验证，不属于训练读取器。

已检查：

- 数据集与轨迹的完成状态、文件校验值和计划指纹一致。
- 两条轨迹的初始位置、朝向与对应清单匹配；碰撞计数各自从零重置。
- 每条轨迹 T=64、观测数 T+1=65；最后转移为 `truncated=True`、`end_reason=collector_budget`，没有 STOP。
- 环境没有目标传感器；探索动作只有前进与左右转；学习观测恰好为 RGB、depth。
- 使用保存的 RGB-D 与策略种子重新计算动作，全部匹配采集时的实际动作。
- 每条轨迹可读取 15 个长度为 8、步幅为 4 的连续转移窗口，来源索引正确。
- 两次运行的全部动作、逐帧 RGB-D 数组和诊断位姿记录完全相同。
- 人工查看一张实际 RGB 帧，显示正常的室内场景。

结果：[完整验证报告](../data/validation/collection_runs/20261021T220847Z_807dcc43/audit/validation_report.json)。

预览：[第一条轨迹](../data/validation/collection_runs/20261021T220847Z_807dcc43/audit/traj_000000.preview.gif)、[第二条轨迹](../data/validation/collection_runs/20261021T220847Z_807dcc43/audit/traj_000001.preview.gif)。

重复一致性仅说明当前本机环境、资产、配置和种子的这两次运行一致，不承诺更换 GPU、驱动或 Habitat 版本后的逐像素一致性。

## 4. 复现命令

```bash
cd /home/eai/Navigation/CMNav
.env/bin/python -m cmnav plan-collection --config configs/mp3d_collect_verify.yaml

# 使用命令打印的清单路径；本次已保存的清单如下。
.env/bin/python -m cmnav collect --config configs/mp3d_collect_verify.yaml \
  --plan data/validation/collection_plans/12e7a9418cb04986afcf726de0f65be3.json

.env/bin/python -m cmnav trajectory-info \
  --path data/validation/collection_runs/20261021T220847Z_807dcc43/trajectories/traj_000000

.env/bin/python scripts/audit_collection.py \
  --run-dir data/validation/collection_runs/20261021T220847Z_807dcc43 \
  --compare-run data/validation/collection_runs/20261021T220910Z_26be4c2b
```

真实采集需要 GPU/EGL 访问。本次沙箱内 NVIDIA 驱动不可访问，经授权在沙箱外运行采集成功；所有采集数据、测试临时数据和日志均写入 CMNav 项目内。

审计脚本面向当前至少 8 步的验证轨迹，并要求存在视觉变化与实际平移；它不是用于任意合法轨迹的通用验收规则。真实重复运行失败时应检查原因，不能通过筛除不匹配帧声称一致。

## 5. 后续范围

采集与读取的首版闭环已具备实际运行证据。本页验证结束后，按用户授权完成了默认开发配置的 10 条 × 500 动作采集及质量诊断，见 [开发采集记录](mp3d_pilot_10x500.md)。正式采集预算和训练/评测数据版本仍需冻结，视觉状态表示、关联、运动估计及 CML 地图更新仍待实现。
