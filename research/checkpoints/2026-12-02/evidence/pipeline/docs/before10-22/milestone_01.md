# CMNav 第一阶段记录

日期：2026-10-22（Asia/Shanghai）。运行目录名使用 UTC。

## 已完成

- 新项目位于 `/home/eai/Navigation/CMNav`，独立 Conda 环境位于 `.env`。
- Python 3.9.23、Habitat-Sim 0.3.3 headless、Habitat-Lab 0.3.3、NumPy 1.26.4、Pillow 10.4.0。Lab 固定 commit 为 `094d6be2f9d057e4781a68ae792132895fd4d3d0`。
- `doctor` 检查依赖、任务文件、选定场景及资源；`run` 执行真实 Habitat 环境。
- RGB-D 与固定三维初始 PointGoal；移动、左右转向和 STOP；保存完整配置、版本、逐步动作、RGB、米制深度、指标和 GIF。
- 本阶段完成时，场景预探索、跨任务地图记忆、CML/GCML 算法尚未实现。本阶段随机策略只用于检查环境与记录流程；后续模块状态见文末。

## 已执行检查

| 检查 | 结果 |
| --- | --- |
| `.env/bin/python -m pip check` | No broken requirements found |
| 初版骨架 `.env/bin/python -m pytest -q` | 40 passed；本次数据接入未重跑单元测试 |
| 公开场景 `doctor` | 通过静态检查；选定 Castle 的 5000 个任务引用 |
| MP3D `doctor` | 数据接入后通过，检查 81,967 个任务引用和官方场景配置 |
| 公开场景真实运行 | RTX 4090 / GPU 1，40 个动作，正常 STOP，41 次观测 |
| 产物检查 | RGB 非空且有变化；深度为 256×256 float32、单位米；初始目标全程固定；策略观测仅配置 RGB-D + PointGoal |

已验证的运行：[`outputs/20261021T181048Z_9c6b99d3`](../outputs/20261021T181048Z_9c6b99d3/)。

- [运行汇总](../outputs/20261021T181048Z_9c6b99d3/summary.json)
- [产物检查](../outputs/20261021T181048Z_9c6b99d3/artifact_audit.json)
- [RGB 动画](../outputs/20261021T181048Z_9c6b99d3/episode_0000/preview.gif)
- [原始动作日志](../outputs/20261021T181048Z_9c6b99d3/episode_0000/steps.jsonl)

动作分布为前进 30、左转 4、右转 5、STOP 1。该随机检查任务的导航成功为 0，SPL 为 0；这些数值不能用来评价 CML/GCML 或 MP3D 导航能力。

首次沙箱运行 `20261021T181030Z_b73d0aab` 在 EGL 初始化时原生退出，无法访问 CUDA device 1。其失败状态已根据退出码和日志补记。相同配置在获准访问本机 GPU 后运行成功。公开场景缺少语义标注的 Habitat 提示不影响本次 RGB-D PointNav 检查。

## MP3D 单场景接入

用户提供官方 Matterport3D 下载说明后，已保存并检查官方 Python 2 下载脚本和 90 个场景的清单。当前选择其中的 `17DRP5sb8fy`，使用 Habitat 官方 MP3D example v1.1 包与 PointNav MP3D v1 train 分片。所有资源、下载归档和来源清单均保存在 `CMNav/data/`。

新增 `scripts/prepare_mp3d_data.py`，用于在当前 Python 3.9 环境准备相同数据。它检查归档大小、指定成员的 ZIP CRC，并记录本地 SHA256。适配器读取官方场景配置，同时设置加载后的 episode 配置，以匹配 Habitat-Lab 0.3.3 的初始化行为；未修改官方 episode 文件。

本次实际运行：[`outputs/20261021T185301Z_80e9d04d`](../outputs/20261021T185301Z_80e9d04d/)。

- [运行汇总](../outputs/20261021T185301Z_80e9d04d/summary.json)：GPU 1，episode `0`，40 个动作，正常 STOP。
- [产物核对](../outputs/20261021T185301Z_80e9d04d/artifact_audit.json)：41 次 RGB-D 观测，33 张不同 RGB 帧；深度为 256×256 float32，数值有限，单位米；目标向量全程固定。
- [RGB 动画](../outputs/20261021T185301Z_80e9d04d/episode_0000/preview.gif)。
- [数据清单](../data/manifests/mp3d_smoke.json)与 [官方脚本来源记录](../data/manifests/matterport_download_source.json)。

训练分片有 81,967 个官方任务，本次只检查运行其中一个。随机策略导航 success 和 SPL 均为 0；这里只确认 MP3D 环境和记录链路，尚未进行导航模型训练。

## 当前数据与下一步

项目已下载约 38 MB 的官方公开 Castle 场景、导航网格及小型 PointNav 测试任务。来源版本和 SHA256 见 `data/test_data_manifest.json`；下载器不会获取 MP3D。官方测试任务包含多个场景，配置只选择已下载的 Castle。

MP3D 单场景资产与对应训练任务已经就绪，完整 PointNav 任务压缩包保留在项目内供后续使用。场景数据目前只覆盖一个房屋；完整 MP3D 场景集及独立评测数据尚未准备。

后续讨论已确定最终保留 Fixed、Estimated 与 Oracle 三种目标接口，详见 [轨迹协议](trajectory_protocol_v1.md)。导航目标接口当前仍只有 Fixed 环境检查，Estimated 与 Oracle 尚未实现；首批实验暂不设计专门的组合规则采集。

## 第二阶段代码进展

2026-10-22 已新增 [探索采集与离线读取](trajectory_collection.md) 以及 [场景记忆接口](memory.md)。主实验协议为同一初始快照、任务内在线扩展、任务结束丢弃、共享神经网络参数冻结；Frozen Map 作为消融。此处的记忆实现是状态存储与生命周期，CML 更新算法尚未实现。

新增代码最初交付时尚未运行；随后按用户要求完成全量 209 项测试与真实 MP3D 小规模采集、离线读取和重复一致性验证，见 [第二阶段验证记录](milestone_02_validation.md)。本页的第一阶段历史检查不覆盖这些变更。后续进行开发试采，再实现自定位、地图坐标注册和目标映射。
