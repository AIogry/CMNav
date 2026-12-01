# CMNav 环境搭建

以下命令从 `/home/eai/Navigation/CMNav` 执行，使用项目内独立的 Conda 环境 `.env`。Python 包中声明的最低 Python 版本用于基础代码兼容；Habitat 实际运行环境按下表安装。

| 组件 | 本阶段目标版本 |
| --- | --- |
| Python | 3.9 |
| Habitat-Sim | 0.3.3，headless |
| Habitat-Lab | 0.3.3，固定源码提交 |
| NumPy | 1.26.4 |
| Pillow | 10.4.0（匹配 Habitat-Sim 的包要求） |

`constraints.txt` 同时约束 OpenCV、Gym、Hydra 和 OmegaConf，安装时应一并传入。该文件约束兼容的关键版本，并非包含所有传递依赖的完整锁文件。

## 1. 创建隔离环境

需要本机已安装 Conda，且可访问 conda-forge、aihabitat 和 Python 包源。headless 包用于无图形窗口运行；渲染仍需要可用的 GPU 驱动和 EGL 环境。

```bash
cd /home/eai/Navigation/CMNav
conda create --prefix "$PWD/.env" --override-channels --strict-channel-priority -c conda-forge -c aihabitat python=3.9 habitat-sim=0.3.3 headless numpy=1.26.4 pip
```

本机实际采用的是路径型 Conda 环境 `/home/eai/Navigation/CMNav/.env`，而不是注册名称为 `cmnav` 的环境。`environment.yml` 中的 `name: cmnav` 仅用于另行按文件创建命名环境；它不会重命名现有环境。激活现有环境：

```bash
conda activate /home/eai/Navigation/CMNav/.env
```

后续命令直接调用 `.env/bin/python`，可避免误用其他环境中的 Python。若 `.env` 已存在且已配置完成，可跳过创建环境，先运行诊断。

## 2. 安装 Habitat-Lab 与 CMNav

Habitat-Lab 固定到 v0.3.3 对应提交 `094d6be2f9d057e4781a68ae792132895fd4d3d0`，从官方源码归档安装其 `habitat-lab` 子目录：

```bash
.env/bin/python -m pip install -c constraints.txt 'https://github.com/facebookresearch/habitat-lab/archive/094d6be2f9d057e4781a68ae792132895fd4d3d0.tar.gz#subdirectory=habitat-lab'
.env/bin/python -m pip install -c constraints.txt -e '.[dev]'
```

当前只需要 Habitat-Lab 的环境接口；CMNav 自身提供随机检查策略与运行循环。`dev` 额外安装开发检查所需的 pytest。

## 3. 准备数据并检查

MP3D 需要场景资源与匹配的 PointNav episodes；两者放置方式见 [数据准备](../data/README.md)。已获授权的本项目首先准备官方 MP3D 示例场景 `17DRP5sb8fy` 和对应训练任务。所有资源和下载压缩包均保存在 `CMNav/data/`。

```bash
.env/bin/python scripts/prepare_mp3d_data.py
.env/bin/python -m cmnav doctor --config configs/mp3d_smoke.yaml --output outputs/doctor_mp3d.json
```

诊断命令会输出 JSON，并可通过 `--output` 保存报告。`ready_for_run: true` 只表示静态检查未发现阻塞错误；GPU/EGL、动态库加载、场景渲染和 NavMesh 需要下一步实际运行确认。

MP3D 下载前，可先用项目提供的脚本下载公开测试资源。脚本默认写入 CMNav 的 `data/`，只获取 Skokloster Castle 的公开场景资源和对应的官方测试 PointNav 数据，不会下载 MP3D。

```bash
.env/bin/python scripts/download_test_data.py
.env/bin/python -m cmnav doctor --config configs/habitat_test_smoke.yaml --output outputs/doctor_habitat_test.json
.env/bin/python -m cmnav run --config configs/habitat_test_smoke.yaml
```

公开测试场景检查成功，只说明这条环境和记录链路可运行；MP3D 数据加载仍需在其资源就绪后另行验证。

## 4. 运行一个 MP3D episode

数据准备好且静态检查通过后：

```bash
.env/bin/python -m cmnav run --config configs/mp3d_smoke.yaml
```

配置默认使用 GPU `1`。如果只有 GPU `0`，执行：

```bash
.env/bin/python -m cmnav run --config configs/mp3d_smoke.yaml --gpu 0
```

程序结束后会打印运行目录。查看该目录的 `summary.json` 与 `episode_0000/preview.gif`，并检查 RGB、米制深度、逐步动作记录是否生成。随机策略最终会主动 `STOP`，但不会主动寻找目标；流程成功结束与导航成功是两个独立结果。

第一阶段的实际验收需要确认场景能加载、RGB-D 能输出、动作可以执行、运行记录可以保存。仅包安装成功或 `doctor` 通过，不足以完成这项验收。

## 常见问题

| 现象 | 检查方向 |
| --- | --- |
| `Missing importable module` | 是否使用 `.env/bin/python`，是否完成依赖安装 |
| 缺少 `train.json.gz` 或场景分片 | 检查 PointNav 数据解压层级、`split`、`scene_ids` |
| `Episode references a missing scene asset` | 检查 episode 的 `scene_id` 与 `scenes_dir` 的组合路径 |
| GPU 或 EGL 初始化失败 | 检查 GPU 驱动、所选设备编号及进程可见设备；单卡机器使用 `--gpu 0` |
| 图像存在但导航 `success` 为 0 | 随机策略不执行目标导航，这是可能的正常检查结果 |
| 输出目录中只有部分文件 | 检查运行阶段的 `summary.json` 和 `error.txt`；静态检查失败时还未创建运行目录 |

运行中的 Ctrl+C 会尝试关闭环境并记录中断状态。配置与静态检查失败的错误直接输出到终端；运行目录创建后的错误还会保存堆栈与状态，便于后续诊断。

原生渲染器如果直接退出或被操作系统终止，Python 清理逻辑可能无法执行，`summary.json` 可能停留在 `running`；这表示一次未完整结束的运行，应结合进程退出码与终端日志检查。本机初次沙箱运行遇到 EGL 无法访问 GPU 1，获准访问本机 GPU 后完成了验证，详见第一阶段记录。
