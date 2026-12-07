# CMNav 数据准备

`proto/data` 的独立研究数据入口为 `research_deliveries/mp3d_oracle_dev_v1/learning.json`，原始运行位于 `research_runs/20261022T151658Z_13aac381/`。完整的消费路径、任务清单、权限与验收结果见 [研究数据交付](../DATA_DELIVERY.md)。场景资产可按 `WORKTREES.md` 从主工作区只读引用；新输出均保存在本目录。

MP3D 已获得访问资格，用户已提供官方 `download_mp.py` 下载入口。CMNav 的场景、任务、下载缓存和数据来源清单统一保存在本目录。

一次 PointNav 运行需要两类文件：场景资源用于渲染和运动，episode 文件指定起点、目标和场景引用。拥有其中一类不足以运行任务。

## 从新机器接手采集

采集代码、环境声明和配置模板都在 `proto/data` 分支。可以单独检出这个分支，场景资源和任务文件按配置准备到本机 `data/`。正式采集前先用一个训练场景跑通。以下命令假定已安装 Conda，并在支持 Habitat-Sim headless 渲染的 Linux 环境中运行。

```bash
git clone --branch proto/data https://github.com/AIogry/CMNav.git CMNav-data
cd CMNav-data
conda env create --prefix "$PWD/.environments/cmnav-data" --file environment.yml
.environments/cmnav-data/bin/python -m pip install -r requirements-habitat.txt -e '.[dev]'
conda activate "$PWD/.environments/cmnav-data"

python scripts/prepare_mp3d_data.py
python -m cmnav doctor --config configs/mp3d_smoke.yaml
```

准备脚本会下载 `17DRP5sb8fy` 的示例场景和官方 PointNav v1 任务包，并提取该场景的训练任务分片。它可直接从 `proto/data` 运行，不依赖原机器的目录，也不需要 `download_mp.py`。`doctor` 检查文件和依赖，渲染在实际采集时验证。

在新检出中复制配置模板。单 GPU 机器把基础配置副本的 `environment.gpu_device_id` 改成 `0`。在采集配置副本中把 `base_config` 改为 `mp3d_smoke.local.yaml`，首次试采可把 `collection.trajectories` 和 `collection.actions_per_trajectory` 分别设为 `1` 和 `32`。保留 `project_root: ..`，让产物落到当前数据检出。下面的命令使用编辑后的副本。

```bash
cp -n configs/mp3d_smoke.yaml configs/mp3d_smoke.local.yaml
cp -n configs/oracle_collection.yaml configs/oracle_collection.local.yaml
```

```bash
python -m cmnav doctor --config configs/mp3d_smoke.local.yaml
plan_path=$(python -m cmnav.research_data plan --config configs/oracle_collection.local.yaml)
python -m cmnav.research_data collect --config configs/oracle_collection.local.yaml --plan "$plan_path"
```

采集命令打印 `RUN_DIRECTORY=...`。把该值作为下例的 `run_dir`。每次采集使用新的运行目录，质量报告写到当前运行内。

```bash
run_dir='data/research_runs/<本次运行ID>'
python -m cmnav.research_data audit --run "$run_dir" --output "$run_dir/quality.json"
```

检查 `dataset.json` 的状态、动作数、reset 数和轨迹清单，并用审计确认每条轨迹的动作与观测对齐。短跑用于验收环境与记录流程，正式批次的场景、种子和预算另行冻结。需要生成开发任务或交付已有批次时，继续使用 `tasks`、`replay`、`freeze`、`verify`。`oracle_waypoints_v1` 使用 NavMesh 和真值位姿协助采集，学习轨迹和真值审计分开保存。完整数据契约见 `proto/data` 根目录的 `DATA_PROTOCOL.md` 和 `DATA_DELIVERY.md`。

扩展到其他场景时，使用下面的 [官方下载和安装步骤](#用官方下载器准备其他-mp3d-场景)。

`proto/pipeline` 和 `proto/data` 都通过白名单跟踪本说明和 [MP3D 下载来源配置](mp3d_sources.json)。可执行的数据准备工具在 `scripts/`，采集模板在 `proto/data` 分支的 `configs/oracle_collection.yaml`。本机下载、任务包、原始轨迹、真值审计、生成的计划及 `*.local.yaml` 保持本地存放。使用旧数据做对照时，另行提供对应的封存批次及清单。

## 用官方下载器准备其他 MP3D 场景

1. 按 [Matterport3D 官方下载页](https://niessner.github.io/Matterport/#download)申请数据访问，并使用获准渠道提供的 `download_mp.py`。将脚本保存在本机，例如 `data/downloads/matterport/download_mp.py`。Habitat 需要转换后的场景 ZIP，命令参数以获准渠道提供的脚本 `--help` 为准。当前项目使用的脚本接受 `--task_data habitat`，需要独立的 Python 2.7 环境。参见 [Habitat-Sim v0.3.3 数据说明](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md#matterport3d-mp3d-dataset)。

   ```bash
   python2.7 data/downloads/matterport/download_mp.py \
     -o /path/to/local/mp3d-downloads --task_data habitat
   ```

   等 Habitat ZIP 下载完成。当这一版脚本提示继续下载原始扫描时，按 `Ctrl-C` 停在该提示。得到的文件通常是 `/path/to/local/mp3d-downloads/v1/tasks/mp3d_habitat.zip`。

2. 从 **`proto/data` 检出根目录** 用项目的 Python 3 准备工具安装场景。第一条命令准备示例场景、场景配置和完整 PointNav 任务包，第二条命令从本机 ZIP 提取指定训练场景和对应任务分片。换场景时替换 `--scene` 的值。ZIP 可以一直保存在仓库外。如果主工作区统一管理场景资产，也可以在 `proto/pipeline` 运行相同的命令。

   ```bash
   python3 scripts/prepare_mp3d_data.py
   python3 scripts/prepare_mp3d_data.py --scene pRbA3pwrgk9 \
     --habitat-archive /path/to/local/mp3d-downloads/v1/tasks/mp3d_habitat.zip
   ```

3. 在 `proto/data` 检出更新 `configs/mp3d_smoke.local.yaml` 中的 `dataset.scene_ids`。如果资源装在这个检出的 `data/`，其余数据路径可以沿用模板。若从另一个检出读取资源，在基础配置副本中用绝对路径设置 `dataset.scenes_dir`、`dataset.scene_dataset_config` 和 `dataset.episodes_path`。`project_root` 和采集输出继续指向数据检出。先运行 `doctor`，再用同一份本机采集配置生成新计划并采集。

本机的 `.worktrees/proto-data/` 是 Git 为 `proto/data` 分支建立的额外检出目录。它能和主检出并行工作，也有自己的 `data/`。在新机器可以直接克隆 `proto/data` 到同级的 `CMNav-data/`，目录名可自行选择。Git 推送传输已提交的内容，本机的 `.worktrees/` 和生成的数据由主线忽略规则排除。参见 [工作区约定](../WORKTREES.md)。

## PointNav 场景划分与 CMNav 评测协议

项目使用的官方 MP3D PointNav v1 包包含互不重叠的 **61 个训练场景、11 个验证场景和 18 个测试场景**。`val_mini` 是验证子集。Habitat 原始实验在训练场景学习策略，用验证场景选择检查点，最后在测试场景报告成功率和 SPL。按场景划分约束的是共享参数见过哪些场景。评测时允许哪些传感器、是否允许单局在线建图、是否允许评测任务前探索，则由具体评测协议规定。无预探索的设定仍可以用当前任务中的观测更新工作记忆。参见 [Habitat 原始论文](https://arxiv.org/abs/1904.01201)。

CMNav 原先的研究问题是**先探索一个场景，再利用这段经验去完成该场景的新目标**。当前离散图 CML 的节点和边编号绑定场景，学到的场景矩阵也随场景变化。跨场景可复用的是学习规则，以及另行设计和训练的共享视觉、运动或控制模块。下面三种设定分别回答不同问题。

| 评测设定 | 导航前可用的场景经验 | 检验内容 |
| --- | --- | --- |
| 同一场景先探索、后导航 | 先采目标无关经验并建立场景记忆，再提供留出的导航任务 | 场景 CML 能否把已有经验用于新起终点或新路线 |
| 未见场景、允许有限预探索 | 冻结共享参数，在未用于共享训练的场景按统一预算预探索，之后才提供目标 | 学习规则能否在新环境建立可用记忆。结果单独标明预探索预算和真值权限 |
| 未见场景、无预探索 | 任务开始时只有协议规定的初始观测和目标，之后接收当前任务的观测 | 无先验场景经验时的导航性能 |

第一阶段先用已有的 MP3D `train` 场景开发并冻结采集规则。探索数据、场景记忆、导航任务和共享参数训练清单分开保存。采用原首轮协议时，各导航任务恢复同一份场景预探索快照，在任务内更新，结束时丢弃增量，同时冻结共享参数。冻结场景记忆可以作为消融。`val` 用于开发协议和选择模型，`test` 留作最终评价。对需要新场景预探索的设定，使用独立清单，并记录探索动作数、时长、场景访问和允许的监督。

## 自采轨迹与场景记忆

新增模块的默认数据目录如下；小规模采集验证数据保存在 `validation/collection_runs/`，测试临时数据也位于 `validation/`。目前尚未构建 CML 场景记忆：

- `collection_plans/`：固定起点清单，包含仅供环境初始化和审计使用的位姿。
- `trajectories/<run_id>/trajectories/`：完整 RGB-D、动作转移和可校验的轨迹元数据。
- `trajectories/<run_id>/audit/`：模拟器真值、起点清单、完整配置与运行来源。
- `memory/`：建议的不可变场景快照和任务生命周期记录目录。

具体命令与接口见 [轨迹采集](../docs/trajectory_collection.md) 和 [场景记忆](../docs/memory.md)。学习读取器不加载 `audit/`；数据划分先以完整轨迹或场景分组，再生成连续窗口。

首批单场景 10×500 开发数据位于 `trajectories/20261021T221704Z_003d1b95/`，共 5,010 次观测，完整性和读取审计通过。该批次的碰撞和重复访问诊断见 [开发采集记录](../docs/mp3d_pilot_10x500.md)，尚未作为正式训练数据版本冻结。

## MP3D 的最小准备

`configs/mp3d_smoke.yaml` 默认选择训练集中的 `17DRP5sb8fy`。本阶段使用 Habitat 官方 MP3D 示例包中的这个真实房屋，以及官方 PointNav v1 的对应训练任务分片。它只覆盖一个场景，后续训练与评测需要继续准备其他场景和独立任务划分。

```text
data/
├── scene_datasets/
│   └── mp3d/
│       └── 17DRP5sb8fy/
│           ├── 17DRP5sb8fy.glb
│           └── ...                       # 保留官方场景资源中的相关文件
├── datasets/
│   └── pointnav/mp3d/v1/train/
│       ├── train.json.gz
│       └── content/17DRP5sb8fy.json.gz
├── downloads/matterport/              # 官方脚本、场景清单、下载压缩包
└── manifests/mp3d_smoke.json           # URL、大小、SHA256、提取成员
```

从 CMNav 根目录准备本阶段数据：

```bash
.env/bin/python scripts/prepare_mp3d_data.py
```

脚本下载两个官方归档并仅提取上面的单场景资源与训练任务分片：

- [MP3D example v1.1](https://dl.fbaipublicfiles.com/habitat/mp3d/mp3d_example_v1.1.zip)：67,765,004 字节，包含 GLB、NavMesh、房屋/语义资源、场景配置和使用条款。
- [MP3D PointNav v1](https://dl.fbaipublicfiles.com/habitat/data/datasets/pointnav/mp3d/v1/pointnav_mp3d_v1.zip)：418,680,926 字节，保留完整任务压缩包供后续使用，当前只安装 `17DRP5sb8fy` 的 train 分片。

来源入口见 [Habitat-Sim v0.3.3 数据说明](https://github.com/facebookresearch/habitat-sim/blob/v0.3.3/DATASETS.md)和 [Habitat-Lab v0.3.3 数据说明](https://github.com/facebookresearch/habitat-lab/blob/v0.3.3/DATASETS.md)。脚本检查归档大小和提取成员的 ZIP CRC，清单记录本次文件的 SHA256；该 SHA256 是本地来源记录，不冒充发布方提供的校验值。已有同内容文件会复用，不同内容文件不会覆盖。

用户提供的官方原始脚本保存在 `downloads/matterport/download_mp.py`。它使用 Python 2，`--task_data habitat` 指向 Habitat 转换包 `v1/tasks/mp3d_habitat.zip`；任务包下载后仍会提示继续下载原始扫描数据。当前 Python 3.9 环境不直接执行此旧脚本。本阶段采用上面的官方单场景包；扩展到完整 MP3D 时再按已授权流程获取 Habitat 包，不需要先下载 1.3 TB 原始图像、深度等全部数据。

配置的 `dataset.scenes_dir` 是 `data/scene_datasets`，不是单个场景目录。Habitat 根据 episode 中的 `scene_id` 查找资源；例如 `data/scene_datasets/mp3d/17DRP5sb8fy/17DRP5sb8fy.glb` 会映射到 `scenes_dir` 下对应的 MP3D 文件。按本项目约定，后续新增数据也继续存放在 CMNav 的 `data/` 内。

MP3D 配置还指定 `dataset.scene_dataset_config`，读取包内的 `mp3d.scene_dataset_config.json`，明确场景坐标约定、着色和关联资源。适配器同时将该路径应用到加载后的 episodes，因为 Habitat-Lab 0.3.3 初始化时会优先使用 episode 中的场景配置。原始任务文件保持官方内容。

官方 PointNav 文件可能按场景分片。主文件中的 `episodes` 为空不一定代表数据缺失；还需保留其引用的 `content/` 文件。配置 `scene_ids` 应与任务文件中的场景名称一致。第一轮建议使用明确的单场景列表，便于完整检查。

准备后从 CMNav 根目录执行：

```bash
.env/bin/python -m cmnav doctor --config configs/mp3d_smoke.yaml --output outputs/doctor_mp3d.json
.env/bin/python -m cmnav run --config configs/mp3d_smoke.yaml
```

`doctor` 会读取选中的任务文件并检查场景路径；它不检查 GLB 是否能够渲染，也不初始化 NavMesh。实际加载结果由 `run` 验证。

## 公开 Habitat 测试数据

MP3D 下载完成之前，可用公开 Habitat 测试资源验证渲染和记录流程。`configs/habitat_test_smoke.yaml` 使用 `dataset.name: habitat_test`，选中 `skokloster-castle`：

```text
data/
├── scene_datasets/
│   └── habitat-test-scenes/
│       ├── skokloster-castle.glb
│       └── ...
└── datasets/
    └── pointnav/
        └── habitat-test-scenes/
            └── v1/train/
                └── train.json.gz
```

从 CMNav 根目录执行 `.env/bin/python scripts/download_test_data.py` 可下载这组公开测试资源。脚本的默认输出目录为 CMNav 的 `data/`。场景资源固定到公开资源库提交 `910c783fb954da8497ea5f811b843a76590ddddc`，任务使用官方测试 PointNav 数据。运行方式见主 README。公开测试场景的产物只用于环境检查，不能报告为 MP3D 结果。

原始场景、任务数据、下载脚本中的授权信息和运行输出均应留在本地，不作为代码文件提交。需要分享一次实验时，先检查产物与数据许可，再选择适合分享的记录。
