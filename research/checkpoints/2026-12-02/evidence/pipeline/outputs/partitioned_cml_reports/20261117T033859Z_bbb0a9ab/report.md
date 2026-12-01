# 分区底层 CML 与高层规划探索

来源：/home/eai/Navigation/CMNav/outputs/partitioned_cml/20261117T033713Z_7c416a1e

各区独立训练Q/V/W/G，跨区只交接明确状态身份。所有边界端点被保留，区内宏边具有有向见证路径；见证仅用于构图与审计，实际执行依赖低层CML。

本实验是完整观察图诊断。构图使用区内可达性与最短见证代价，当前CML获得真实当前可用动作；GCML未来状态和门控由模型预测。房间标签只用于room_reference参照。原始训练与WVG校准条件分别报告。

## 接口规模

| 图族 | 分区 | 区域数 | 区域大小 | 边界状态 | 跨区动作 | 宏动作 | 不兼容入口出口对 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| mp3d_observed | bfs32 | 19 | [32, 32, 32, 9, 32, 32, 32, 2, 15, 3, 8, 32, 19, 1, 21, 22, 3, 2, 2] | 70 | 57 | 222 | 66 |
| mp3d_observed | spectral32 | 16 | [29, 30, 25, 24, 14, 23, 31, 21, 14, 16, 17, 13, 22, 22, 19, 11] | 51 | 42 | 157 | 18 |
| mp3d_observed | spectral64 | 9 | [40, 44, 25, 51, 54, 40, 33, 22, 22] | 27 | 21 | 75 | 3 |
| mp3d_observed | spectral32_segments | 16 | [29, 30, 25, 24, 14, 23, 31, 21, 14, 16, 17, 13, 22, 22, 19, 11] | 51 | 42 | 127 | 18 |

所有门户接口均通过全体起终点可达性检查和逐条见证检查。不兼容入口出口对表示在同一区域内，某个进入状态无法到达某个离开状态；完整门户图会保留这种方向限制，单纯区域节点可能掩盖它。

![分区与边界状态](partition_maps.png)

本次冻结模型运行只做层间控制；平坦参照见来源主实验，不重复生成平坦推理记录。

## 独立区域模型的高层对照

trained_current使用原始训练参数；WVG_current将读出校准后每步重查；WVG_initial额外固定每次子查询的起始参考。低层CML只直接使用Q/W和当前动作集合，V/G在高层GCML的想象中才直接影响后继与可用性。
low_WVG_high_trained只校准低层，保留高层训练权重；low_trained_high_WVG只校准高层，保留低层训练权重。分层校准控制复用同一检查点和任务，不重新训练。

| 图族 | 分区 | 参数与参考 | Dijkstra | 高层CML | 高层GCML无噪声 | 高层GCML16候选 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| mp3d_observed | bfs32 | trained_current | 100/106 | 46/106 | 27/106 | 36/106 |
| mp3d_observed | bfs32 | low_WVG_high_trained | 102/106 | 49/106 | 29/106 | 38/106 |
| mp3d_observed | bfs32 | low_trained_high_WVG | 100/106 | 92/106 | 92/106 | 66/106 |
| mp3d_observed | bfs32 | WVG_current | 102/106 | 94/106 | 94/106 | 68/106 |
| mp3d_observed | spectral32 | trained_current | 78/106 | 48/106 | 25/106 | 31/106 |
| mp3d_observed | spectral32 | low_WVG_high_trained | 102/106 | 67/106 | 25/106 | 31/106 |
| mp3d_observed | spectral32 | low_trained_high_WVG | 78/106 | 48/106 | 46/106 | 50/106 |
| mp3d_observed | spectral32 | WVG_current | 102/106 | 90/106 | 88/106 | 70/106 |
| mp3d_observed | spectral64 | trained_current | 60/106 | 51/106 | 30/106 | 34/106 |
| mp3d_observed | spectral64 | low_WVG_high_trained | 88/106 | 74/106 | 32/106 | 36/106 |
| mp3d_observed | spectral64 | low_trained_high_WVG | 60/106 | 54/106 | 54/106 | 53/106 |
| mp3d_observed | spectral64 | WVG_current | 88/106 | 78/106 | 78/106 | 76/106 |
| mp3d_observed | spectral32_segments | trained_current | 78/106 | 43/106 | 25/106 | 29/106 |
| mp3d_observed | spectral32_segments | low_WVG_high_trained | 102/106 | 62/106 | 25/106 | 29/106 |
| mp3d_observed | spectral32_segments | low_trained_high_WVG | 78/106 | 48/106 | 48/106 | 48/106 |
| mp3d_observed | spectral32_segments | WVG_current | 102/106 | 90/106 | 90/106 | 66/106 |

## 局部模型作用与计算成本

完整配对计数见[paired_local_models.csv](paired_local_models.csv)。同一图、种子、分区、高层与任务下，比较全局模型限制在区域内部与独立区域模型。wins/losses是新增成功/新增失败；乘加与路径总量只在双方共同成功的任务上比较，避免失败早停造成虚假的计算节省。

W/G乘加数只覆盖密集读出，不包括状态检索、数据搬运、Python控制或显式图搜索，因此不是总FLOPs或能耗。模型决策预算也不是严格FLOPs匹配。训练、校准及构图代价另列在summary.json。
常驻神经参数表对应CML/GCML高层；Dijkstra本身不需要高层神经矩阵，但需要显式图存储。单节点且无内部动作的区域只保留身份交接，不分配局部CML权重。

| 图族 | 分区 | 全局模型参数 | 区域模型合计 | 高层参数 | 区域加高层与全局比 |
| --- | --- | ---: | ---: | ---: | ---: |
| mp3d_observed | bfs32 | 1816000 | 1644000 | 188416 | 1.009 |
| mp3d_observed | spectral32 | 1816000 | 1690000 | 133632 | 1.004 |
| mp3d_observed | spectral64 | 1816000 | 1753000 | 64512 | 1.001 |
| mp3d_observed | spectral32_segments | 1816000 | 1690000 | 110592 | 0.992 |

## 独立复核与范围

已复核13568条任务记录，逐步核对CML评分、动作选择、实际状态、跨区和区内动作、候选审计、计算计数与模型文件身份。

同一任务在多个训练种子和条件下重复出现，分母不是独立场景数。MP3D协议复用同一保存重放列表，模型种子也影响每轮批次洗牌；并非仅改变初始化。谱分区没有使用坐标或房间标签；房间参照使用额外标签。所有局部模型与高层均常驻，因此只能从总参数数评价存储，不能用单个小模型冒充整个系统的显存占用。

区域接口保留可达性不保证CML/GCML控制成功；最近单附件选择及局部CML路线也不保证全局最短。结果用于决定下一阶段的接口、分区与学习对照。

## 屏蔽全局动作与局部逆模型的区别

另构造一个11节点解析反例：区域内是0—1—2—3—4直线，区外分别有三条两步捷径连接1到4、0到3。任务要求留在该区域，从0到4；状态编码和模型完全准确，没有训练误差。

对同一批区内动作，保留全局逆模型的对应行，与重新对区内转移计算逆模型，并不相同。这是伪逆与动作集合裁剪一般不可交换的具体例子。

| 模型与参考 | 路线 | 结果 |
| --- | --- | --- |
| masked_global_current | 0 → 1 → 0 | cycle |
| masked_global_initial | 0 → 1 → 2 → 1 | cycle |
| local_refit_current | 0 → 1 → 2 → 3 → 4 | goal_reached |
| local_refit_initial | 0 → 1 → 2 → 3 → 4 | goal_reached |
| 全局允许区外动作/current | 0 → 1 → 7 → 4 | goal_reached |
| 全局允许区外动作/initial | 0 → 1 → 7 → 4 | goal_reached |

固定参考时，全局评分在1→2上为−1/34、2→1上为+1/34，形成严格循环；局部重算后沿区域直线前进的分数均为1/2。它说明仅限制动作候选可能保留区外路径对评分的影响；局部模型或对约束条件化的评分需要反映真正允许的转移。

允许区外动作时，全局模型正常到达；逐步重算的屏蔽全局模型在0与1之间循环，局部重算模型仍成功。该反例是基于本轮问题构造的机制诊断，不属于独立抽样验证集，也不代表所有分区都会出现这种失败。图、系数和六条轨迹保存在restriction_counterexample.json。
