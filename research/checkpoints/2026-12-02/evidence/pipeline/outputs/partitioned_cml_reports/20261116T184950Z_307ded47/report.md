# 分区底层 CML 与高层规划探索

来源：/home/eai/Navigation/CMNav/outputs/partitioned_cml/20261116T184217Z_243b0fb0

各区独立训练Q/V/W/G，跨区只交接明确状态身份。所有边界端点被保留，区内宏边具有有向见证路径；见证仅用于构图与审计，实际执行依赖低层CML。

本实验是完整观察图诊断。构图使用区内可达性与最短见证代价，当前CML获得真实当前可用动作；GCML未来状态和门控由模型预测。房间标签只用于room_reference参照。原始训练与WVG校准条件分别报告。

## 接口规模

| 图族 | 分区 | 区域数 | 区域大小 | 边界状态 | 跨区动作 | 宏动作 | 不兼容入口出口对 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| four_rooms | balanced_bfs | 6 | [14, 16, 16, 16, 1, 1] | 18 | 26 | 76 | 0 |
| four_rooms | spectral_connected | 4 | [16, 16, 16, 16] | 8 | 8 | 16 | 0 |
| four_rooms | room_reference | 4 | [16, 16, 16, 16] | 8 | 8 | 16 | 0 |
| four_rooms_directed | balanced_bfs | 7 | [8, 16, 6, 1, 16, 16, 1] | 25 | 40 | 123 | 18 |
| four_rooms_directed | spectral_connected | 4 | [16, 16, 16, 16] | 8 | 4 | 12 | 0 |
| four_rooms_directed | room_reference | 4 | [16, 16, 16, 16] | 8 | 4 | 12 | 0 |
| random_connected | balanced_bfs | 12 | [16, 8, 16, 16, 1, 1, 1, 1, 1, 1, 1, 1] | 56 | 170 | 722 | 0 |
| random_connected | spectral_connected | 6 | [15, 12, 15, 8, 5, 9] | 57 | 138 | 690 | 0 |
| parallel_routes | balanced_bfs | 4 | [4, 3, 1, 1] | 8 | 16 | 28 | 0 |
| parallel_routes | spectral_connected | 3 | [4, 3, 2] | 9 | 14 | 34 | 0 |

所有门户接口均通过全体起终点可达性检查和逐条见证检查。不兼容入口出口对表示在同一区域内，某个进入状态无法到达某个离开状态；完整门户图会保留这种方向限制，单纯区域节点可能掩盖它。

![分区与边界状态](partition_maps.png)

## 平坦参照

| 图族 | 参数与参考 | CML | 无噪声GCML | 16候选GCML |
| --- | --- | ---: | ---: | ---: |
| four_rooms | trained_current | 4/32 | 0/32 | 0/32 |
| four_rooms | low_WVG_high_trained | 24/32 | 24/32 | 26/32 |
| four_rooms | low_trained_high_WVG | 4/32 | 0/32 | 0/32 |
| four_rooms | WVG_current | 24/32 | 24/32 | 26/32 |
| four_rooms_directed | trained_current | 4/40 | 1/40 | 2/40 |
| four_rooms_directed | low_WVG_high_trained | 24/40 | 24/40 | 26/40 |
| four_rooms_directed | low_trained_high_WVG | 4/40 | 1/40 | 2/40 |
| four_rooms_directed | WVG_current | 24/40 | 24/40 | 26/40 |
| random_connected | trained_current | 2/16 | 0/16 | 0/16 |
| random_connected | low_WVG_high_trained | 16/16 | 16/16 | 16/16 |
| random_connected | low_trained_high_WVG | 2/16 | 0/16 | 0/16 |
| random_connected | WVG_current | 16/16 | 16/16 | 16/16 |
| parallel_routes | trained_current | 0/10 | 0/10 | 0/10 |
| parallel_routes | low_WVG_high_trained | 8/10 | 8/10 | 10/10 |
| parallel_routes | low_trained_high_WVG | 0/10 | 0/10 | 0/10 |
| parallel_routes | WVG_current | 8/10 | 8/10 | 10/10 |

## 独立区域模型的高层对照

trained_current使用原始训练参数；WVG_current将读出校准后每步重查；WVG_initial额外固定每次子查询的起始参考。低层CML只直接使用Q/W和当前动作集合，V/G在高层GCML的想象中才直接影响后继与可用性。
low_WVG_high_trained只校准低层，保留高层训练权重；low_trained_high_WVG只校准高层，保留低层训练权重。分层校准控制复用同一检查点和任务，不重新训练。

| 图族 | 分区 | 参数与参考 | Dijkstra | 高层CML | 高层GCML无噪声 | 高层GCML16候选 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| four_rooms | balanced_bfs | trained_current | 9/32 | 5/32 | 4/32 | 5/32 |
| four_rooms | balanced_bfs | low_WVG_high_trained | 32/32 | 10/32 | 8/32 | 10/32 |
| four_rooms | balanced_bfs | low_trained_high_WVG | 9/32 | 9/32 | 9/32 | 9/32 |
| four_rooms | balanced_bfs | WVG_current | 32/32 | 32/32 | 32/32 | 32/32 |
| four_rooms | spectral_connected | trained_current | 7/32 | 6/32 | 5/32 | 6/32 |
| four_rooms | spectral_connected | low_WVG_high_trained | 32/32 | 17/32 | 9/32 | 10/32 |
| four_rooms | spectral_connected | low_trained_high_WVG | 7/32 | 7/32 | 7/32 | 7/32 |
| four_rooms | spectral_connected | WVG_current | 32/32 | 32/32 | 32/32 | 32/32 |
| four_rooms | room_reference | trained_current | 7/32 | 6/32 | 5/32 | 6/32 |
| four_rooms | room_reference | low_WVG_high_trained | 32/32 | 17/32 | 9/32 | 10/32 |
| four_rooms | room_reference | low_trained_high_WVG | 7/32 | 7/32 | 7/32 | 7/32 |
| four_rooms | room_reference | WVG_current | 32/32 | 32/32 | 32/32 | 32/32 |
| four_rooms_directed | balanced_bfs | trained_current | 10/40 | 4/40 | 3/40 | 5/40 |
| four_rooms_directed | balanced_bfs | low_WVG_high_trained | 40/40 | 11/40 | 8/40 | 10/40 |
| four_rooms_directed | balanced_bfs | low_trained_high_WVG | 10/40 | 11/40 | 11/40 | 12/40 |
| four_rooms_directed | balanced_bfs | WVG_current | 40/40 | 36/40 | 36/40 | 36/40 |
| four_rooms_directed | spectral_connected | trained_current | 7/40 | 6/40 | 5/40 | 5/40 |
| four_rooms_directed | spectral_connected | low_WVG_high_trained | 40/40 | 16/40 | 13/40 | 14/40 |
| four_rooms_directed | spectral_connected | low_trained_high_WVG | 7/40 | 7/40 | 7/40 | 7/40 |
| four_rooms_directed | spectral_connected | WVG_current | 40/40 | 31/40 | 30/40 | 40/40 |
| four_rooms_directed | room_reference | trained_current | 7/40 | 6/40 | 5/40 | 5/40 |
| four_rooms_directed | room_reference | low_WVG_high_trained | 40/40 | 16/40 | 13/40 | 14/40 |
| four_rooms_directed | room_reference | low_trained_high_WVG | 7/40 | 7/40 | 7/40 | 7/40 |
| four_rooms_directed | room_reference | WVG_current | 40/40 | 31/40 | 30/40 | 40/40 |
| random_connected | balanced_bfs | trained_current | 12/16 | 1/16 | 1/16 | 1/16 |
| random_connected | balanced_bfs | low_WVG_high_trained | 16/16 | 5/16 | 2/16 | 2/16 |
| random_connected | balanced_bfs | low_trained_high_WVG | 12/16 | 9/16 | 9/16 | 11/16 |
| random_connected | balanced_bfs | WVG_current | 16/16 | 16/16 | 16/16 | 16/16 |
| random_connected | spectral_connected | trained_current | 16/16 | 2/16 | 2/16 | 2/16 |
| random_connected | spectral_connected | low_WVG_high_trained | 16/16 | 2/16 | 2/16 | 2/16 |
| random_connected | spectral_connected | low_trained_high_WVG | 16/16 | 12/16 | 12/16 | 15/16 |
| random_connected | spectral_connected | WVG_current | 16/16 | 12/16 | 12/16 | 16/16 |
| parallel_routes | balanced_bfs | trained_current | 10/10 | 8/10 | 3/10 | 4/10 |
| parallel_routes | balanced_bfs | low_WVG_high_trained | 10/10 | 8/10 | 3/10 | 4/10 |
| parallel_routes | balanced_bfs | low_trained_high_WVG | 10/10 | 10/10 | 10/10 | 10/10 |
| parallel_routes | balanced_bfs | WVG_current | 10/10 | 10/10 | 10/10 | 10/10 |
| parallel_routes | spectral_connected | trained_current | 10/10 | 6/10 | 2/10 | 2/10 |
| parallel_routes | spectral_connected | low_WVG_high_trained | 10/10 | 6/10 | 2/10 | 2/10 |
| parallel_routes | spectral_connected | low_trained_high_WVG | 10/10 | 8/10 | 8/10 | 10/10 |
| parallel_routes | spectral_connected | WVG_current | 10/10 | 8/10 | 8/10 | 10/10 |

## 局部模型作用与计算成本

完整配对计数见[paired_local_models.csv](paired_local_models.csv)。同一图、种子、分区、高层与任务下，比较全局模型限制在区域内部与独立区域模型。wins/losses是新增成功/新增失败；乘加与路径总量只在双方共同成功的任务上比较，避免失败早停造成虚假的计算节省。

W/G乘加数只覆盖密集读出，不包括状态检索、数据搬运、Python控制或显式图搜索，因此不是总FLOPs或能耗。模型决策预算也不是严格FLOPs匹配。训练、校准及构图代价另列在summary.json。
常驻神经参数表对应CML/GCML高层；Dijkstra本身不需要高层神经矩阵，但需要显式图存储。单节点且无内部动作的区域只保留身份交接，不分配局部CML权重。

| 图族 | 分区 | 全局模型参数 | 区域模型合计 | 高层参数 | 区域加高层与全局比 |
| --- | --- | ---: | ---: | ---: | ---: |
| four_rooms | balanced_bfs | 42496 | 37376 | 15744 | 1.250 |
| four_rooms | spectral_connected | 42496 | 40960 | 3584 | 1.048 |
| four_rooms | room_reference | 42496 | 40960 | 3584 | 1.048 |
| four_rooms_directed | balanced_bfs | 41728 | 33920 | 25216 | 1.417 |
| four_rooms_directed | spectral_connected | 41728 | 40960 | 2816 | 1.049 |
| four_rooms_directed | room_reference | 41728 | 40960 | 2816 | 1.049 |
| random_connected | balanced_bfs | 64384 | 31232 | 142208 | 2.694 |
| random_connected | spectral_connected | 64384 | 37888 | 136128 | 2.703 |
| parallel_routes | balanced_bfs | 5568 | 2368 | 5888 | 1.483 |
| parallel_routes | spectral_connected | 5568 | 2880 | 7104 | 1.793 |

## 独立复核与范围

已复核9752条任务记录，逐步核对CML评分、动作选择、实际状态、跨区和区内动作、候选审计、计算计数与模型文件身份。

同一任务在两个训练种子、多个条件下重复出现，分母不是独立场景数。谱分区没有使用坐标或房间标签；房间参照使用额外标签。所有局部模型与高层均常驻，因此只能从总参数数评价存储，不能用单个小模型冒充整个系统的显存占用。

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
