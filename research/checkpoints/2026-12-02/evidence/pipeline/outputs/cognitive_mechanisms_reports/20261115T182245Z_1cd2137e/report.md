# CML/GCML 机制分析与层次化对照

本报告重新审计保存的逐任务路线和候选，不重跑训练。所有成绩属于给定有限图或已观察经验图的机制诊断，不是视觉或真机导航。

## 输入与范围

- 理想模型：/home/eai/Navigation/CMNav/outputs/inverse_geometry/20261115T135812Z_da0b51dd
- 实际训练：/home/eai/Navigation/CMNav/outputs/inverse_geometry_trained/20261115T151540Z_ab8b7d68
- 层次化：/home/eai/Navigation/CMNav/outputs/hierarchy_mechanisms/20261115T172510Z_00cf9faa

每个起终点对在不同训练种子或尺度下的结果相关；表中分母是记录数，不是独立环境数量。随机图初次探索未失败，随后构造双 hub 反例；验证协议明确保留该探索历史。

## 理想逆模型：失效不是必须由预测误差造成

两 hub 各有 k 条长度 L 的分支到共同目标，当 kL>k+L，最小范数逆读出的逐步重查产生严格两点循环。k=3,L=2 只需9个状态。固定最初参考使反向动作得负分，从而避免该反例。

| 编码/参考 | 双向图成功记录 |
| --- | ---: |
| identity/current | 22270/24580 |
| identity/initial | 24580/24580 |
| gaussian_full/current | 22266/24580 |
| gaussian_full/initial | 24580/24580 |
| gaussian_reduced/current | 2131/24580 |
| gaussian_reduced/initial | 3034/24580 |

固定参考全成功的条件：有限双向连通图、编码在转移差空间上单射、精确最小范数逆、完整合法当前动作、无噪声、足够步数。该条件不保证最短路径。三维有损编码明显不满足保证。

## 原生 GCML：同一冻结模型上的交叉消融

W 为最小范数逆拟合；V 为准确的已观察状态差；G 为全部已观察节点的可用动作读出拟合。三者都不使用测试最短路径或测试目标标签。它们增加了离线求解/记忆访问条件，不能算原始局部更新的免费能力。

| 条件 | 成功记录 |
| --- | ---: |
| raw_current | 21/224 |
| G_current | 88/224 |
| G_initial | 116/224 |
| WVG_current | 160/224 |
| WVG_initial | 190/224 |

这批模型的一步预测误差已经很小，G 校准与 W 校准仍影响任务结果。单独固定参考未自动修复所有原始模型；必须区分门控、逆读出、预测和查询语义。当前训练轮数固定，不能由原始模型成绩推断任意训练预算下的能力上限。

![逆模型与交叉消融](inverse_mechanisms.png)

## 闭环查询集

这里每一步接收真实下一节点并使用真实当前动作集合，不能与完全内部想象混为同一个信息条件。

查询集是否为穷举或固定抽样，以源协议及每项pair_selection为准；距离分层样本不是均匀随机任务的无偏成功率估计。

| 读出/参考 | 成功记录 |
| --- | ---: |
| minimum_norm_current | 634/896 |
| minimum_norm_initial | 766/896 |
| raw_current | 323/896 |
| raw_initial | 427/896 |

### 分开双向与有向图

| 图类别 | 原生GCML条件 | 成功记录 |
| --- | --- | ---: |
| bidirected | raw_current | 7/120 |
| bidirected | G_current | 50/120 |
| bidirected | G_initial | 62/120 |
| bidirected | WVG_current | 96/120 |
| bidirected | WVG_initial | 120/120 |
| directed | raw_current | 14/104 |
| directed | G_current | 38/104 |
| directed | G_initial | 54/104 |
| directed | WVG_current | 64/104 |
| directed | WVG_initial | 70/104 |

## 现有 landmark 层次方案

复用原有轨迹选点、宏轨迹重放和两层执行代码；高层有额外训练与参数。所有方法共享总模型转移上限，实际消耗及每层词表不同，不称为严格 FLOPs 匹配。固定参考在每次子查询开始时重置。本轮每次查询均为单候选，已排除零噪声重复采样；仍需区分查询次数、每层词表和预处理成本。

下表胜负基准为 `flat_model_search`。

| 条件/尺度/方法 | 成功记录 | 相对平坦新增成功 | 相对平坦新增失败 |
| --- | ---: | ---: | ---: |
| G_compete_budget4/4/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/4/hierarchical_model_search | 179/224 | 0 | 45 |
| G_compete_budget128/4/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/4/hierarchical_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/4/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/4/hierarchical_model_search | 179/224 | 0 | 45 |
| G_accept_if_found_budget128/4/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/4/hierarchical_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/4/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/4/hierarchical_model_search | 217/224 | 0 | 7 |
| G_skip_budget128/4/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget128/4/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_skip_budget128/4/hierarchical_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/8/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/8/hierarchical_dijkstra_model_search | 214/224 | 0 | 10 |
| G_compete_budget4/8/hierarchical_model_search | 176/224 | 0 | 48 |
| G_compete_budget128/8/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/8/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/8/hierarchical_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/8/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/8/hierarchical_dijkstra_model_search | 214/224 | 0 | 10 |
| G_accept_if_found_budget4/8/hierarchical_model_search | 176/224 | 0 | 48 |
| G_accept_if_found_budget128/8/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/8/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/8/hierarchical_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/8/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/8/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/8/hierarchical_model_search | 215/224 | 0 | 9 |
| G_skip_budget128/8/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget128/8/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_skip_budget128/8/hierarchical_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/16/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget4/16/hierarchical_dijkstra_model_search | 216/224 | 0 | 8 |
| G_compete_budget4/16/hierarchical_model_search | 216/224 | 0 | 8 |
| G_compete_budget128/16/flat_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/16/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_compete_budget128/16/hierarchical_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/16/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget4/16/hierarchical_dijkstra_model_search | 216/224 | 0 | 8 |
| G_accept_if_found_budget4/16/hierarchical_model_search | 216/224 | 0 | 8 |
| G_accept_if_found_budget128/16/flat_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/16/hierarchical_dijkstra_model_search | 224/224 | 0 | 0 |
| G_accept_if_found_budget128/16/hierarchical_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/16/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget4/16/hierarchical_dijkstra_model_search | 219/224 | 0 | 5 |
| G_skip_budget4/16/hierarchical_model_search | 211/224 | 0 | 13 |
| G_skip_budget128/16/flat_model_search | 224/224 | 0 | 0 |
| G_skip_budget128/16/hierarchical_dijkstra_model_search | 219/224 | 0 | 5 |
| G_skip_budget128/16/hierarchical_model_search | 219/224 | 0 | 5 |

![尺度对照](hierarchy_scales.png)

不要把不同尺度重复出现的同一平坦结果相加为更多独立证据。每张图、种子、尺度的实际模型转移数、图搜索展开数、成功路线代价和高层额外训练量保存在 summary.json 与源记录。先查看逐图胜负和失败阶段，再判断层次化适用范围。

### 与强平坦模型搜索配对比较

以下工作量和路径比率只在双方都成功的同一查询上计算。预测数不是FLOPs；比例是配对子集内总数之比。失败次数另列。

| 条件/尺度/方法 | 共同成功 | 胜/负 | 预测数比 | 路径边数比 |
| --- | ---: | ---: | ---: | ---: |
| G_compete_budget4/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.804 | 1.043 |
| G_compete_budget4/4/hierarchical_model_search | 179 | 0/45 | 1.594 | 1.086 |
| G_compete_budget128/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.804 | 1.043 |
| G_compete_budget128/4/hierarchical_model_search | 224 | 0/0 | 1.587 | 1.125 |
| G_accept_if_found_budget4/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.793 | 1.043 |
| G_accept_if_found_budget4/4/hierarchical_model_search | 179 | 0/45 | 1.363 | 1.086 |
| G_accept_if_found_budget128/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.793 | 1.043 |
| G_accept_if_found_budget128/4/hierarchical_model_search | 224 | 0/0 | 1.424 | 1.125 |
| G_skip_budget4/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.311 | 1.085 |
| G_skip_budget4/4/hierarchical_model_search | 217 | 0/7 | 1.127 | 1.213 |
| G_skip_budget128/4/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.311 | 1.085 |
| G_skip_budget128/4/hierarchical_model_search | 224 | 0/0 | 1.158 | 1.211 |
| G_compete_budget4/8/hierarchical_dijkstra_model_search | 214 | 0/10 | 1.023 | 1.032 |
| G_compete_budget4/8/hierarchical_model_search | 176 | 0/48 | 1.387 | 1.000 |
| G_compete_budget128/8/hierarchical_dijkstra_model_search | 224 | 0/0 | 1.047 | 1.034 |
| G_compete_budget128/8/hierarchical_model_search | 224 | 0/0 | 1.613 | 1.097 |
| G_accept_if_found_budget4/8/hierarchical_dijkstra_model_search | 214 | 0/10 | 1.000 | 1.032 |
| G_accept_if_found_budget4/8/hierarchical_model_search | 176 | 0/48 | 1.000 | 1.000 |
| G_accept_if_found_budget128/8/hierarchical_dijkstra_model_search | 224 | 0/0 | 1.026 | 1.034 |
| G_accept_if_found_budget128/8/hierarchical_model_search | 224 | 0/0 | 1.422 | 1.097 |
| G_skip_budget4/8/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.412 | 1.127 |
| G_skip_budget4/8/hierarchical_model_search | 215 | 0/9 | 1.070 | 1.253 |
| G_skip_budget128/8/hierarchical_dijkstra_model_search | 224 | 0/0 | 0.412 | 1.127 |
| G_skip_budget128/8/hierarchical_model_search | 224 | 0/0 | 1.098 | 1.259 |
| G_compete_budget4/16/hierarchical_dijkstra_model_search | 216 | 0/8 | 1.094 | 1.000 |
| G_compete_budget4/16/hierarchical_model_search | 216 | 0/8 | 1.259 | 1.000 |
| G_compete_budget128/16/hierarchical_dijkstra_model_search | 224 | 0/0 | 1.180 | 1.020 |
| G_compete_budget128/16/hierarchical_model_search | 224 | 0/0 | 1.396 | 1.028 |
| G_accept_if_found_budget4/16/hierarchical_dijkstra_model_search | 216 | 0/8 | 1.000 | 1.000 |
| G_accept_if_found_budget4/16/hierarchical_model_search | 216 | 0/8 | 1.000 | 1.000 |
| G_accept_if_found_budget128/16/hierarchical_dijkstra_model_search | 224 | 0/0 | 1.096 | 1.020 |
| G_accept_if_found_budget128/16/hierarchical_model_search | 224 | 0/0 | 1.164 | 1.028 |
| G_skip_budget4/16/hierarchical_dijkstra_model_search | 219 | 0/5 | 0.675 | 1.304 |
| G_skip_budget4/16/hierarchical_model_search | 211 | 0/13 | 1.051 | 1.403 |
| G_skip_budget128/16/hierarchical_dijkstra_model_search | 219 | 0/5 | 0.675 | 1.304 |
| G_skip_budget128/16/hierarchical_model_search | 219 | 0/5 | 1.090 | 1.397 |

各阶段预测开销详见summary.json的phase_model_transitions；区分直接尝试、高层查询与局部宏执行，不能将它们都归因为高层表示。

按图族、有向性、规模、尺度和条件分组的完整配对计数见[hierarchy_strata.csv](hierarchy_strata.csv)。其中预测与路径总量均只含共同成功任务，失败原因保存在summary.json的hierarchy_strata。两个训练种子不等于两个独立拓扑；完整工作量仍须计入高层额外模型和预处理。

## 原MP3D经验图与有向边界

以下在同一冻结经验图上检查，并未运行Habitat物理控制。旧5个开发查询与48个新分层抽样查询分开计数；新查询仍属于已观察的同一场景。模型内搜索只用G、V和原型检索生成未来边，真实图仅事后检查；回溯与访问记忆属于明确增加的计算机制，不能称为单次CML查询的能力。

| 条件 | 总成功 | 旧任务 | 新查询 | 模型转移合计 | 搜索展开 | 成功路径平均边数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw_budget495 | 43/53 | 5/5 | 38/48 | 9328 | 2167 | 29.33 |
| raw_budget2356 | 53/53 | 5/5 | 48/48 | 14128 | 2768 | 30.40 |
| precision_only | 53/53 | 5/5 | 48/48 | 5158 | 2768 | 30.40 |
| recall_only | 44/53 | 5/5 | 39/48 | 8511 | 2077 | 28.77 |
| sink_labels_only | 53/53 | 5/5 | 48/48 | 5204 | 2768 | 30.40 |
| full_minimum_change | 53/53 | 5/5 | 48/48 | 4939 | 2616 | 30.15 |

同一观察图上的 Dijkstra 参照：53/53，平均路径 27.26 条边，累计展开 7019 个节点。它读取显式观察图，不能把其节点展开与神经模型转移计数当作同等FLOPs。

不同方法成功子集不同时，成功路径均值不能直接当成配对路径质量结论。精确目标距离过滤另作为特权上界，不能与无该信息的模型内搜索混合。它要求已观察图上的目标距离，因此不属于学习算法的泛化证明。

## 与目标无关的一步普查

| 条件 | G假阳性 | G漏报 | 正确转移检索 |
| --- | ---: | ---: | ---: |
| raw | 1862 | 1 | 495/495 |
| G | 0 | 0 | 495/495 |
| VG | 0 | 0 | 495/495 |
| WVG | 0 | 0 | 495/495 |

普查覆盖已知原型和已观察动作，不覆盖任意离流形潜状态或未见环境。审计标签没有进入规划器。

## 门控错误与预算的反事实

选择性修复使用已有观察图标签，目标由全局普查确定，不使用评测路径。该轮是固定开发查询上的因果定位，CPU明确执行，不直接与先前CUDA计时比较。

| 条件 | 修复后FP/FN | 申请改变的分数项 | 非目标分数最大数值变化 |
| --- | ---: | ---: | ---: |
| precision_only | 0/1 | 1862 | 3e-05 |
| recall_only | 1862/0 | 1 | 1.37e-05 |
| sink_labels_only | 4/1 | 6435 | 3.81e-05 |
| full_minimum_change | 0/0 | 163845 | 0 |

成功率100%仍可能掩盖未修复的模型错误，例如精度修复保留漏报、只修复无出边状态仍可留下其他假阳性。因此查询成绩与模型完整性必须分别报告。

## 理论与后续工作

对 D=QB，最小 one-hot 逆回归平方误差为 m-rank(D)，均方分母为 m²。不可消除的回归残差不自动导致导航失败；具体的双 hub 反例才说明策略层面的失效。

精确逆的固定查询可写成 B⁺(e_goal-e_start)，与已有[电流路由](https://arxiv.org/abs/0909.2859)相关。当前不主张电流路由本身的新颖性；CML 的机制联系与算法改进还需要针对性先行工作核验。

各维度、原经验图与有向边界的完成状态以本报告输入和持续研究记录为准。仍需用更大规模的独立图、计算预算曲线与新方法组合验证研究主张；结构学习及连续/视觉执行可作为后续扩展。有限图100%不代表真实机器人100%。

## 审计

重新检查的任务记录：{'ideal': 148920, 'trained_closed_loop': 3584, 'native_gcml': 1120, 'hierarchy': 12096, 'gate_counterfactual': 583}。
输入指纹见 input_hashes.json，检查结果见 verification.json；本报告源码快照位于 source/。
