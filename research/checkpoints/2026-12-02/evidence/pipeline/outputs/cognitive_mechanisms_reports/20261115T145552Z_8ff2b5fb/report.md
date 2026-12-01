# CML/GCML 机制分析与层次化对照

本报告重新审计保存的逐任务路线和候选，不重跑训练。所有成绩属于给定有限图或已观察经验图的机制诊断，不是视觉或真机导航。

## 输入与范围

- 理想模型：/home/eai/Navigation/CMNav/outputs/inverse_geometry/20261115T135812Z_da0b51dd
- 实际训练：/home/eai/Navigation/CMNav/outputs/inverse_geometry_trained/20261115T142200Z_9fc82555
- 层次化：/home/eai/Navigation/CMNav/outputs/hierarchy_mechanisms/20261115T142620Z_c2f2db81
- 原经验图：/home/eai/Navigation/CMNav/outputs/observed_inverse_geometry/20261115T143644Z_58d1db9c
- 模型内系统搜索：/home/eai/Navigation/CMNav/outputs/observed_inverse_geometry/20261115T145144Z_8b46708b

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
| raw_current | 105/150 |
| W_current | 107/150 |
| V_current | 105/150 |
| G_current | 138/150 |
| WV_current | 107/150 |
| WG_current | 141/150 |
| VG_current | 138/150 |
| WVG_current | 141/150 |
| raw_initial | 115/150 |
| WVG_initial | 150/150 |
| raw_current_noise | 113/150 |
| raw_initial_noise | 114/150 |

这批模型的一步预测误差已经很小，G 校准与 W 校准仍影响任务结果。单独固定参考未自动修复所有原始模型；必须区分门控、逆读出、预测和查询语义。当前训练轮数固定，不能由原始模型成绩推断任意训练预算下的能力上限。

![逆模型与交叉消融](inverse_mechanisms.png)

## 闭环查询：完整起终点穷举

这里每一步接收真实下一节点并使用真实当前动作集合，不能与完全内部想象混为同一个信息条件。

| 读出/参考 | 成功记录 |
| --- | ---: |
| minimum_norm_current | 5310/5628 |
| minimum_norm_initial | 5628/5628 |
| raw_current | 4906/5628 |
| raw_initial | 5452/5628 |

## 现有 landmark 层次方案

复用原有轨迹选点、宏轨迹重放和两层执行代码；高层有额外训练与参数。所有方法共享总模型转移上限，实际消耗及每层词表不同，不称为严格 FLOPs 匹配。固定参考在每次子查询开始时重置。本轮每次查询均为单候选，已排除零噪声重复采样；仍需区分查询次数、每层词表和预处理成本。

| 条件/尺度/方法 | 成功记录 | 相对平坦新增成功 | 相对平坦新增失败 |
| --- | ---: | ---: | ---: |
| raw_current/2/flat_gcml | 136/198 | 0 | 0 |
| raw_current/2/hierarchical_dijkstra | 167/198 | 33 | 2 |
| raw_current/2/hierarchical_gcml | 154/198 | 22 | 4 |
| G_current/2/flat_gcml | 169/198 | 0 | 0 |
| G_current/2/hierarchical_dijkstra | 185/198 | 19 | 3 |
| G_current/2/hierarchical_gcml | 174/198 | 19 | 14 |
| WVG_current/2/flat_gcml | 177/198 | 0 | 0 |
| WVG_current/2/hierarchical_dijkstra | 197/198 | 20 | 0 |
| WVG_current/2/hierarchical_gcml | 197/198 | 20 | 0 |
| WVG_initial/2/flat_gcml | 198/198 | 0 | 0 |
| WVG_initial/2/hierarchical_dijkstra | 198/198 | 0 | 0 |
| WVG_initial/2/hierarchical_gcml | 198/198 | 0 | 0 |
| raw_current/4/flat_gcml | 136/198 | 0 | 0 |
| raw_current/4/hierarchical_dijkstra | 164/198 | 30 | 2 |
| raw_current/4/hierarchical_gcml | 153/198 | 18 | 1 |
| G_current/4/flat_gcml | 169/198 | 0 | 0 |
| G_current/4/hierarchical_dijkstra | 190/198 | 21 | 0 |
| G_current/4/hierarchical_gcml | 185/198 | 16 | 0 |
| WVG_current/4/flat_gcml | 177/198 | 0 | 0 |
| WVG_current/4/hierarchical_dijkstra | 198/198 | 21 | 0 |
| WVG_current/4/hierarchical_gcml | 198/198 | 21 | 0 |
| WVG_initial/4/flat_gcml | 198/198 | 0 | 0 |
| WVG_initial/4/hierarchical_dijkstra | 198/198 | 0 | 0 |
| WVG_initial/4/hierarchical_gcml | 198/198 | 0 | 0 |
| raw_current/6/flat_gcml | 136/198 | 0 | 0 |
| raw_current/6/hierarchical_dijkstra | 173/198 | 38 | 1 |
| raw_current/6/hierarchical_gcml | 166/198 | 30 | 0 |
| G_current/6/flat_gcml | 169/198 | 0 | 0 |
| G_current/6/hierarchical_dijkstra | 186/198 | 21 | 4 |
| G_current/6/hierarchical_gcml | 190/198 | 21 | 0 |
| WVG_current/6/flat_gcml | 177/198 | 0 | 0 |
| WVG_current/6/hierarchical_dijkstra | 195/198 | 18 | 0 |
| WVG_current/6/hierarchical_gcml | 196/198 | 19 | 0 |
| WVG_initial/6/flat_gcml | 198/198 | 0 | 0 |
| WVG_initial/6/hierarchical_dijkstra | 198/198 | 0 | 0 |
| WVG_initial/6/hierarchical_gcml | 198/198 | 0 | 0 |

![尺度对照](hierarchy_scales.png)

不要把不同尺度重复出现的同一平坦结果相加为更多独立证据。每张图、种子、尺度的实际模型转移数、图搜索展开数、成功路线代价和高层额外训练量保存在 summary.json 与源记录。先查看逐图胜负和失败阶段，再判断层次化适用范围。

## 原MP3D经验图与有向边界

以下在同一冻结经验图上检查，并未运行Habitat物理控制。旧5个开发查询与48个新分层抽样查询分开计数；新查询仍属于已观察的同一场景。模型内搜索只用G、V和原型检索生成未来边，真实图仅事后检查；回溯与访问记忆属于明确增加的计算机制，不能称为单次CML查询的能力。

| 条件 | 总成功 | 旧任务 | 新查询 | 模型转移合计 | 搜索展开 | 成功路径平均边数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw_current | 22/53 | 2/5 | 20/48 | 26456 | — | 12.50 |
| raw_initial | 32/53 | 3/5 | 29/48 | 65424 | — | 20.41 |
| G_current | 23/53 | 2/5 | 21/48 | 5744 | — | 13.00 |
| G_initial | 35/53 | 4/5 | 31/48 | 10328 | — | 22.43 |
| WVG_current | 39/53 | 4/5 | 35/48 | 9688 | — | 23.03 |
| WVG_initial | 43/53 | 5/5 | 38/48 | 12304 | — | 28.93 |
| G_current_noise | 19/53 | 0/5 | 19/48 | 2827 | — | 6.63 |
| G_initial_noise | 21/53 | 0/5 | 21/48 | 3280 | — | 7.48 |
| G_projected_current | 23/53 | 2/5 | 21/48 | 5744 | — | 13.00 |
| G_projected_initial | 35/53 | 4/5 | 31/48 | 10328 | — | 22.43 |
| search_G_cml | 53/53 | 5/5 | 48/48 | 4939 | 2616 | 30.15 |
| search_G_action_id | 53/53 | 5/5 | 48/48 | 12137 | 7211 | 37.26 |
| search_G_random_s5 | 53/53 | 5/5 | 48/48 | 13117 | 8006 | 35.75 |
| search_G_random_s7 | 53/53 | 5/5 | 48/48 | 10532 | 6425 | 37.21 |
| search_G_random_s11 | 53/53 | 5/5 | 48/48 | 11252 | 6870 | 37.68 |

同一观察图上的 Dijkstra 参照：53/53，平均路径 27.26 条边，累计展开 7019 个节点。它读取显式观察图，不能把其节点展开与神经模型转移计数当作同等FLOPs。

不同方法成功子集不同时，成功路径均值不能直接当成配对路径质量结论。精确目标距离过滤另作为特权上界，不能与无该信息的模型内搜索混合。它要求已观察图上的目标距离，因此不属于学习算法的泛化证明。

## 理论与后续工作

对 D=QB，最小 one-hot 逆回归平方误差为 m-rank(D)，均方分母为 m²。不可消除的回归残差不自动导致导航失败；具体的双 hub 反例才说明策略层面的失效。

精确逆的固定查询可写成 B⁺(e_goal-e_start)，与已有[电流路由](https://arxiv.org/abs/0909.2859)相关。当前不主张电流路由本身的新颖性；CML 的机制联系与算法改进还需要针对性先行工作核验。

各维度、原经验图与有向边界的完成状态以本报告输入和持续研究记录为准。仍需用更大规模的独立图、计算预算曲线与新方法组合验证研究主张；结构学习及连续/视觉执行可作为后续扩展。有限图100%不代表真实机器人100%。

## 审计

重新检查的任务记录：{'ideal': 148920, 'trained_closed_loop': 22512, 'native_gcml': 1800, 'hierarchy': 7128, 'observed': 689, 'search': 636}。
输入指纹见 input_hashes.json，检查结果见 verification.json；本报告源码快照位于 source/。
