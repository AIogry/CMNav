# 固定 Q 后的 G 读出拟合

源 checkpoint：`/home/eai/Navigation/CMNav/outputs/gcml_subgoals/20261023T163827Z_7efd60cf`。
Q/V/W 全程冻结；没有导航、没有新增环境经验。原始联合训练计数保留，G-only 训练单独记录。

## 线性表达能力参考

| 参考 | rank | condition | float32 源 RMSE | 源 FP/FN | 汇点 FP | G Frobenius |
|---|---:|---:|---:|---:|---:|---:|
| source_uniform_minimum_norm | 318 | 112.134 | 5.84289e-08 | 0/0 | 14 | 12.0074 |
| source_trajectory_weighted_minimum_norm | 318 | 121.748 | 5.84289e-08 | 0/0 | 14 | 12.0074 |
| source_trajectory_weighted_minimum_change | 318 | 121.748 | 2.75089e-07 | 0/0 | 441 | 57.2132 |
| all_states_uniform_minimum_norm | 331 | 114.221 | 5.89657e-08 | 0/0 | 0 | 12.1715 |
| all_states_trajectory_plus_sink_batch_weighted_minimum_norm | 331 | 190.627 | 5.89657e-08 | 0/0 | 0 | 12.1715 |

最小范数解会删除未受监督方向上的原始随机分量；minimum-change 解保留这些分量，更接近从原 G 出发的无正则固定特征梯度下降极限。两者的汇点表现不能混为一谈。

## 同源预算的固定 100 轮迭代

| 条件 | 源 RMSE | 源正标签 RMSE | 源 FP/FN | 汇点 RMSE | 汇点 FP |
|---|---:|---:|---:|---:|---:|
| sources_only_lr_0.0005 | 0.0581758 | 0.254595 | 1/21 | 0.34027 | 463 |
| sources_only_lr_0.001 | 0.0433691 | 0.190253 | 0/4 | 0.33708 | 460 |
| sources_only_lr_0.002 | 0.0274508 | 0.119219 | 0/2 | 0.334974 | 450 |
| sources_plus_sinks_lr_0.0005 | 0.0581641 | 0.255031 | 1/21 | 0.3149 | 380 |
| sources_plus_sinks_lr_0.001 | 0.043408 | 0.190804 | 0/4 | 0.29491 | 301 |
| sources_plus_sinks_lr_0.002 | 0.0277375 | 0.119966 | 0/2 | 0.264324 | 195 |

每个条件重放相同 1273 个原始片段、每轮 9900 个源样本，共 100 轮。所有条件使用同一批次顺序，从原 checkpoint 的同一 G 开始。
补汇点条件每轮额外增加一个 13 状态的全零标签批次，总计额外 1300 次状态曝光、100 次更新；它与源状态条件匹配源预算，不匹配总预算。

## 解释边界

这些是同一已知经验图上的线性读出与优化诊断，不是新场景泛化或导航成功结果。
来源状态集合来自实际训练转移，汇点的零标签仅表示没有已观察出边。
逐轮实际学习率、截断计数、正负误差与分类保存在 readout_epochs.jsonl 和每个条件的 readout_training.json。
SVD 奇异谱、rcond、最小范数选择与 float64/float32 差异均保存在 least_squares/ 中；算子范数仅提供输入漂移放大上界，没有伪称测量了新的想象轨迹。
