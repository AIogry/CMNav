# MP3D 高层认知地图训练与可执行接口

第 300 轮高层 CML 在 48 个同场景新增起终点对上，重新训练相对直接裁剪已训练模型新增成功 3 次，新增失败 10 次。共 96 次配对评测，同一起终点在 2 个种子下重复使用。

只计不同起终点，0 个在全部模型种子上转为成功，2 个在全部种子上转为失败，38 个在全部种子上维持相同的成功或失败判定。其余 8 个的变化因种子而异，见[逐项对照](primary_pairs.csv)。

full 在完整宏图上训练并执行。full_projected 直接提取该模型的保留动作行与列，在删边宏图上执行。pruned_retrained 从同一初始切片开始，用投影到保留动作的重放重新训练。后两者的宏动作编号、底层模型、符号代价与任务相同。三个条件均使用区域模型原始读出，高层对每个当前门户重新查询目标。

对带噪声 GCML，full 与 full_projected 的动作词表不同，动作评分的归一化和同一随机种子下各动作的噪声位置均可能改变。full_projected 与 pruned_retrained 使用相同动作词表、同一任务索引和同一采样设置。

## 预定轮数的逐种子对照

|任务组|种子|规划器|完整图成功|裁剪成功|重训成功|重训新增成功 / 失败|共同成功|共同成功时执行步数（裁剪 / 重训）|
|---|---:|---|---:|---:|---:|---|---:|---|
|development|7|dijkstra|39/53|49/53|49/53|0 / 0|49|1535 / 1535|
|heldout|7|dijkstra|36/48|43/48|43/48|0 / 0|43|1253 / 1253|
|development|7|cml|26/53|26/53|25/53|0 / 1|25|406 / 384|
|heldout|7|cml|28/48|29/48|22/48|0 / 7|22|294 / 284|
|development|7|gcml_zero|19/53|19/53|21/53|3 / 1|18|164 / 143|
|heldout|7|gcml_zero|20/48|19/48|20/48|3 / 2|17|127 / 116|
|development|7|gcml_sample|21/53|22/53|22/53|1 / 1|21|187 / 186|
|heldout|7|gcml_sample|20/48|19/48|20/48|1 / 0|19|137 / 126|
|development|17|dijkstra|39/53|49/53|49/53|0 / 0|49|1536 / 1536|
|heldout|17|dijkstra|36/48|43/48|43/48|0 / 0|43|1253 / 1253|
|development|17|cml|29/53|31/53|25/53|0 / 6|25|362 / 373|
|heldout|17|cml|25/48|24/48|24/48|3 / 3|21|270 / 272|
|development|17|gcml_zero|19/53|19/53|22/53|3 / 0|19|190 / 196|
|heldout|17|gcml_zero|20/48|19/48|20/48|3 / 2|17|116 / 116|
|development|17|gcml_sample|21/53|22/53|22/53|1 / 1|21|187 / 186|
|heldout|17|gcml_sample|20/48|19/48|20/48|2 / 1|18|103 / 103|

路径长度以实际执行的底层有向边数计。上表的步数只在同一任务、同一种子、两个条件都成功时相加。development 是既有任务，heldout 是新增同场景起终点。初始模型和接口构图已接触本场景的转移。

## 高层 CML 的训练过程

|任务组|种子|轮数|完整图|裁剪|重新训练|
|---|---:|---:|---:|---:|---:|
|development|7|0|11/53|12/53|12/53|
|development|7|20|21/53|21/53|19/53|
|development|7|100|25/53|25/53|24/53|
|development|7|300|26/53|26/53|25/53|
|development|17|0|10/53|10/53|10/53|
|development|17|20|13/53|13/53|18/53|
|development|17|100|23/53|23/53|27/53|
|development|17|300|29/53|31/53|25/53|
|heldout|7|0|12/48|12/48|12/48|
|heldout|7|20|17/48|16/48|15/48|
|heldout|7|100|23/48|23/48|21/48|
|heldout|7|300|28/48|29/48|22/48|
|heldout|17|0|12/48|11/48|11/48|
|heldout|17|20|17/48|16/48|17/48|
|heldout|17|100|18/48|19/48|24/48|
|heldout|17|300|25/48|24/48|24/48|

## 高层一步诊断与训练量

G 预测当前动作可用性。FP 和 FN 分别计数误报与漏报。V 预测执行一个动作后的状态变化，在全部高层边上检查最近状态是否为正确后继。W 先对目标位移评分，再在正确的当前可用动作内检查单步选择。

|种子|条件|轮数|G 误报 / 漏报|V 后继正确|W 合法动作内正确|
|---:|---|---:|---|---:|---:|
|7|full|300|13 / 30|157/157|157/157|
|7|full_projected|300|11 / 28|143/143|143/143|
|7|pruned_retrained|300|14 / 9|143/143|141/143|
|17|full|300|16 / 36|157/157|157/157|
|17|full_projected|300|14 / 33|143/143|143/143|
|17|pruned_retrained|300|13 / 10|143/143|141/143|

种子 7 每轮重放，完整图含 3140 次转移、733 个轨迹批次，删边图含 2860 次转移、910 个批次。删边会截断轨迹，各保留动作在每轮的访问次数保持一致。

种子 17 每轮重放，完整图含 3140 次转移、735 个轨迹批次，删边图含 2860 次转移、909 个批次。删边会截断轨迹，各保留动作在每轮的访问次数保持一致。

## 预定轮数的失败阶段

|任务组|种子|条件|规划器|失败阶段|原因|次数|
|---|---:|---|---|---|---|---:|
|heldout|7|full|cml|entry|local_state_cycle|1|
|heldout|7|full|cml|macro_execution|high_state_cycle|1|
|heldout|7|full|cml|macro_execution|local_state_cycle|17|
|heldout|7|full|cml|same_region|local_state_cycle|1|
|heldout|7|full_projected|cml|entry|local_state_cycle|1|
|heldout|7|full_projected|cml|macro_execution|high_state_cycle|17|
|heldout|7|full_projected|cml|same_region|local_state_cycle|1|
|heldout|7|pruned_retrained|cml|entry|local_state_cycle|1|
|heldout|7|pruned_retrained|cml|macro_execution|high_state_cycle|24|
|heldout|7|pruned_retrained|cml|same_region|local_state_cycle|1|
|heldout|17|full|cml|entry|local_state_cycle|1|
|heldout|17|full|cml|macro_execution|high_state_cycle|6|
|heldout|17|full|cml|macro_execution|local_state_cycle|15|
|heldout|17|full|cml|same_region|local_state_cycle|1|
|heldout|17|full_projected|cml|entry|local_state_cycle|1|
|heldout|17|full_projected|cml|macro_execution|high_state_cycle|22|
|heldout|17|full_projected|cml|same_region|local_state_cycle|1|
|heldout|17|pruned_retrained|cml|entry|local_state_cycle|1|
|heldout|17|pruned_retrained|cml|macro_execution|high_state_cycle|22|
|heldout|17|pruned_retrained|cml|same_region|local_state_cycle|1|

## 可复核数据

[逐任务压缩记录](task_scores.csv.gz)保存实际步数、最短步数、规划决策计数、调用与状态。[条件汇总](cohort_results.csv)、[配对比较](paired_results.csv)、[失败原因](failures.csv)与[检查点诊断](high_model_census.csv)覆盖所有预定轮数。[训练历史](training_history.csv)保存每种训练条件逐轮按转移数加权的预测、逆模型和可用性损失。

记录审计覆盖实际路线、CML动作分数、GCML全部候选的合法性、已记录噪声下的动作选择、候选选择和决策计数。每个想象查询的第一个候选还从冻结Q/V/W/G复算状态与读出。噪声数值采用记录中保存的采样结果。
