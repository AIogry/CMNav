# GCML 首轮实现与实验

日期：2026-10-23 开始，2026-10-24 凌晨完成（Asia/Shanghai）。分支：`proto/pipeline`。当前为单场景真值状态诊断。

## 1. 本轮范围

实现 GCML 的局部学习、多候选连续想象、完整路线选择和逐边闭环执行；解决原五任务只有一个受图支持的问题，然后比较 GCML 与 Dijkstra。

实现位置：

- [GCML 核心](/home/eai/Navigation/CMNav/src/cmnav/methods/gcml.py)：纯 PyTorch 算法，Q/V/W/G 与规划，不调用模拟器或最短路。
- [配置](/home/eai/Navigation/CMNav/configs/mp3d_gcml.yaml)、[配置校验](/home/eai/Navigation/CMNav/src/cmnav/configuration/gcml_navigation.py)。
- [覆盖任务清单](/home/eai/Navigation/CMNav/src/cmnav/data/supported_navigation_tasks.py)：独立冻结清单，不改原学习计划。
- [工作流](/home/eai/Navigation/CMNav/src/cmnav/workflows/gcml_navigation.py)：来源校验、训练、快照和评测。
- [执行与审计](/home/eai/Navigation/CMNav/src/cmnav/evaluation/oracle_graph_navigation.py)、[候选审计](/home/eai/Navigation/CMNav/src/cmnav/evaluation/gcml_diagnostics.py)。

## 2. 五条图支持路径

冻结清单：[c8b71643…](/home/eai/Navigation/CMNav/data/supported_navigation_tasks/c8b71643ad436c304e6d60031745f31134e4756f94425620faae79caa34f7e8a.json)。

使用原来 20 条参考经历形成的同一张经验图：331 节点、495 条有向边、769 次观察转移。未补采、未添加反向边，也未以测试目标补图。

在该场景的 81,967 个官方 train 任务中，排除用于学习的任务及相同起终点几何，以 NavMesh 测地距离验证起终点到图节点均不超过 0.5 m，并要求有向可达、按既有边成本的最短路线至少包含 8 条边。21,954 个候选符合条件；以 seed=23 冻结 5 个不同图节点对。

| 顺序 | 官方任务 ID | 起点→终点节点 | 参考图路径边数 | 参考图代价 / m |
| --- | --- | --- | ---: | ---: |
| 1 | 45706 | 302→79 | 25 | 6.338 |
| 2 | 28855 | 271→42 | 25 | 6.503 |
| 3 | 66742 | 273→106 | 54 | 14.061 |
| 4 | 42528 | 246→96 | 53 | 13.656 |
| 5 | 25290 | 252→296 | 44 | 11.395 |

图代价为参考经历中观察到的平均位移累计值，不包含所有转向成本，不等于实际执行步数或理想 NavMesh 最短距离。

原五任务及其覆盖审计仍保留。原 81735 受图支持；另三条目标不支持、一条起点不支持。本轮是**另外冻结的图覆盖条件下开发集**，没有把原任务改写成覆盖成功。筛选不读取模型参数或模型成绩，不用于训练重放。

## 3. GCML 学习公式与参考差异

固定官方 notebook 提交 `f91243f20414f9380ebdfc6a48fb6b35eb20eb89`，SHA256 为 `0eeec3941246fa46bbbf6e7ff85be46d901cf758c1ef76f237833913034c1644`。完整来源见 [gcml_reference.json](/home/eai/Navigation/CMNav/configs/gcml_reference.json)。

本实现是依据 [官方 notebook](https://github.com/LH-cbicr/GCML/blob/f91243f20414f9380ebdfc6a48fb6b35eb20eb89/gcml_abstract_graph.ipynb) 的 PointNav 适配，不称为完全复现 [发表论文](https://www.nature.com/articles/s42256-026-01254-4)。

对一个长度为 B 的转移批次，取更新前的源状态 S、后继状态 S′、状态差 X=S′−S、动作独热标签 Y、源节点已观察出边多热标签 F：

\[
E_Q=X-V_A,\qquad
Q_{\mathrm{target}}\leftarrow Q_{\mathrm{target}}-0.1E_Q,\qquad
V_A\leftarrow V_A+0.01E_Q.
\]

\[
W\leftarrow W+\frac{\eta_W^{\mathrm{eff}}}{B}(Y-WX)X^T,
\quad
G\leftarrow G+\frac{\eta_G^{\mathrm{eff}}}{B}(F-GS)S^T.
\]

W 使用 notebook 的残差更新；发表论文式 14 仍为纯 Hebbian 更新。G 按发表论文式 17 对齐当前状态，纠正 notebook 预测下一状态但监督和写入用当前状态的不一致。

请求学习率为 ηW=0.001、ηG=0.0005；增加显式保守步长上界：

\[
\eta_W^{\mathrm{eff}}=\min(\eta_W,1.8B/\|X\|_F^2),\quad
\eta_G^{\mathrm{eff}}=\min(\eta_G,1.8B/\|S\|_F^2).
\]

因为 λmax(XXᵀ/B)≤‖X‖²F/B，这将固定批次最小二乘更新的谱步长限制在 2 以下；该措施**不证明联合变化的 Q/V/W/G 全系统收敛**。逐轮保存实际学习率、截断次数、矩阵范数和更新范数。

1000 维，float32，PyTorch CPU；全部 1273 个非空均衡片段参与每轮学习，每轮 9900 条转移，100 轮共 990,000 次，每条边共 2000 次。每批 target/action 无重复，所有残差用同一更新前表征。W/G 按片段均值更新，因此“访问次数均衡”不等于每条边的累计更新权重完全相等。

G 的标签来源仅是经验图已观察的出边。13 个无出边节点不作为训练源出现；其 G 输出没有直接的零出边监督，需与 318 个有出边节点的指标分别解释。

## 4. 想象与选择规则

\[
z_0=q_s,\quad u_k=W(q_g-z_k),\quad
\tilde u_k=u_k/\max(\|u_k\|_2,10^{-12}),\quad
z_{k+1}=z_k+v_{a_k}.
\]

- K=64 个候选，H=96 层，单次规划至多 6144 次潜状态转移；每次用私有 RNG 生成 σ=0.2 的独立高斯噪声。每任务初始化随机流，重规划推进随机流。
- 第一层使用当前节点真实已观察出边。之后，主 GCML 使用 Gz≥0.5；图辅助 GCML 使用可靠最近 Q 检索节点的已观察出边。
- 硬屏蔽使用负无穷，不按 W 正负删除合法动作；空集合直接终止该候选。
- 连续使用 z+V，不将预测状态吸附到 Q、不通过动作终点查表替换预测。
- 在行动更新后判定目标。最近 Q 距离≤0.1，且相对次近距离差≥0.1，才接受状态关联；该阈值是潜空间尺度，不是物理米制距离。
- 单候选检测到检索节点重复时结束；真实任务不永久禁用访问过的边。
- 只在模型预测完整到达的候选中按观察边成本选最小者；没有完整候选则 `no_plan`，实际发出 STOP。
- 执行首条边，再重新规划。真实执行前检查边 ID、源节点和合法出边；不会让 oracle follower 修补非法动作。
- 真实图连续性审计在规划返回后独立进行，审计结果不反馈主 GCML 的选择。

## 5. 对照与可解释范围

| 名称 | 作用 |
| --- | --- |
| Dijkstra | 同经验图的显式最短路径规划参考 |
| GCML learned G | 新学习机制、G 可用性、多步想象的整体效果 |
| GCML graph affordance | 使用经验图可用性，隔离 G 对候选质量的影响 |
| GCML greedy | 同一个 GCML checkpoint 的当前合法出边 W 贪心读出，隔离想象收益 |

四者共享起点/目标、同一经验图、局部控制器、500 次环境动作预算。每任务恢复相同快照，不在线修改 Q/V/W/G，不提交任务记忆。

首轮只检验单场景、真值关联与局部控制条件下的学习规划。未使用 RGB-D 训练模型，不构成视觉导航或跨场景泛化结果。图辅助 GCML 的结果不能用于声称 G 已学会。原 CML 结果仍是历史结果；由于这次任务变化，不能直接拿旧五任务汇总与本轮汇总当公平消融。

## 6. 运行与结果

本轮运行目录：[20261023T155112Z_986f4f6b](/home/eai/Navigation/CMNav/outputs/gcml_navigation/20261023T155112Z_986f4f6b)。已完成 100 轮训练和 4×5 次仿真评测；训练约 485 秒，训练与评测共约 560 秒。运行期间包源码指纹未发生变化。

| 方法 | 成功数 | 平均 SPL | 平均环境动作数 |
| --- | ---: | ---: | ---: |
| Dijkstra | 5/5 | 0.6463 | 99.2 |
| GCML learned G | 0/5 | 0 | 4.0 |
| GCML graph affordance | 0/5 | 0 | 4.0 |
| GCML greedy | 1/5 | 0.1542 | 317.6 |

两个想象版本全部在首次规划返回 `no_plan`；少量环境动作只用于初始图节点连接与 STOP，未实际执行规划图边。不能把较少步数解释为更高效率。Greedy 在任务 28855 成功，与 Dijkstra 均为 66 次环境动作；另外三条耗尽 500 步，一条走入无出边节点后停止。

完整结果与图：[全部五任务报告](/home/eai/Navigation/CMNav/outputs/gcml_navigation/20261023T155112Z_986f4f6b/analysis/report.md)；独立诊断：[机制分析](/home/eai/Navigation/CMNav/outputs/gcml_navigation/20261023T155112Z_986f4f6b/mechanism_analysis/report.md)。

### 6.1 已经能判断什么

1. **地图覆盖和当前控制链路已足够支持这五个任务。** Dijkstra 五条都成功，实际图边数分别为 25、25、54、53、44。
2. **局部转移拟合很充分，但不能据此判断整个 GCML 已训练好。** 最终全边 Q/V MSE=9.29×10⁻¹⁴；一步正确后继方向的 W 合法出边 top-1=98.99%，该指标不是远目标选路准确率。
3. **G 的漏检会直接切断路线。** 318 个有出边源状态上 precision=99.05%，recall=84.44%：495 个正标签中遗漏 77 个，有 4 个假阳性。学得 G 的 320 个候选中，216 个因可用动作集合为空结束，81 个遇到检索节点回环，23 个达到想象深度上限。另有 24 个候选经独立审计包含不连续动作。
4. **汇点监督是另一个问题。** 13 个未作为训练源出现的无出边节点产生 496 个假阳性，因此全部节点合并 precision 只有 45.53%；不能把这一数字直接当作已监督节点上的识别水平。
5. **G 不是唯一限制。** 图辅助版本的 320 个候选全部连续合法，但没有一个到达目标；216 个因回环终止、104 个走入无出边节点。其五任务最大合法候选长度为 14、28、11、10、14。H=96 的配置上限并未解决提前失败和有限候选覆盖的问题。
6. **不是一开始就没有采到正确首边。** 前四任务的 64 个候选全部包含最短路正确首边，第五任务有 43/64；问题出现在后续多步。正确首边不等于完整路线。

进一步逐步重建图辅助版本全部 320 个候选、2085 次想象转移，核对每步 `Q_start + ΣV`、可用边、所选边源节点与最近 Q：均与既有图一致。最大预测状态到正确 Q 的距离约 7.47×10⁻⁵，远低于 0.1 阈值；没有关联拒绝或深度耗尽。当前证据将该版本的失败定位在候选选择和延伸上。

具体例子：任务 28855 的第 0 条图辅助候选在节点 117 处分叉。正确边 149→118 的归一化 utility=0.126597，噪声=-0.145191；错误边 480→324 的 utility=-0.005422，噪声=0.057670。加噪后后者胜出，随后到达无出边节点 325，候选结束。该任务的确定性 greedy 实际成功；这说明本轮至少存在“读出已有可行选择，但带噪候选未保留完整路线”的具体案例。此例不意味着只需取消噪声就能解决其他任务。

本轮保持既定参数，没有看到结果后降低噪声、增大候选数或加入其他方法再覆盖报告。下一轮应分别处理 G 监督/校准与候选延伸机制；分阶段目标、保留确定性候选、避免候选内立即回头等可作为独立变化讨论。本轮证据不能证明 GCML 原理无效，也尚不能声称 GCML 导航已有效。

### 6.2 验证范围

已实际验证：覆盖清单读取与官方 episode 身份；小图训练、规划、序列化；合法负分和全掩码退出；更新后到达判定；本场景完整训练与四种方法全部仿真；独立候选图审计与运行日志一致；源码指纹一致；五图生成与样例显示。未运行整个历史 pytest 测试集。

复现命令：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.env/bin/python -u -m cmnav diagnose-gcml-navigation \
  --config configs/mp3d_gcml.yaml \
  --plan data/navigation_plans/196ef31279f361ce1046978db4cb1fad5d4328ec1a3fadf79c00daf2cc619ecb.json \
  --supported-tasks data/supported_navigation_tasks/c8b71643ad436c304e6d60031745f31134e4756f94425620faae79caa34f7e8a.json \
  --graph-run outputs/oracle_graph_navigation/20261023T122804Z_ebd13b56 \
  --reference-run outputs/pointnav_prototype/20261022T150924Z_aa0457fe
```

运行环境为本工作树 `/home/eai/Navigation/CMNav/.env`；Habitat 使用配置中的 GPU 1，模型训练与规划在 CPU。
