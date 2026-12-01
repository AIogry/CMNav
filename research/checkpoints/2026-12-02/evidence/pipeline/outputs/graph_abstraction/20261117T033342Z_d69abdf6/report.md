# MP3D 状态合并与层次接口探索

范围：冻结的单场景观察图。状态ID和当前可用边已知；没有视觉定位或物理执行。结构审计使用全图，控制器探测额外尝试了所有区内门户对。

## 状态合并

把多个底层状态合成一个高层状态，如果丢掉入口身份，就可能把不存在的路线当成可行。下表对原图所有有序起终点检查这种错误。训练Q与初始Q都先单位归一化，再在相邻簇之间按Ward特征损失合并；重放上下文特征统计同一保存轨迹内的邻近状态，不跨reset。

| 提案 | 抽象状态数 | 同组但原图不可达对 | 错判可达对 |
| --- | ---: | ---: | ---: |
| bfs32 | 19 | 2770 | 40251 |
| spectral32 | 16 | 2314 | 35756 |
| spectral64 | 9 | 3852 | 39276 |
| spectral32_segments | 16 | 2314 | 35756 |
| strongly_connected | 151 | 0 | 0 |
| replay_context | 16 | 2210 | 32336 |
| initial_Q_7 | 19 | 2620 | 36460 |
| trained_Q_7 | 16 | 2432 | 37419 |
| initial_Q_17 | 16 | 2629 | 42498 |
| trained_Q_17 | 16 | 2176 | 35483 |

强连通合并保持有向可达性，但仍须在内部定位和到达具体目标；抽象状态相同不能作为任务完成条件。不同压缩程度的结果不能直接当作等容量性能比较。

![MP3D 分区和合并提案](abstraction_maps.png)

## 门户接口与附件选择

门户就是跨区边的具体端点。完整附件集合保留每个可能的起点出口和目标入口；单独选最近端点可能进入单向死路。下面的最短距离审计假定宏动作能正确展开，不是CML成功率。

| 分区 | 门户状态 | 宏动作 | 全附件距离不一致 | 最近附件不可达对 | 最近附件或区内绕路对 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bfs32 | 70 | 222 | 0 | 2041 | 22180 |
| spectral32 | 51 | 157 | 0 | 834 | 27306 |
| spectral64 | 27 | 75 | 0 | 801 | 29100 |
| spectral32_segments | 51 | 127 | 0 | 834 | 27306 |

reachable_nearest先检查候选门户之间是否存在有向宏路线，再按局部接入距离选一对。它增加显式图可达性搜索，记录了搜索展开数；没有把找到的路线交给神经高层。

## 自动生成多层结构

算法枚举配置给定的区域大小，以‘最大局部动作数＋高层动作数’作为一次上下层读出的成本代理。候选必须同时减少高层状态、动作数和这个代理值，否则保留平坦结构并停止。该代理假定各层潜在维度相同，并非实测总计算量。未使用53个任务的成败选择层次。

| 输入层 | 状态 | 动作 | 选中区域上限 | 上层状态 | 上层动作 | 代理值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 331 | 495 | 64 | 27 | 62 | 161 |
| 1 | 27 | 62 | 16 | 6 | 12 | 43 |

停止原因：no_candidate_improves_flat_proxy_and_compression。每层保留带原图代价的展开见证，并检查全附件可达性和距离。这里完成的是多层表示构造及审计，尚未训练和执行完整的三层CML/GCML控制栈。

![自动门户层次](automatic_hierarchy.png)

## 从底层执行形成接口

对每条图上可达的区内宏动作，实际调用冻结的区域CML。仅把成功完成的动作保留在经验接口中；代价取实际执行步数。失败动作删除后，Dijkstra可能绕开它，也可能发现宏图已断开。这里增加的离线探测必须计入方法输入和成本。所有见证只存作审计，后续任务仍调用底层CML执行。

| 分区 | 种子 | 底层条件 | 成功宏动作 | 丢失可达门户对 | 图接口 Dijkstra | 经验接口 Dijkstra |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| spectral32 | 7 | trained_current | 101/115 | 94 | 39/53 | 49/53 |
| spectral32 | 7 | local_inverse_current | 113/115 | 0 | 51/53 | 52/53 |
| spectral32 | 7 | local_inverse_initial | 107/115 | 0 | 33/53 | 52/53 |
| spectral32 | 17 | trained_current | 101/115 | 94 | 39/53 | 49/53 |
| spectral32 | 17 | local_inverse_current | 113/115 | 0 | 51/53 | 52/53 |
| spectral32 | 17 | local_inverse_initial | 107/115 | 0 | 33/53 | 52/53 |
| spectral64 | 7 | trained_current | 37/54 | 63 | 30/53 | 38/53 |
| spectral64 | 7 | local_inverse_current | 50/54 | 0 | 44/53 | 50/53 |
| spectral64 | 7 | local_inverse_initial | 46/54 | 42 | 30/53 | 42/53 |
| spectral64 | 17 | trained_current | 39/54 | 0 | 30/53 | 48/53 |
| spectral64 | 17 | local_inverse_current | 50/54 | 0 | 44/53 | 50/53 |
| spectral64 | 17 | local_inverse_initial | 46/54 | 42 | 30/53 | 42/53 |

local_inverse条件只重算底层W，保留Q；底层闭环控制不调用V/G，因而与同Q下校准WVG具有相同决策含义。此处没有给删边后的高层重新训练CML/GCML，Dijkstra作为单独的接口控制。

## 最近附件失败案例的修复探测

以下任务来自结构审计发现的失败对，最多取前12对，属于自适应机制诊断，不是独立测试集。

| 分区 | 种子 | 条件 | 最近附件 | 可达性筛选附件 |
| --- | ---: | --- | ---: | ---: |
| spectral32 | 7 | trained_current | 0/12 | 12/12 |
| spectral32 | 7 | local_inverse_current | 0/12 | 12/12 |
| spectral32 | 7 | local_inverse_initial | 0/12 | 12/12 |
| spectral32 | 17 | trained_current | 0/12 | 12/12 |
| spectral32 | 17 | local_inverse_current | 0/12 | 12/12 |
| spectral32 | 17 | local_inverse_initial | 0/12 | 12/12 |
| spectral64 | 7 | trained_current | 0/12 | 12/12 |
| spectral64 | 7 | local_inverse_current | 0/12 | 12/12 |
| spectral64 | 7 | local_inverse_initial | 0/12 | 12/12 |
| spectral64 | 17 | trained_current | 0/12 | 12/12 |
| spectral64 | 17 | local_inverse_current | 0/12 | 12/12 |
| spectral64 | 17 | local_inverse_initial | 0/12 | 12/12 |

## 来源与复核

来源模型运行：/home/eai/Navigation/CMNav/outputs/partitioned_cml/20261117T030703Z_c0f9452d。

两个训练种子使用相同保存重放记录，但种子也影响每轮批次洗牌，不是仅改变初始化。原始主实验协议中‘initialization only’这一文字不准确；实际训练次数、重放文件、检查点和代码快照均保留。

逐条宏动作、53任务对照和附件探测保存在jsonl.gz；summary.json、structural_audits.json和automatic_hierarchy.json保存完整数字、分组、代价及展开关系。主实验中的两层高层CML/GCML成绩见对应partitioned-cml报告。
