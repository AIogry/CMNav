"""Readable reports and static figures for observed-graph abstraction audits."""
from __future__ import annotations

import numpy as np


def verify_controller_records(output,summary,parent_protocol):
    """Re-read saved records and recompute scores, routes, counts and certificates."""
    from collections import Counter
    import gzip
    import json
    from pathlib import Path
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.data.graph_partitions import audit_portal_interface
    from cmnav.reporting.partitioned_cml import audit_partitioned_record
    from cmnav.runtime.gcml_artifacts import load_checkpoint
    data = summary["graph"]
    graph = BenchmarkGraph(data["n_states"],tuple(map(tuple,data["edges"])),data["family"],data["metadata"])
    source = Path(summary["source_run"])
    manifest = json.loads((source/"manifest.json").read_text())
    graph_dir = Path(manifest["graphs"][0]["directory"])
    tasks = set(map(tuple,json.loads((graph_dir/"tasks.json").read_text())["tasks"]))
    checked = Counter()
    cache = {}
    def matrices(path,calibrated=False):
        key = str(path),calibrated
        if key not in cache:
            state = load_checkpoint(path)
            result = {k:np.asarray(state[k],dtype=np.float32) for k in ("Q","V","W","G")}
            if calibrated:
                q = result["Q"].astype(float)
                delta = np.stack([q[:,t]-q[:,s] for s,t in state["edges"]],axis=1)
                result["W"] = np.linalg.pinv(delta,rcond=1e-10).astype(np.float32)
            cache[key] = result
        return cache[key]
    def records(path):
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            for line in stream: yield json.loads(line)
    for probe in summary["controller_probes"]:
        name,seed,condition = probe["partition"],probe["seed"],probe["condition"]
        prefix = f"{name}_{seed}_{condition['name']}"
        interface = json.loads((graph_dir/name/"interface.json").read_text())
        verified = json.loads((output/(prefix+"_verified_interface.json")).read_text())
        controls = {"graph_interface":interface,"controller_verified_interface":verified,
                    "pruned_symbolic_costs":json.loads((output/(prefix+"_pruned_symbolic_interface.json")).read_text()),
                    "measured_costs_only":json.loads((output/(prefix+"_measured_costs_interface.json")).read_text())}
        audit = audit_portal_interface(graph,verified)
        if audit["portal_spurious_pairs"]:
            raise ValueError("Controller-derived interface invented reachability")
        bank = graph_dir/name/f"seed_{seed}"
        models = {"global":matrices(graph_dir/f"seed_{seed}"/"global_model.pt"),"high":None,
            "local":[matrices(bank/f"region_{i:03d}.pt",condition["parameters"]!="raw") if r["edges"] else None
                     for i,r in enumerate(interface["regions"])]}
        counts,statuses,seen,successful = Counter(),Counter(),set(),{}
        for item in records(output/(prefix+"_macro_probes.jsonl.gz")):
            macro = interface["macros"][item["macro_action"]]; record = item["record"]
            if item["macro_action"] in seen or macro["kind"]!="local" or (record["start"],record["goal"])!=(macro["source_node"],macro["target_node"]):
                raise ValueError("Macro probe cohort/identity mismatch")
            seen.add(item["macro_action"])
            audit_partitioned_record(record,graph,interface,condition,parent_protocol,models)
            counts.update(record["counts"]);counts["attempted"]+=1;counts["arrived"]+=int(record["success"])
            statuses[record["status"]]+=1;checked["macro_probes"]+=1
            if record["success"]: successful[(record["start"],record["goal"])] = record["actions"]
        if seen!={r["action"] for r in interface["macros"] if r["kind"]=="local"} or dict(counts)!=probe["probe_counts"] or dict(statuses)!=probe["probe_statuses"]:
            raise ValueError("Macro probe counts do not match the report")
        stored = {(r["source_node"],r["target_node"]):r["witness_actions"] for r in verified["macros"] if r["kind"]=="local"}
        if stored!=successful:
            raise ValueError("Empirical interface was not formed by the successful controller probes")
        for suffix,expected,cohort in [("task_controls",probe["dijkstra_successes"],tasks),
                *[("attachment_traps",r["successes"],set(map(tuple,r["adaptive_diagnostic_pairs"])))
                  for r in summary["attachment_repair_probes"] if (r["partition"],r["seed"],r["condition"])==(name,seed,condition["name"])]]:
            successes,seen = Counter(),set()
            for item in records(output/(prefix+"_"+suffix+".jsonl.gz")):
                record,mode = item["record"],item["mode"]
                key = mode,record["start"],record["goal"]
                if key in seen or (record["start"],record["goal"]) not in cohort:
                    raise ValueError("Controller task cohort mismatch")
                seen.add(key)
                active = controls[mode] if suffix=="task_controls" else interface
                audit_partitioned_record(record,graph,active,condition,parent_protocol,models)
                successes[mode]+=int(record["success"]);checked[suffix]+=1
            if dict(successes)!=expected or len(seen)!=len(expected)*len(cohort):
                raise ValueError("Controller task summary differs from saved records")
    return {"status":"passed",**dict(checked),"saved_scores_routes_costs_counts_and_interface_certificates_checked":True}


def write_report(output, summary, groups, hierarchy):
    label = "MP3D" if summary["graph"]["family"]=="mp3d_observed" else summary["graph"]["family"]
    lines = [f"# {label} 状态合并与层次接口探索", "",
        "范围：冻结的单场景观察图。状态ID和当前可用边已知；没有视觉定位或物理执行。结构审计使用全图，控制器探测额外尝试了所有区内门户对。",
        "", "## 状态合并", "",
        "把多个底层状态合成一个高层状态，如果丢掉入口身份，就可能把不存在的路线当成可行。下表对原图所有有序起终点检查这种错误。训练Q与初始Q都先单位归一化，再在相邻簇之间按Ward特征损失合并；重放上下文特征统计同一保存轨迹内的邻近状态，不跨reset。",
        "", "| 提案 | 抽象状态数 | 同组但原图不可达对 | 错判可达对 |", "| --- | ---: | ---: | ---: |"]
    for row in summary["merge_audits"]:
        lines.append(f"| {row['name']} | {row['states']} | {row['within_group_unreachable_ordered_pairs']} | {row['spurious_reachability_pairs']} |")
    lines += ["", "强连通合并保持有向可达性，但仍须在内部定位和到达具体目标；抽象状态相同不能作为任务完成条件。不同压缩程度的结果不能直接当作等容量性能比较。",
        "", "![MP3D 分区和合并提案](abstraction_maps.png)", "", "## 门户接口与附件选择", "",
        "门户就是跨区边的具体端点。完整附件集合保留每个可能的起点出口和目标入口；单独选最近端点可能进入单向死路。下面的最短距离审计假定宏动作能正确展开，不是CML成功率。",
        "", "| 分区 | 门户状态 | 宏动作 | 全附件距离不一致 | 最近附件不可达对 | 最近附件或区内绕路对 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["structures"]:
        s,a = row["stats"],row["audit"]
        lines.append(f"| {row['partition']} | {s['port_states']} | {s['macro_actions']} | {a['all_attachments_shortest_distance_mismatches']} | {a['nearest_attachment_unreachable_pairs']} | {a['nearest_or_same_region_distance_longer_pairs']} |")
    lines += ["", "reachable_nearest先检查候选门户之间是否存在有向宏路线，再按局部接入距离选一对。它增加显式图可达性搜索，记录了搜索展开数；没有把找到的路线交给神经高层。",
        "", "## 自动生成多层结构", "",
        "算法枚举配置给定的区域大小，以‘最大局部动作数＋高层动作数’作为一次上下层读出的成本代理。候选必须同时减少高层状态、动作数和这个代理值，否则保留平坦结构并停止。该代理假定各层潜在维度相同，并非实测总计算量。未使用53个任务的成败选择层次。",
        "", "| 输入层 | 状态 | 动作 | 选中区域上限 | 上层状态 | 上层动作 | 代理值 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in hierarchy["levels"]:
        s = row["interface"]["stats"]
        lines.append(f"| {row['level']} | {row['input_states']} | {row['input_actions']} | {row['chosen_max_nodes']} | {s['port_states']} | {s['macro_actions']} | {row['proxy_action_rows']} |")
    lines += ["", f"停止原因：{hierarchy['stop']}。每层保留带原图代价的展开见证，并检查全附件可达性和距离。这里完成的是多层表示构造及审计，尚未训练和执行完整的三层CML/GCML控制栈。",
        "", "![自动门户层次](automatic_hierarchy.png)", "", "## 从底层执行形成接口", "",
        "对每条图上可达的区内宏动作，实际调用冻结的区域CML。仅把成功完成的动作保留在经验接口中；代价取实际执行步数。失败动作删除后，Dijkstra可能绕开它，也可能发现宏图已断开。这里增加的离线探测必须计入方法输入和成本。所有见证只存作审计，后续任务仍调用底层CML执行。",
        "", "| 分区 | 种子 | 底层条件 | 成功宏动作 | 丢失可达门户对 | 图接口 | 仅改代价 | 仅删失败边 | 删边并改代价 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["controller_probes"]:
        c,s,n = row["probe_counts"],row["dijkstra_successes"],row["tasks"]
        values = [f"{s[k]}/{n}" if k in s else "—" for k in ("graph_interface","measured_costs_only","pruned_symbolic_costs","controller_verified_interface")]
        lines.append(f"| {row['partition']} | {row['seed']} | {row['condition']['name']} | {c['arrived']}/{c['attempted']} | {row['lost_reachable_portal_pairs']} | {' | '.join(values)} |")
    lines += ["", "四个控制均使用Dijkstra和相同底层模型。仅改代价条件只更新成功宏动作的实际步数，失败边仍保留原图代价；仅删失败边条件保留原图见证代价。由此区分可执行性筛选与代价修正的作用。四组控制是在初次经验接口结果后补充的自适应归因实验。"]
    lines += ["", "local_inverse条件只重算底层W，保留Q；底层闭环控制不调用V/G，因而与同Q下校准WVG具有相同决策含义。此处没有给删边后的高层重新训练CML/GCML，Dijkstra作为单独的接口控制。",
        "", "## 最近附件失败案例的修复探测", "",
        "以下任务来自结构审计发现的失败对，最多取前12对，属于自适应机制诊断，不是独立测试集。",
        "", "| 分区 | 种子 | 条件 | 最近附件 | 可达性筛选附件 |", "| --- | ---: | --- | ---: | ---: |"]
    for row in summary["attachment_repair_probes"]:
        s,n = row["successes"],len(row["adaptive_diagnostic_pairs"])
        lines.append(f"| {row['partition']} | {row['seed']} | {row['condition']} | {s.get('nearest',0)}/{n} | {s.get('reachable_nearest',0)}/{n} |")
    lines += ["", "## 来源与复核", "", f"来源模型运行：{summary['source_run']}。",
        "", "两个训练种子使用相同保存重放记录，但种子也影响每轮批次洗牌，不是仅改变初始化。原始主实验协议中‘initialization only’这一文字不准确；实际训练次数、重放文件、检查点和代码快照均保留。",
        "", "逐条宏动作、53任务对照和附件探测保存在jsonl.gz；summary.json、structural_audits.json和automatic_hierarchy.json保存完整数字、分组、代价及展开关系。主实验中的两层高层CML/GCML成绩见对应partitioned-cml报告。"]
    (output/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    _plots(output,summary,groups,hierarchy)


def _plots(output,summary,groups,hierarchy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    graph = summary["graph"]
    positions = np.asarray(graph["metadata"]["positions_for_audit_only"])
    edges = graph["edges"]
    q_key = next((k for k in groups if k.startswith("trained_Q_")),None)
    choices = [("spectral32","Topology spectral"),(q_key,"Learned Q merging"),
               ("replay_context","Replay context merging"),("strongly_connected","Strong connectivity")]
    choices = [(key,title) for key,title in choices if key in groups]
    fig,axes = plt.subplots(1,len(choices),figsize=(4.4*len(choices),5.8),constrained_layout=True)
    for ax,(key,title) in zip(np.atleast_1d(axes),choices):
        owner = np.empty(graph["n_states"],dtype=int)
        for i,nodes in enumerate(groups[key]): owner[nodes] = i
        for s,t in edges:
            ax.plot(positions[[s,t],0],positions[[s,t],1],color="#df7272" if owner[s]!=owner[t] else "#c4ccd4",lw=.8,zorder=1)
        ax.scatter(positions[:,0],positions[:,1],c=owner%20,cmap="tab20",s=16,zorder=2)
        row = next(r for r in summary["merge_audits"] if r["name"]==key)
        ax.set_title(f"{title}\n{row['states']} groups; {row['spurious_reachability_pairs']:,} false reachable pairs",fontsize=10)
        ax.set_aspect("equal");ax.set_axis_off()
    label = ("MP3D "+graph["metadata"]["scene_id"] if "scene_id" in graph["metadata"] else graph["family"])
    fig.suptitle(label+": positions used only for display; group colors repeat beyond 20",fontsize=12)
    fig.savefig(output/"abstraction_maps.png",dpi=180);plt.close(fig)
    levels = hierarchy["levels"]
    fig,axes = plt.subplots(1,len(levels)+1,figsize=(4.5*(len(levels)+1),5.8),constrained_layout=True)
    current_edges,current_ids = edges,list(range(graph["n_states"]))
    for level,ax in enumerate(np.atleast_1d(axes)):
        pos = positions[current_ids]
        for s,t in current_edges:
            ax.plot(pos[[s,t],0],pos[[s,t],1],color="#7992a8",lw=1,zorder=1)
        ax.scatter(pos[:,0],pos[:,1],s=18 if level==0 else 50,c="#214e70",zorder=2)
        ax.set_title(f"Level {level}: {len(current_ids)} states / {len(current_edges)} actions",fontsize=11)
        ax.set_aspect("equal");ax.set_axis_off()
        if level<len(levels):
            interface = levels[level]["interface"]
            current_ids = [current_ids[p] for p in interface["port_nodes"]]
            current_edges = interface["edges"]
    fig.suptitle("Automatic portal hierarchy: abstract lines are macro links, not straight physical routes",fontsize=12)
    fig.savefig(output/"automatic_hierarchy.png",dpi=180);plt.close(fig)
