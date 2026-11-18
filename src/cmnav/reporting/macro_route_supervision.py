"""Independent weighted-distance, readout and rollout audits for explicit teacher controls."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.planning.graph_routes import dijkstra_routes
from cmnav.reporting.replay_goal_readout import _matrices, _check_task_records
from cmnav.reporting.verified_macro_training import matrix_hash, paired_outcomes
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_json


MODES = ("unchanged_300", "future_goal", "matched_teacher", "broad_teacher")


def _weighted_reference(interface):
    edges = [tuple(e) for e in interface["edges"]]
    costs = [r["cost"] for r in interface["macros"]]
    n = len(interface["port_nodes"])
    distances = np.full((n, n), np.inf)
    outgoing = defaultdict(list)
    for action, (start, _) in enumerate(edges):
        outgoing[start].append(action)
    for start in range(n):
        for goal, route in dijkstra_routes(n, edges, costs, start).items():
            distances[start, goal] = sum(costs[a] for a in route)
    optimal = {}
    for source, goal in zip(*np.where(np.isfinite(distances) & (distances > 0))):
        optimal[int(source), int(goal)] = {
            a for a in outgoing[source] if np.isclose(costs[a] + distances[edges[a][1],goal],
                distances[source,goal], rtol=0, atol=1e-9)}
    return outgoing, optimal


def _hash_withheld(pair, seed):
    raw = hashlib.sha256(f"{seed}:{pair[0]}:{pair[1]}".encode("ascii")).digest()[:8]
    return int.from_bytes(raw, "big") % 5 == 0


def _verify_samples(samples, achieved_rows, optimal, split_seed):
    withheld = {p for p in optimal if _hash_withheld(p, split_seed)}
    unreserved = set(optimal) - withheld
    pair_lists = {}
    for field in ("matched_rows", "broad_rows", "probe_rows"):
        pairs = []
        for source, action, _, goal, _ in samples[field]:
            pair = (source, goal)
            if pair not in optimal or action not in optimal[pair]:
                raise ValueError("A teacher label cannot begin any minimum-cost macro route")
            pairs.append(pair)
        pair_lists[field] = pairs
    if pair_lists["matched_rows"] != [(r[0],r[3]) for r in achieved_rows]:
        raise ValueError("Matched teacher changed the source/goal stream or sampling frequency")
    if set(pair_lists["matched_rows"]) & withheld:
        raise ValueError("A held-out macro query received matched supervision")
    if set(pair_lists["broad_rows"]) != unreserved or set(pair_lists["probe_rows"]) != withheld:
        raise ValueError("Expanded teacher train/test partitions differ from frozen hash split")
    for name in ("broad_rows", "probe_rows"):
        if len(pair_lists[name]) != len(set(pair_lists[name])):
            raise ValueError("All-pairs teacher repeated an ordered query")
        if any(row[1] != min(optimal[row[0], row[3]]) for row in samples[name]):
            raise ValueError("All-pairs teacher changed its declared tie-breaking rule")
    changed = 0
    for item, recorded in zip(samples["matched_rows"], achieved_rows):
        accepted = optimal[item[0], item[3]]
        teacher = recorded[1] if recorded[1] in accepted else min(accepted)
        if teacher != item[1]:
            raise ValueError("Matched teacher failed to retain a replay action on a tied shortest route")
        changed += int(teacher != recorded[1])
    if changed != samples["metadata"]["matched_labels_changed"]:
        raise ValueError("Teacher-relabel count differs from the actual training targets")
    if [sorted(optimal[p]) for p in pair_lists["probe_rows"]] != samples["probe_optimal_actions"]:
        raise ValueError("Stored held-out optimal-action sets differ from weighted graph distances")
    return {"matched": set(pair_lists["matched_rows"]), "broad": unreserved, "holdout": withheld}


def _audit_first_actions(seed, mode, model, outgoing, optimal, splits):
    q, w = model["Q"].astype(float), model["W"].astype(float)
    by_pair = {}
    for pair, accepted in optimal.items():
        source, goal = pair
        available = outgoing[source]
        scores = w[available] @ (q[:,goal]-q[:,source])
        by_pair[pair] = available[int(np.argmax(scores))] in accepted
    return [dict(seed=seed, mode=mode, split=label, pairs=len(pairs),
                 optimal_first_actions=sum(by_pair[p] for p in pairs))
            for label,pairs in [("all_reachable",set(optimal)), ("broad_training",splits["broad"]),
                ("heldout_macro_pairs",splits["holdout"]), ("matched_training",splits["matched"])]]


def _write_results(out, results, comparisons, route_probe):
    lines = ["# 已知宏图上的加权最短路监督", "",
        "每个模型从删边宏图第 300 轮高层参数出发。matched_teacher 仅替换相同起点及目标序列的首动作标签，"
        "broad_teacher 在更广的门户对上提供最短路标签。四组均采用此前冻结的低层控制器。",
        "", "|种子|任务组|规划器|原始权重|重放目标|匹配教师|扩展教师|",
        "|---:|---|---|---:|---:|---:|---:|"]
    keys = sorted({(r["seed"],r["cohort"],r["method"]) for r in results})
    for seed,cohort,method in keys:
        cells = [next(r for r in results if (r["seed"],r["cohort"],r["method"],r["mode"])==(seed,cohort,method,m)) for m in MODES]
        lines.append(f"|{seed}|{cohort}|{method}|" + "|".join(f"{r['successes']}/{r['tasks']}" for r in cells) + "|")
    lines += ["", "## 独立保留的宏查询首动作检验", "",
        "保留集按门户有序对的哈希筛选，约占全部有向可达门户对的五分之一，并从目标监督中排除。"
        "在实际可用出边中用 W 的最高分选择首动作，任何能接到等代价最短路线的首动作均计正确。"
        "每一对只计一次。每个宏状态及对应转移仍出现在已知图中。",
        "", "|种子|模型|全部可达对|保留门户对|", "|---:|---|---:|---:|"]
    for seed in sorted({r["seed"] for r in route_probe}):
        for mode in MODES:
            row = {r["split"]:r for r in route_probe if (r["seed"],r["mode"])==(seed,mode)}
            nums=[f"{row[s]['optimal_first_actions']}/{row[s]['pairs']}" for s in ("all_reachable","heldout_macro_pairs")]
            lines.append(f"|{seed}|{mode}|{'|'.join(nums)}|")
    lines += ["", "## 新细状态任务对应的首次高层查询", "",
        "逐项配对只保留双方实际调用高层 CML 的任务。已见表示首次入口与目标门户组成的有序对出现在"
        "扩展教师监督数据中。未见集合还可包含宏图中相互不可达的门户对。后续子目标可能发生变化。",
        "", "|种子|首次门户对|不同门户对数|任务数|匹配教师成功|扩展教师成功|扩展新增成功 / 失败|",
        "|---:|---|---:|---:|---:|---:|---|"]
    for r in comparisons:
        if (r["cohort"]=="heldout" and r["method"]=="cml" and r["left"]=="matched_teacher"
                and r["right"]=="broad_teacher" and r["subset"].startswith("first_broad_")):
            lines.append(f"|{r['seed']}|{r['subset']}|{r['unique_macro_pairs']}|{r['tasks']}|"
                         f"{r['left_successes']}|{r['right_successes']}|{r['wins']} / {r['losses']}|")
    lines += ["", "本对照用已验证宏图和显式最短路产生首动作监督。细任务队列来自同一场景，"
              "端点已在前面的比较中评测。损失监督、训练样本覆盖和训练批次预算分别记录在运行清单中。"
              "本次保留门户对的首步结果是模型泛化诊断，细状态成功数按实际底层路线到达计。"]
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def verify_teacher_run(out, manifest, parent, readout):
    """Verify teacher label split, weights, actual action traces and within-seed contrasts."""
    out = Path(out)
    teacher_cfg = load_json(out/"protocol.json")
    readout_cfg = load_json(Path(manifest["readout_run"])/"protocol.json")
    protocol = load_json(Path(parent["source_protocol_path"]))
    data = load_json(Path(parent["graph_path"]))
    graph = BenchmarkGraph(data["n_states"],tuple(map(tuple,data["edges"])),data["family"],data["metadata"])
    distances = shortest_step_distances(graph)
    cohort_data = load_json(Path(parent["tasks_path"]))["cohorts"]
    groups = {label:set(map(tuple,pairs)) for label,pairs in cohort_data.items()}
    seeds = sorted(map(int,parent["seeds"]))
    expected = {(seed,mode) for seed in seeds for mode in MODES[2:]}
    if (len(manifest["blocks"])!=len(expected) or
            {(b["seed"],b["mode"]) for b in manifest["blocks"]}!=expected):
        raise ValueError("Missing or duplicate teacher-condition blocks")
    results, comparisons, route_probe, n_labels = [], [], [], []
    checks = Counter()
    for seed in seeds:
        info = parent["seeds"][str(seed)]
        interface = load_json(Path(info["pruned_interface_path"]))
        edges,n = interface["edges"],len(interface["port_nodes"])
        outgoing,optimal = _weighted_reference(interface)
        base_block, = [b for b in parent["blocks"] if (b["seed"],b["epoch"],b["condition"])==(seed,readout_cfg["base_epoch"],"pruned_retrained")]
        base = _matrices(base_block["checkpoint_path"],edges,n,parent["output_hashes"][base_block["checkpoint_path"]])
        models = {"global": _matrices(info["global_path"],graph.edges,graph.n_states),
                  "local": [_matrices(path,region["edges"],len(region["nodes"])) if path else None
                            for path,region in zip(info["local_paths"],interface["regions"])]}
        examples = readout["examples"][str(seed)]
        if sha256_file(Path(examples["file"])) != examples["sha256"]:
            raise ValueError("Historical future-goal labels changed")
        achieved = load_json(Path(examples["file"]))["training"]
        teachers = [b for b in manifest["blocks"] if b["seed"]==seed]
        sample_paths = {(b["sample_file"],b["sample_sha256"]) for b in teachers}
        if len(sample_paths)!=1:
            raise ValueError("Teacher conditions have different supervision snapshots")
        path,digest = next(iter(sample_paths))
        if sha256_file(Path(path))!=digest:
            raise ValueError("Teacher examples changed")
        samples = load_json(Path(path))
        splits = _verify_samples(samples,achieved,optimal,readout_cfg["split_seed"])
        n_labels.append(dict(seed=seed, matched_examples=len(samples["matched_rows"]),
                             broad_examples=len(samples["broad_rows"]), matched_pairs=len(splits["matched"]),
                             broad_pairs=len(splits["broad"]), holdout_pairs=len(splits["holdout"])))
        previous = [b for b in readout["blocks"] if b["seed"]==seed and b["mode"] in MODES[:2]]
        outcomes = {}
        for block in previous+teachers:
            mode = block["mode"]
            high = _matrices(block["checkpoint_path"],edges,n,block["checkpoint_sha256"])
            if matrix_hash(high)!=block["parameter_hash"] or any(not np.array_equal(base[k],high[k])
                    for k in (("Q","V","G","W") if mode=="unchanged_300" else ("Q","V","G"))):
                raise ValueError("Updated readout has inconsistent checkpoint identity or frozen parameters")
            if mode in MODES[2:]:
                training = block["training"]
                if any(training[k]!=readout_cfg[k] for k in ("steps","batch_size","learning_rate")) or training["minibatch_seed"]!=readout_cfg["optimization_seed"]+seed:
                    raise ValueError("Teacher optimization budget differs from replay readout")
            models["high"] = high
            route_probe.extend(_audit_first_actions(seed, mode, high, outgoing, optimal, splits))
            if sorted(m["high_method"] for m in block["methods"])!=sorted(readout_cfg["methods"]):
                raise ValueError("Incomplete teacher evaluation planner set")
            for method in block["methods"]:
                records = _check_task_records(method,graph,interface,models,groups,distances,protocol,checks)
                for cohort,items in records.items():
                    key = (mode,method["high_method"],cohort)
                    if key in outcomes:
                        raise ValueError("Duplicated teacher task cohort")
                    outcomes[key]=items
                    results.append(dict(seed=seed, mode=mode, method=method["high_method"], cohort=cohort,
                                        tasks=len(items), successes=sum(r["success"] for r in items.values()),
                                        failure_statuses=dict(Counter(r["status"] for r in items.values() if not r["success"]))))
        contrasts = [(a,b) for i,a in enumerate(MODES) for b in MODES[i+1:]]
        for left,right in contrasts:
            for method in readout_cfg["methods"]:
                for cohort in groups:
                    before,after=(outcomes[m,method,cohort] for m in (left,right))
                    batches={"all":set(before)}
                    if method=="cml":
                        called={p for p in before if before[p]["high_called"] and after[p]["high_called"]}
                        if any(before[p]["high_pair"]!=after[p]["high_pair"] for p in called):
                            raise ValueError("Evaluation modes changed first portal query")
                        seen={p for p in called if before[p]["high_pair"] in splits["broad"]}
                        batches.update(high_called=called,first_broad_seen=seen,first_broad_unseen=called-seen)
                    for tag,keys in batches.items():
                        a,b = {k:before[k] for k in keys},{k:after[k] for k in keys}
                        comparisons.append(dict(seed=seed,left=left,right=right,method=method,cohort=cohort,subset=tag,
                            unique_macro_pairs=len({a[p]["high_pair"] for p in keys if a[p]["high_called"]}),
                            **paired_outcomes(a,b)))
    verification = {"status":"passed", **dict(checks), "teacher_checkpoints":len(expected),
                    "teacher_labels_checked":n_labels, "same_frozen_Q_V_G":True, "weighted_optimal_actions_checked":True}
    _write_results(out,results,comparisons,route_probe)
    atomic_write_json(out/"verification.json",verification)
    return {"results":results,"comparisons":comparisons,"route_probe":route_probe,"verification":verification,
            "labels":n_labels,"scope":teacher_cfg["scope"]}
