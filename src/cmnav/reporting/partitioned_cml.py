"""Audit regional execution, interfaces and paired planner comparisons."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.graph_benchmarks import regional_shortcut_trap
from cmnav.analysis.inverse_geometry import compare_restricted_inverse
from cmnav.data.graph_partitions import audit_portal_interface
from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.evaluation.partitioned_cml import choose_portal_attachments
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.planning.graph_routes import dijkstra_route
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint
from cmnav.runtime.source_snapshot import archive_package_sources


def boundary_compositions(graph, interface):
    owner = interface["owner"]
    incoming, outgoing = defaultdict(set), defaultdict(set)
    for source, target in graph.edges:
        if owner[source] != owner[target]:
            outgoing[owner[source]].add(source)
            incoming[owner[target]].add(target)
    distances = interface["local_distances"]
    invalid = [(region, a, b) for region in range(len(interface["regions"]))
               for a in sorted(incoming[region]) for b in sorted(outgoing[region]) if distances[a][b] < 0]
    return {"entry_exit_pairs": sum(len(incoming[r])*len(outgoing[r]) for r in range(len(interface["regions"]))),
            "incompatible_entry_exit_pairs": len(invalid), "examples": invalid[:10]}


def _hash_state(state):
    digest = hashlib.sha256()
    for name in ("Q", "V", "W", "G"):
        digest.update(name.encode())
        digest.update(np.asarray(state[name], dtype=np.float32).tobytes())
    return digest.hexdigest()


def _check_choice(log, expected_actions, expected_scores=None):
    if log["eligible_actions"] != expected_actions or len(log["scores"]) != len(expected_actions):
        raise ValueError("CML action vocabulary/eligibility differs from its declared interface")
    if not expected_actions or log["action"] != expected_actions[int(np.argmax(log["scores"]))]:
        raise ValueError("CML did not select the maximum logged score")
    if expected_scores is not None and not np.allclose(log["scores"], expected_scores, rtol=5e-4, atol=5e-5):
        raise ValueError("Logged CML scores differ from the saved model and query reference")


def audit_partitioned_record(record, graph, interface, condition, protocol, models):
    audit = audit_graph_actions(record["actions"], record["start"], record["goal"], graph.edges, [1.]*len(graph.edges))
    if (audit != record["audit"] or not audit["continuous_valid"] or audit["graph_arrived"] != record["success"]
            or audit["valid_prefix_nodes"] != record["nodes"] or len(record["actions"]) != record["graph_steps"]):
        raise ValueError("Regional execution route/arrival differs from graph audit")
    if record["config"]["reference"] != condition["reference"]:
        raise ValueError("Query reference differs from condition")
    if record["graph_steps"] > record["config"]["max_graph_steps"] or record["counts"]["model_decisions"] > record["config"]["max_model_decisions"]:
        raise ValueError("Task exceeded its declared budget")
    owner = interface["owner"] if interface else [0]*graph.n_states
    if interface is not None and record["attachments"] is not None:
        expected_attachment = choose_portal_attachments(interface,record["start"],record["goal"],
            record["config"].get("attachment_mode","nearest"))
        if expected_attachment is None or any(record["attachments"][key]!=expected_attachment[key]
                for key in ("entry","exit","selection")):
            raise ValueError("Saved directed attachment selection differs from the declared policy")
        if record["counts"].get("attachment_search_expansions",0)!=expected_attachment["reachability_search_expansions"]:
            raise ValueError("Attachment search work differs from recomputation")
    low_decisions, low_score_queries, low_macs, low_actions = 0, 0, 0, []
    for query in record["queries"]:
        region, controller = query["region"], query["controller"]
        node = query["start"]
        if region is not None and (owner[node] != region or owner[query["goal"]] != region):
            raise ValueError("A regional query has an endpoint outside its region")
        model = models["local"][region] if controller == "regional" else models["global"]
        mapping = ({n: i for i, n in enumerate(interface["regions"][region]["nodes"])} if controller == "regional" else None)
        action_map = ({a: i for i, a in enumerate(interface["regions"][region]["global_actions"])} if controller == "regional" else None)
        for i, log in enumerate(query["decision_log"]):
            if log["state"] != node:
                raise ValueError("CML query state does not follow actual execution")
            allowed = [a for a in graph.outgoing()[node] if region is None or owner[graph.edges[a][1]] == region]
            anchor = query["start"] if condition["reference"] == "initial" else node
            s, g = (mapping[anchor], mapping[query["goal"]]) if mapping is not None else (anchor, query["goal"])
            ids = [action_map[a] for a in allowed] if action_map is not None else allowed
            delta = (model["Q"][:, g] - model["Q"][:, s]).astype(np.float64)
            scores = model["W"][ids].astype(np.float64) @ delta
            _check_choice(log, allowed, scores)
            if i < len(query["actions"]):
                if query["actions"][i] != log["action"]:
                    raise ValueError("Executed action differs from selected local action")
                node = graph.edges[log["action"]][1]
            elif i != len(query["actions"]) or query["status"] != "execution_budget_exhausted":
                raise ValueError("Unexecuted CML decisions lack a declared budget failure")
        if query.get("end", query["start"]) != node:
            raise ValueError("Local completion receipt has an incorrect state")
        decisions = len(query["decision_log"])
        score_queries = int(decisions > 0) if condition["reference"] == "initial" else decisions
        low_decisions += decisions
        low_score_queries += score_queries
        low_macs += score_queries * model["Q"].shape[0] * model["W"].shape[0] if model is not None else 0
        low_actions.extend(query["actions"])
    if interface is not None:
        bridge_ids = {r["bridge_action"] for r in interface["macros"] if r["kind"] == "bridge"}
        if low_actions != [a for a in record["actions"] if a not in bridge_ids]:
            raise ValueError("Actual regional movement includes an unaccounted local action")
        if sum(a in bridge_ids for a in record["actions"]) != record["counts"]["bridge_steps"]:
            raise ValueError("Bridge execution count differs from the interface")
    elif record["high_method"] == "flat_cml" and low_actions != record["actions"]:
        raise ValueError("Flat CML movement differs from its action decisions")
    for log in record["high_decisions"]:
        allowed = [a for a, (s, _) in enumerate(interface["edges"]) if s == log["source"]]
        anchor = (interface["port_nodes"].index(record["attachments"]["entry"])
                  if condition["reference"] == "initial" else log["source"])
        goal = interface["port_nodes"].index(record["attachments"]["exit"])
        model = models["high"]
        scores = model["W"][allowed].astype(np.float64) @ (model["Q"][:, goal]-model["Q"][:, anchor]).astype(np.float64)
        _check_choice(log, allowed, scores)
    high_decisions = len(record["high_decisions"])
    high_score_queries = int(high_decisions > 0) if condition["reference"] == "initial" else high_decisions
    high_macs = high_score_queries * protocol["high_dimension"] * (len(interface["edges"]) if interface else 0)
    imagined, gcml_macs, gates, vectors, candidate_counts = 0, 0, 0, 0, Counter()
    high_plan = record["high_plan"]
    if high_plan and "planning" in high_plan:
        plan = high_plan["planning"]
        edges = interface["edges"] if interface else graph.edges
        costs = [r["cost"] for r in interface["macros"]] if interface else [1.]*len(edges)
        start = interface["port_nodes"].index(record["attachments"]["entry"]) if interface else record["start"]
        goal = interface["port_nodes"].index(record["attachments"]["exit"]) if interface else record["goal"]
        if (plan["planning"]["affordance_mode"] != "learned" or plan["planning"]["ground_truth_candidate_audit_used_for_selection"]
                or plan["planning"].get("utility_reference", "current") != condition["reference"]):
            raise ValueError("GCML information or reference changed")
        if len(plan["candidates"]) != len(high_plan["candidate_audits_not_used_for_selection"]):
            raise ValueError("GCML candidate audits are incomplete")
        for candidate, stored in zip(plan["candidates"], high_plan["candidate_audits_not_used_for_selection"]):
            checked = audit_graph_actions(candidate["actions"], start, goal, edges, costs)
            if checked != stored or len(candidate["steps"]) != len(candidate["actions"]):
                raise ValueError("GCML saved candidate/audit mismatch")
            if not np.isclose(candidate["cost"], sum(costs[a] for a in candidate["actions"])):
                raise ValueError("GCML candidate cost differs from declared macro costs")
            candidate_counts["candidates"] += 1
            candidate_counts["valid_candidates"] += int(checked["continuous_valid"])
            candidate_counts["arriving_candidates"] += int(checked["graph_arrived"])
            candidate_counts["false_predicted_arrivals"] += int(candidate["predicted_arrived"] and not checked["graph_arrived"])
        completed = [c for c in plan["candidates"] if c["predicted_arrived"] and c["actions"]]
        selected = min(completed, key=lambda c: (c["cost"], c["id"]))["id"] if completed else None
        if selected != plan["selected_candidate_id"]:
            raise ValueError("GCML selection used a different candidate rule")
        imagined = sum(len(c["actions"]) for c in plan["candidates"])
        if imagined != plan["model_transitions"]:
            raise ValueError("GCML imagination work differs from candidate records")
        gates = (sum(len(c["actions"]) + int(c["termination"] == "empty_affordance") for c in plan["candidates"])
                 if plan["candidate_edges"] and start != goal else 0)
        vectors = len(plan["candidates"]) if condition["reference"] == "initial" and gates else gates
        dimension = protocol["high_dimension"] if interface else protocol["dimension"]
        gcml_macs = (gates+vectors)*dimension*len(edges)
    elif high_plan and record["high_method"] == "dijkstra":
        a, b = [interface["port_nodes"].index(record["attachments"][key]) for key in ("entry", "exit")]
        expected = dijkstra_route(len(interface["port_nodes"]), interface["edges"], [r["cost"] for r in interface["macros"]], a, b)
        if high_plan != expected or high_plan["expansions"] != record["counts"]["graph_expansions"]:
            raise ValueError("Explicit high-graph reference differs from recomputation")
    expected = {"low_score_queries": low_score_queries, "high_score_queries": high_score_queries,
                "imagined_transitions": imagined, "model_decisions": low_decisions+high_decisions+imagined,
                "dense_readout_macs": low_macs+high_macs+gcml_macs,
                "gcml_gate_vectors": gates, "gcml_score_vectors": vectors}
    if any(record["counts"].get(k, 0) != value for k, value in expected.items()):
        raise ValueError("Regional computation accounting differs from execution logs")
    return candidate_counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    inputs, matrix_cache, states = {}, {}, {}
    def read(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha256_file(path)
        return json.loads(path.read_text())
    manifest, protocol = read(args.run / "manifest.json"), read(args.run / "protocol.json")
    if manifest["status"] != "completed":
        raise ValueError("Regional study must be completed before reporting")
    for path, digest in {**manifest.get("frozen_input_hashes",{}),**manifest.get("reused_input_hashes", {})}.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("A reused source input changed")
        inputs[str(Path(path).resolve())] = digest
    output = args.output or Path("outputs/partitioned_cml_reports") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(output / "source")
    def matrices(path, parameters):
        path = Path(path).resolve()
        key = str(path), parameters
        if key in matrix_cache:
            return matrix_cache[key]
        if str(path) not in states:
            inputs[str(path)] = sha256_file(path)
            states[str(path)] = load_checkpoint(path)
        state = states[str(path)]
        result = {name: np.asarray(state[name], dtype=np.float32) for name in ("Q", "V", "W", "G")}
        if parameters == "WVG":
            incidence = np.zeros((state["n_states"], len(state["edges"])))
            for a, (s, t) in enumerate(state["edges"]):
                incidence[s, a], incidence[t, a] = -1., 1.
            result["W"] = np.linalg.pinv(result["Q"].astype(np.float64) @ incidence, rcond=1e-10).astype(np.float32)
        matrix_cache[key] = result
        return result
    graphs, interfaces, structures, tasks = {}, {}, [], {}
    for row in manifest["graphs"]:
        directory = Path(row["directory"])
        data = read(directory / "graph.json")
        if sha256_file(directory/"graph.json") != row["graph_sha256"] or sha256_file(directory/"tasks.json") != row["tasks_sha256"]:
            raise ValueError("Graph/cohort input changed")
        graph = BenchmarkGraph(data["n_states"], tuple(map(tuple, data["edges"])), data["family"], data["metadata"])
        graphs[row["graph_index"]] = graph
        tasks[row["graph_index"]] = set(map(tuple, read(directory / "tasks.json")["tasks"]))
        for spec in protocol["partitions"]:
            if spec["method"] == "room_reference" and "regions_for_audit_only" not in graph.metadata:
                continue
            interface = read(directory / spec["name"] / "interface.json")
            partition = read(directory / spec["name"] / "partition.json")
            audit = audit_portal_interface(graph, interface)
            stored = read(directory / spec["name"] / "interface_audit.json")
            if audit != stored or audit["portal_spurious_pairs"] or audit["portal_lost_pairs"]:
                raise ValueError("Portal interface does not preserve graph reachability")
            interfaces[row["graph_index"], spec["name"]] = interface
            structures.append({"graph_index": row["graph_index"], "family": graph.family, "partition": spec["name"],
                "stats": interface["stats"], "partition_seconds": partition["construction_seconds"],
                "audit": audit, "boundary_compositions": boundary_compositions(graph, interface)})
    expected_blocks = len(interfaces)*len(protocol["seeds"])*len(protocol["conditions"])
    if len(manifest["blocks"]) != expected_blocks or len(manifest["flat_blocks"]) != len(graphs)*len(protocol["seeds"])*len(protocol["conditions"]):
        raise ValueError("Missing regional or flat condition blocks")
    results, rows, checked = {}, [], Counter()
    for block in [*manifest["flat_blocks"], *manifest["blocks"]]:
        index, seed, condition = block["graph_index"], block["seed"], block["condition"]
        low_mode = condition.get("low_parameters", condition["parameters"])
        high_mode = condition.get("high_parameters", condition["parameters"])
        graph, partition = graphs[index], block.get("partition", "flat")
        graph_dir = Path(next(r["directory"] for r in manifest["graphs"] if r["graph_index"] == index))
        global_path = graph_dir / f"seed_{seed}" / "global_model.pt"
        models = {"global": matrices(global_path, low_mode), "local": [], "high": None}
        global_state = states[str(global_path.resolve())]
        if global_state["n_states"] != graph.n_states or tuple(map(tuple, global_state["edges"])) != graph.edges:
            raise ValueError("Saved global vocabulary differs from graph")
        interface = interfaces.get((index, partition))
        if interface is not None:
            bank = Path(block["directory"])
            for path, digest in block["model_file_hashes"].items():
                if sha256_file(Path(path)) != digest:
                    raise ValueError("Frozen regional/high checkpoint changed")
            if sha256_file(bank.parent/"interface.json") != block["interface_sha256"]:
                raise ValueError("Block used a different portal interface")
            for region, record in enumerate(interface["regions"]):
                models["local"].append(matrices(bank/f"region_{region:03d}.pt", low_mode) if record["edges"] else None)
                if record["edges"]:
                    saved = states[str((bank/f"region_{region:03d}.pt").resolve())]
                    if saved["n_states"] != len(record["nodes"]) or saved["edges"] != record["edges"]:
                        raise ValueError("Saved local vocabulary differs from regional interface")
            if interface["edges"]:
                models["high"] = matrices(bank/"high_model.pt", high_mode)
                saved = states[str((bank/"high_model.pt").resolve())]
                if saved["n_states"] != len(interface["port_nodes"]) or saved["edges"] != interface["edges"]:
                    raise ValueError("Saved high vocabulary differs from portal interface")
            if low_mode == "raw" or high_mode == "raw":
                paths = [global_path, bank/"high_model.pt" if interface["edges"] else None,
                         *[bank/f"region_{r:03d}.pt" if x["edges"] else None for r, x in enumerate(interface["regions"])]]
                identities = [_hash_state(states[str(p.resolve())]) if p is not None else None for p in paths]
                modes = [low_mode, high_mode, *[low_mode]*len(models["local"])]
                if any(mode == "raw" and a != b for mode, a, b in zip(modes, identities, block["effective_parameter_hashes"])):
                    raise ValueError("Effective raw model identities differ from saved weights")
        for method in block["methods"]:
            path = Path(method["file"])
            if sha256_file(path) != method["sha256"]:
                raise ValueError("Execution file fingerprint changed")
            inputs[str(path.resolve())] = method["sha256"]
            cohort, counts, statuses, candidates = {}, Counter(), Counter(), Counter()
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    pair = record["start"], record["goal"]
                    if pair in cohort or pair not in tasks[index]:
                        raise ValueError("Repeated/unexpected task in regional condition")
                    candidates.update(audit_partitioned_record(record, graph, interface, condition, protocol, models))
                    cohort[pair] = {k: record[k] for k in ("success", "status", "graph_steps", "counts", "elapsed_seconds", "failure_stage")}
                    counts.update(record["counts"])
                    counts["tasks"] += 1; counts["successes"] += int(record["success"])
                    if record["success"]:
                        counts["successful_graph_steps"] += record["graph_steps"]
                    statuses[record["status"]] += 1
            if set(cohort) != tasks[index] or dict(counts) != method["counts"] or dict(statuses) != method["statuses"]:
                raise ValueError("Regional summary does not match raw records")
            key = index, seed, partition, condition["name"], method["controller"], method["high_method"]
            if key in results:
                raise ValueError("Duplicate regional condition identity")
            results[key] = cohort
            checked["tasks"] += len(cohort); checked.update(candidates)
            rows.append({"graph_index": index, "family": graph.family, "seed": seed, "partition": partition,
                "condition": condition["name"], "controller": method["controller"], "high_method": method["high_method"],
                "counts": dict(counts), "statuses": dict(statuses), "candidate_counts": dict(candidates),
                "elapsed_seconds": method["elapsed_seconds"], "stats": block.get("stats")})
    paired = []
    for key, cohort in results.items():
        index, seed, partition, condition, controller, high = key
        if controller != "regional":
            continue
        baseline = results[index, seed, partition, condition, "global", high]
        count = Counter(tasks=len(cohort), wins=0, losses=0, joint_successes=0,
                        regional_macs=0, global_macs=0, regional_steps=0, global_steps=0,
                        regional_seconds=0., global_seconds=0.)
        for pair, record in cohort.items():
            before = baseline[pair]
            count["wins"] += int(record["success"] and not before["success"])
            count["losses"] += int(before["success"] and not record["success"])
            if record["success"] and before["success"]:
                count["joint_successes"] += 1
                count["regional_macs"] += record["counts"]["dense_readout_macs"]
                count["global_macs"] += before["counts"]["dense_readout_macs"]
                count["regional_steps"] += record["graph_steps"]
                count["global_steps"] += before["graph_steps"]
                count["regional_seconds"] += record["elapsed_seconds"]
                count["global_seconds"] += before["elapsed_seconds"]
        paired.append({"graph_index": index, "family": graphs[index].family, "seed": seed,
                       "partition": partition, "condition": condition, "high_method": high, **dict(count)})
    summary = {"source": str(args.run.resolve()), "checked": dict(checked), "structures": structures,
               "rows": rows, "paired_regional_vs_global_low": paired}
    counterexample = compare_restricted_inverse(regional_shortcut_trap(3), range(5), 0, 4)
    for record in counterexample["tasks"].values():
        audit = audit_graph_actions(record["actions"], 0, 4, counterexample["restricted_edges"], [1.]*len(counterexample["restricted_edges"]))
        if not audit["continuous_valid"] or audit["graph_arrived"] != record["success"]:
            raise ValueError("Restricted-inverse counterexample failed independent route audit")
    for record in counterexample["unrestricted_global"].values():
        audit = audit_graph_actions(record["actions"], 0, 4, counterexample["graph"]["edges"], [1.]*len(counterexample["graph"]["edges"]))
        if not audit["continuous_valid"] or audit["graph_arrived"] != record["success"]:
            raise ValueError("Unrestricted reference failed independent route audit")
    summary["restriction_counterexample"] = counterexample
    atomic_write_json(output/"restriction_counterexample.json", counterexample)
    atomic_write_json(output/"summary.json", summary)
    with (output/"paired_local_models.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    _report(output, summary, protocol)
    _plots(output, summary, graphs, interfaces)
    if any(sha256_file(Path(p)) != digest for p, digest in inputs.items()):
        raise RuntimeError("An input changed during regional reporting")
    atomic_write_json(output/"input_hashes.json", inputs)
    atomic_write_json(output/"verification.json", {"status": "passed", **dict(checked),
        "cml_scores_recomputed_from_saved_weights": True, "directed_interface_and_witnesses_checked": True,
        "counts_routes_cohorts_and_argmax_checked": True,
        "exact_restriction_counterexample_routes": len(counterexample["tasks"])+len(counterexample["unrestricted_global"]),
        "scope": "saved pilot execution and model identity;not unseen-environment generalization"})
    print(f"Partitioned CML report: {(output/'report.md').resolve()}")
    return 0


def _report(output, summary, protocol):
    groups = defaultdict(Counter)
    for row in summary["rows"]:
        key = row["family"], row["partition"], row["condition"], row["controller"], row["high_method"]
        groups[key].update(row["counts"])
    lines = ["# 分区底层 CML 与高层规划探索", "", f"来源：{summary['source']}", "",
        "各区独立训练Q/V/W/G，跨区只交接明确状态身份。所有边界端点被保留，区内宏边具有有向见证路径；见证仅用于构图与审计，实际执行依赖低层CML。",
        "", "本实验是完整观察图诊断。构图使用区内可达性与最短见证代价，当前CML获得真实当前可用动作；GCML未来状态和门控由模型预测。房间标签只用于room_reference参照。原始训练与WVG校准条件分别报告。",
        "", "## 接口规模", "", "| 图族 | 分区 | 区域数 | 区域大小 | 边界状态 | 跨区动作 | 宏动作 | 不兼容入口出口对 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in summary["structures"]:
        s = row["stats"]
        lines.append(f"| {row['family']} | {row['partition']} | {s['regions']} | {s['region_sizes']} | {s['port_states']} | {s['bridge_actions']} | {s['macro_actions']} | {row['boundary_compositions']['incompatible_entry_exit_pairs']} |")
    lines += ["", "所有门户接口均通过全体起终点可达性检查和逐条见证检查。不兼容入口出口对表示在同一区域内，某个进入状态无法到达某个离开状态；完整门户图会保留这种方向限制，单纯区域节点可能掩盖它。",
              *(["", "![分区与边界状态](partition_maps.png)"] if any(r["family"] in {"four_rooms","mp3d_observed"} for r in summary["structures"]) else []),
              *(["", "## 平坦参照", "",
                 "| 图族 | 参数与参考 | CML | 无噪声GCML | 16候选GCML |", "| --- | --- | ---: | ---: | ---: |"]
                if protocol["flat_methods"] else ["", "本次冻结模型运行只做层间控制；平坦参照见来源主实验，不重复生成平坦推理记录。"])]
    def fraction(key):
        c = groups[key]
        return f"{c['successes']}/{c['tasks']}"
    families = list(dict.fromkeys(row["family"] for row in summary["rows"]))
    conditions = [r["name"] for r in protocol["conditions"]]
    for family in families:
        for condition in conditions:
            if not protocol["flat_methods"]:
                continue
            values = [fraction((family, "flat", condition, "global", m)) for m in protocol["flat_methods"]]
            lines.append(f"| {family} | {condition} | {' | '.join(values)} |")
    lines += ["", "## 独立区域模型的高层对照", "",
              "trained_current使用原始训练参数；WVG_current将读出校准后每步重查；WVG_initial额外固定每次子查询的起始参考。低层CML只直接使用Q/W和当前动作集合，V/G在高层GCML的想象中才直接影响后继与可用性。",
              "low_WVG_high_trained只校准低层，保留高层训练权重；low_trained_high_WVG只校准高层，保留低层训练权重。分层校准控制复用同一检查点和任务，不重新训练。",
              "", "| 图族 | 分区 | 参数与参考 | Dijkstra | 高层CML | 高层GCML无噪声 | 高层GCML16候选 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for family in families:
        partitions = list(dict.fromkeys(r["partition"] for r in summary["structures"] if r["family"] == family))
        for partition in partitions:
            for condition in conditions:
                values = [fraction((family, partition, condition, "regional", m)) for m in protocol["high_methods"]]
                lines.append(f"| {family} | {partition} | {condition} | {' | '.join(values)} |")
    lines += ["", "## 局部模型作用与计算成本", "",
              "完整配对计数见[paired_local_models.csv](paired_local_models.csv)。同一图、种子、分区、高层与任务下，比较全局模型限制在区域内部与独立区域模型。wins/losses是新增成功/新增失败；乘加与路径总量只在双方共同成功的任务上比较，避免失败早停造成虚假的计算节省。",
              "", "W/G乘加数只覆盖密集读出，不包括状态检索、数据搬运、Python控制或显式图搜索，因此不是总FLOPs或能耗。模型决策预算也不是严格FLOPs匹配。训练、校准及构图代价另列在summary.json。",
              "常驻神经参数表对应CML/GCML高层；Dijkstra本身不需要高层神经矩阵，但需要显式图存储。单节点且无内部动作的区域只保留身份交接，不分配局部CML权重。",
              "", "| 图族 | 分区 | 全局模型参数 | 区域模型合计 | 高层参数 | 区域加高层与全局比 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    seen = set()
    for row in summary["rows"]:
        identity = row["family"], row["partition"]
        if row["stats"] is None or identity in seen:
            continue
        seen.add(identity); s = row["stats"]
        lines.append(f"| {identity[0]} | {identity[1]} | {s['global_low_parameters']} | {s['regional_low_parameters']} | {s['high_parameters']} | {(s['regional_low_parameters']+s['high_parameters'])/s['global_low_parameters']:.3f} |")
    lines += ["", "## 独立复核与范围", "",
              f"已复核{summary['checked']['tasks']}条任务记录，逐步核对CML评分、动作选择、实际状态、跨区和区内动作、候选审计、计算计数与模型文件身份。",
              "", "同一任务在多个训练种子和条件下重复出现，分母不是独立场景数。MP3D协议复用同一保存重放列表，模型种子也影响每轮批次洗牌；并非仅改变初始化。谱分区没有使用坐标或房间标签；房间参照使用额外标签。所有局部模型与高层均常驻，因此只能从总参数数评价存储，不能用单个小模型冒充整个系统的显存占用。",
              "", "区域接口保留可达性不保证CML/GCML控制成功；最近单附件选择及局部CML路线也不保证全局最短。结果用于决定下一阶段的接口、分区与学习对照。"]
    counterexample = summary["restriction_counterexample"]
    lines += ["", "## 屏蔽全局动作与局部逆模型的区别", "",
              "另构造一个11节点解析反例：区域内是0—1—2—3—4直线，区外分别有三条两步捷径连接1到4、0到3。任务要求留在该区域，从0到4；状态编码和模型完全准确，没有训练误差。",
              "", "对同一批区内动作，保留全局逆模型的对应行，与重新对区内转移计算逆模型，并不相同。这是伪逆与动作集合裁剪一般不可交换的具体例子。",
              "", "| 模型与参考 | 路线 | 结果 |", "| --- | --- | --- |"]
    for name, record in counterexample["tasks"].items():
        lines.append(f"| {name} | {' → '.join(map(str, record['nodes']))} | {record['status']} |")
    for name, record in counterexample["unrestricted_global"].items():
        lines.append(f"| 全局允许区外动作/{name} | {' → '.join(map(str, record['nodes']))} | {record['status']} |")
    lines += ["", "固定参考时，全局评分在1→2上为−1/34、2→1上为+1/34，形成严格循环；局部重算后沿区域直线前进的分数均为1/2。它说明仅限制动作候选可能保留区外路径对评分的影响；局部模型或对约束条件化的评分需要反映真正允许的转移。",
              "", "允许区外动作时，全局模型正常到达；逐步重算的屏蔽全局模型在0与1之间循环，局部重算模型仍成功。该反例是基于本轮问题构造的机制诊断，不属于独立抽样验证集，也不代表所有分区都会出现这种失败。图、系数和六条轨迹保存在restriction_counterexample.json。"]
    (output/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def _plots(output, summary, graphs, interfaces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    available = [(i, g) for i, g in graphs.items() if "positions_for_audit_only" in g.metadata]
    if not available:
        return
    index, graph = available[0]
    choices = [(name, interface) for (i, name), interface in interfaces.items() if i == index]
    positions = np.asarray(graph.metadata["positions_for_audit_only"])
    fig, axes = plt.subplots(1, len(choices), figsize=(4.5*len(choices), 5.8), constrained_layout=True)
    for ax, (name, interface) in zip(np.atleast_1d(axes), choices):
        owner = np.asarray(interface["owner"])
        for source, target in sorted({tuple(sorted(e)) for e in graph.edges}):
            color = "#bb5757" if owner[source] != owner[target] else "#cbd1d5"
            ax.plot(positions[[source,target],0], -positions[[source,target],1], color=color, lw=1.6, zorder=1)
        marker = 115 if graph.n_states<=64 else 18
        ax.scatter(positions[:,0], -positions[:,1], c=owner, cmap="tab20", s=marker, edgecolors="none", zorder=2)
        ports = interface["port_nodes"]
        ax.scatter(positions[ports,0], -positions[ports,1], facecolors="none", edgecolors="#182c45", s=marker*1.7, lw=1, zorder=3)
        s = interface["stats"]
        ax.set_title(f"{name}\n{s['regions']} regions / {s['port_states']} portals / {s['macro_actions']} macro actions", fontsize=11)
        ax.set_aspect("equal"); ax.set_axis_off()
    fig.suptitle("Same observed graph: colors are regions, rings are portals, red lines cross regions", fontsize=12)
    fig.savefig(output/"partition_maps.png", dpi=180)
    plt.close(fig)
