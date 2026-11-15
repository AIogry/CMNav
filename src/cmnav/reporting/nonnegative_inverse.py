"""Independent route and convex optimality-residual audits for inverse studies."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import uuid

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def _certificate(q, forward, incidence, start, goal, solve):
    flow = np.asarray(solve["flow"], dtype=np.float64)
    dual = np.asarray(solve["dual_state"], dtype=np.float64)
    delta = q[:, goal] - q[:, start]
    demand = np.zeros(q.shape[1])
    demand[start], demand[goal] = -1., 1.
    primal = float(np.linalg.norm(forward @ flow - delta) / max(1., np.linalg.norm(delta)))
    stationarity = float(np.linalg.norm(flow - np.maximum(forward.T @ dual, 0.)) / max(1., np.linalg.norm(flow)))
    gap = float(abs(flow @ flow - dual @ delta) / max(1., flow @ flow))
    conservation = float(np.linalg.norm(incidence @ flow - demand))
    if not np.isfinite(flow).all() or not np.isfinite(dual).all() or np.min(flow) < -1e-12:
        raise ValueError("Invalid nonnegative-flow certificate values")
    if solve["converged"] and max(primal, stationarity, gap, conservation) > 1e-6:
        raise ValueError("Claimed converged solve fails the independent 1e-6 certificate check")
    return {"relative_primal": primal, "relative_stationarity": stationarity,
            "relative_gap": gap, "graph_conservation_error": conservation}


def _observed_model_identity(directory, manifest, graph, q, forward, inputs, read):
    import torch
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash
    protocol = read(directory / "protocol.json")
    path = directory / "calibrated_model.pt"
    inputs[str(path.resolve())] = sha256_file(path)
    model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(path), device="cpu")
    raw_path = Path(manifest["inputs"]["checkpoint"])
    inputs[str(raw_path.resolve())] = sha256_file(raw_path)
    raw = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(raw_path), device="cpu")
    if parameter_hash(model) != manifest["calibrated_parameter_hash"]:
        raise ValueError("Saved calibrated parameters do not match their declared identity")
    if model.n_states != graph.n_states or model.edges != graph.edges or raw.edges != graph.edges:
        raise ValueError("Calibrated/source model vocabulary differs from graph")
    if not torch.equal(model.Q, raw.Q) or not torch.equal(model.W, raw.W):
        raise ValueError("Calibration unexpectedly changed Q or W")
    if not np.array_equal(model.Q.numpy().astype(np.float64), q):
        raise ValueError("Solver Q differs from the native model")
    if not np.array_equal(model.V.numpy(), forward.astype(np.float32)):
        raise ValueError("Native V differs from the declared calibrated forward matrix")
    labels = torch.zeros((len(graph.edges), graph.n_states), dtype=torch.float64)
    for action, (source, _) in enumerate(graph.edges):
        labels[action, source] = 1.
    expected_gate = (labels @ torch.linalg.pinv(model.Q.double(), rtol=protocol["rcond"])).float()
    if not torch.allclose(model.G, expected_gate, atol=1e-6, rtol=1e-5):
        raise ValueError("Saved G differs from the declared minimum-norm observed-label calibration")
    gate_scores = model.G.double() @ model.Q.double()
    if not torch.equal(gate_scores >= .5, labels.bool()):
        raise ValueError("The calibrated model still has incorrect prototype affordances")
    separation = min(float(np.min(np.linalg.norm(q[:, i+1:] - q[:, i, None], axis=0)))
                     for i in range(graph.n_states - 1))
    return model, {"calibrated_parameter_hash": parameter_hash(model),
                   "source_Q_W_unchanged": True, "solver_Q_native_V_correspondence": True,
                   "G_calibration_recomputed": True, "all_prototype_gates_correct": True,
                   "minimum_prototype_separation": separation,
                   "minimum_gate_threshold_margin": float(torch.min(torch.abs(gate_scores - .5)))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ideal", type=Path, required=True)
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--sampling", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.sampling and not args.observed:
        parser.error("--sampling requires its --observed source run")
    output = args.output or Path("outputs/nonnegative_inverse_reports") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(output / "source")
    inputs = {}
    def read(path):
        inputs[str(path.resolve())] = sha256_file(path)
        return json.loads(path.read_text())
    ideal = read(args.ideal / "manifest.json")
    protocol = read(args.ideal / "protocol.json")
    if ideal["status"] != "completed" or len(ideal["conditions"]) != len(protocol["graphs"]):
        raise ValueError("Ideal flow study is incomplete")
    totals = defaultdict(lambda: [0, 0])
    certificates = []
    graph_models = {}
    graph_solves = {}
    checked_routes = 0
    for row in ideal["conditions"]:
        directory = Path(row["directory"])
        data = read(directory / "graph.json")
        graph = BenchmarkGraph(data["n_states"], tuple(map(tuple, data["edges"])), data["family"], data["metadata"])
        incidence = graph.incidence()
        model_path = directory / "model.npz"
        inputs[str(model_path)] = sha256_file(model_path)
        matrices = np.load(model_path)
        q, forward, linear = matrices["Q"], matrices["V"], matrices["W"]
        if not np.allclose(forward, q @ incidence, rtol=1e-10, atol=1e-10):
            raise ValueError("Ideal forward model does not match observed state differences")
        graph_models[row["graph_index"]] = (graph, q, linear)
        solves = read(directory / "solves.json")["queries"]
        solved = {(s["start"], s["goal"]): s for s in solves}
        if len(solved) != len(solves):
            raise ValueError("Repeated solve identity")
        graph_solves[row["graph_index"]] = solved
        for solution in solves:
            certificates.append(_certificate(q, forward, incidence, solution["start"], solution["goal"], solution))
        expected = set(map(tuple, read(directory / "tasks.json")["tasks"]))
        outgoing = graph.outgoing()
        for method in row["methods"]:
            name = method["method"]
            records = read(directory / (name + ".json"))["tasks"]
            if {(r["start"], r["goal"]) for r in records} != expected or len(records) != len(expected):
                raise ValueError("The four policy cohorts are not paired")
            success = 0
            for task in records:
                audit = audit_graph_actions(task["actions"], task["start"], task["goal"], graph.edges, [1.] * len(graph.edges))
                if not audit["continuous_valid"] or audit["graph_arrived"] != task["success"] or audit["valid_prefix_nodes"] != task["nodes"]:
                    raise ValueError("Flow task route failed independent graph audit")
                state = task["start"]
                for action in task["actions"]:
                    anchor = task["start"] if name.endswith("initial") else state
                    scores = (np.asarray(solved[anchor, task["goal"]]["flow"]) if name.startswith("nonnegative")
                              else linear @ (q[:, task["goal"]] - q[:, anchor]))
                    if scores[action] < max(scores[a] for a in outgoing[state]) - 1e-8:
                        raise ValueError("Recorded policy action does not maximize its declared scores")
                    state = graph.edges[action][1]
                success += int(task["success"])
            if success != method["successes"] or len(records) != method["tasks"]:
                raise ValueError("Ideal success summary differs from raw records")
            totals[name][0] += success
            totals[name][1] += len(records)
            checked_routes += len(records)
    paired_control = None
    if 6 in graph_models and 0 in graph_models:
        base, q0, w0 = graph_models[0]
        changed, q1, w1 = graph_models[6]
        if changed.metadata.get("extra_directed_edges") == [[2, 0]]:
            if not np.array_equal(q0, q1):
                raise ValueError("Paired outgoing-edge control did not freeze the encoding")
            old_flow = np.asarray(graph_solves[0][0, 2]["flow"])
            new_flow = np.asarray(graph_solves[6][0, 2]["flow"])
            correspondence = [changed.edges.index(edge) for edge in base.edges]
            new_action = changed.edges.index((2, 0))
            paired_control = {"query": [0, 2], "added_edge": [2, 0],
                              "nonnegative_flow_on_added_edge": float(new_flow[new_action]),
                              "shared_flow_max_change": float(np.max(np.abs(old_flow - new_flow[correspondence]))),
                              "linear_coefficient_on_added_edge": float((w1 @ (q1[:, 2] - q1[:, 0]))[new_action])}
    observed = None
    observed_records, model_identity = [], None
    if args.observed:
        manifest = read(args.observed / "manifest.json")
        if manifest["status"] != "completed":
            raise ValueError("Observed flow study is incomplete")
        graph_data = read(args.observed / "graph.json")
        graph = BenchmarkGraph(graph_data["n_states"], tuple(map(tuple, graph_data["edges"])), graph_data["family"])
        model_path = args.observed / "solver_model.npz"
        inputs[str(model_path.resolve())] = sha256_file(model_path)
        matrices = np.load(model_path)
        q, forward = matrices["Q"], matrices["V"]
        if not np.allclose(forward, q @ graph.incidence(), rtol=1e-10, atol=1e-10):
            raise ValueError("Observed solver's forward model differs from its stated calibration")
        calibrated, model_identity = _observed_model_identity(args.observed, manifest, graph, q, forward, inputs, read)
        task_data = read(args.observed / "tasks.json")
        expected = set(map(tuple, task_data["historical"] + task_data["new_stratified"]))
        seen, rows = set(), []
        path = args.observed / "tasks.jsonl.gz"
        inputs[str(path.resolve())] = sha256_file(path)
        distances = shortest_step_distances(graph)
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                observed_records.append(record)
                task, solve, plan = record["task"], record["solver"], record["planning"]
                identity = task["start"], task["goal"]
                if identity in seen or identity not in expected:
                    raise ValueError("Observed flow cohort differs or repeats")
                seen.add(identity)
                certificates.append(_certificate(q, forward, graph.incidence(), *identity, solve))
                success = False
                if plan is not None:
                    if plan["planning"].get("utility_provider") != "external_fixed_vector" or plan["planning"].get("global_W_used") is not False:
                        raise ValueError("Native score provider was not the declared constrained inverse")
                    if not np.allclose(plan["planning"]["external_utility_values"], solve["flow"], atol=1e-7, rtol=1e-6):
                        raise ValueError("Native utilities differ from solver output")
                    selected = plan["selected_candidate_id"]
                    if selected is not None:
                        candidate = next(c for c in plan["candidates"] if c["id"] == selected)
                        audit = audit_graph_actions(candidate["actions"], *identity, graph.edges, [1.] * len(graph.edges))
                        success = audit["graph_arrived"]
                if success != task["success"]:
                    raise ValueError("Observed flow success does not match its selected route")
                rows.append({**task, "shortest_steps": int(distances[identity]),
                             "relative_primal_error": certificates[-1]["relative_primal"]})
        if seen != expected or sum(r["success"] for r in rows) != manifest["successes"]:
            raise ValueError("Observed flow summary disagrees")
        for key, digest in manifest["input_hashes"].items():
            source = Path(manifest["inputs"][key])
            if sha256_file(source) != digest:
                raise ValueError("Observed source input changed")
            inputs[str(source)] = digest
        observed = {"tasks": rows, "successes": sum(r["success"] for r in rows), "count": len(rows),
                    "median_iterations": float(np.median([r["iterations"] for r in rows])),
                    "max_iterations": max(r["iterations"] for r in rows),
                    "solver_seconds": sum(r["solver_seconds"] for r in rows),
                    "model_transitions": sum(r["model_transitions"] for r in rows),
                    "mean_success_steps": float(np.mean([r["steps"] for r in rows if r["success"]])),
                    "mean_shortest_steps": float(np.mean([r["shortest_steps"] for r in rows]))}
        checked_routes += len(rows)
    sampling = None
    if args.sampling:
        from cmnav.reporting.flow_sampling import audit_sampling
        sampling = audit_sampling(args.sampling, args.observed, graph, observed_records, calibrated, inputs)
    maximum_errors = {name: max(c[name] for c in certificates) for name in certificates[0]}
    summary = {"ideal_totals": dict(totals), "paired_outgoing_edge_control": paired_control,
               "observed": observed, "maximum_certificate_errors": maximum_errors,
               "audited_solves": len(certificates), "audited_routes": checked_routes,
               "observed_model_identity": model_identity, "sampling": sampling}
    atomic_write_json(output / "summary.json", summary)
    _write_report(output, args, summary)
    if any(sha256_file(Path(path)) != digest for path, digest in inputs.items()):
        raise RuntimeError("An input changed during flow reporting")
    atomic_write_json(output / "input_hashes.json", inputs)
    atomic_write_json(output / "verification.json", {"status": "passed", "routes": checked_routes,
                      "solves": len(certificates), "certificate_tolerance": 1e-6,
                      "observed_model_reloaded_and_calibration_checked": model_identity is not None,
                      "sampling_candidate_routes": sampling["audited_candidate_routes"] if sampling else 0,
                      "sampling_steps_and_indexed_noise": sampling["audited_steps"] if sampling else 0,
                      "scope": "numerical primal/KKT residuals and saved route/cohort audit; not an exact-arithmetic or novelty proof"})
    print(f"Nonnegative inverse report: {(output / 'report.md').resolve()}")
    return 0


def _write_report(output, args, summary):
    lines = ["# 非负逆模型与固定参考：机制对照", "",
             "这是在CML状态差查询上增加约束优化的研究原型。非负最小能量流与凸优化本身是已有方法；这里检验其与认知地图逆查询、有向可达性及参考一致性的联系，不声称发明流规划。",
             "", f"理想模型来源：{args.ideal.resolve()}", "", "## 理想模型四因素组合", "",
             "下表比较两个二值因素：是否约束动作系数非负，以及是否固定最初参考。每个图上任务完全配对；含开发反例和后续构造，不能当作全新的独立测试集。",
             "", "| 方法 | 成功 |", "| --- | ---: |"]
    lines += [f"| {name} | {v[0]}/{v[1]} |" for name, v in summary["ideal_totals"].items()]
    lines += ["", "仅非负约束仍保留双hub振荡，说明动作方向约束与查询参考一致性是不同问题。", "", "## 数学条件", "",
              "令观察图关联矩阵为B，状态码为Q，准确前向模型D=QB，目标位移为δ=Q(e_g-e_s)。新查询解：",
              "", r"\[\min_{f\ge0}\tfrac12\|f\|_2^2\quad\text{s.t.}\quad Df=\delta.\]", "",
              "当Q在im(B)上单射时，约束等价于Bf=e_g-e_s。若最优流含正循环，沿循环减去一个正量保持守恒并严格减小能量，产生矛盾。因此正流支持无环；从起点沿任一正流出边，内部节点由流守恒保证仍有正出边，有限步后必须到达目标。固定该流，路径不超过n−1步，但不保证最短路径。",
              "", "数值实现先用SVD等价白化约束，再最小化凸对偶目标。有限次迭代未收敛不能证明不可达；近似前向模型、低秩编码、错误门控和数值阈值都需要单独检验。",
              "", "普通电流流量的无向投影背景可参见[Madry的流优化论文](https://madry.mit.edu/docs/matching_flow.pdf)。本文的CML接法尚未完成系统新颖性核验。"]
    if summary["paired_outgoing_edge_control"]:
        row = summary["paired_outgoing_edge_control"]
        lines += ["", "## 目标出边配对干预", "",
                  "在0→2查询的双hub图中，仅增加2→0单向边，编码和抽样随机流保持相同。到达目标后即停止，因此该边不应改善真实到达路径。",
                  "", f"线性逆给新增边的系数为{row['linear_coefficient_on_added_edge']:.6g}；非负逆为{row['nonnegative_flow_on_added_edge']:.6g}。已有边非负流的最大变化为{row['shared_flow_max_change']:.3g}。这检验系数对方向的处理，不声称单条干预已经证明所有任务的行为差异。"]
    if summary["observed"]:
        row = summary["observed"]
        lines += ["", "## 接入原生GCML的冻结经验图实验", "", f"来源：{args.observed.resolve()}", "",
                  "保留原Q，用已观察状态差校准V、已观察动作标签校准G；全局W被每查询的约束优化分数替代。随后仍调用GCML的连续潜状态想象、学习门控和到达检索。单候选、无噪声，真实图仅用于事后审计；没有用最短路径挑选分数。",
                  "", f"在同一场景的53个既有开发查询（5旧+48分层抽样）上成功{row['successes']}/{row['count']}。平均成功路径{row['mean_success_steps']:.2f}边，最短路参照{row['mean_shortest_steps']:.2f}边。",
                  "", f"每查询优化迭代中位数{row['median_iterations']:.0f}、最大{row['max_iterations']}；本机CPU累计求解时间{row['solver_seconds']:.3f}秒，另有{row['model_transitions']}次原生模型预测。SVD预处理、优化和模型想象是不同开销，不能把这称为一次线性快速查询，也不能直接与不同设备/候选数的历史运行作时间公平比较。"]
    if summary["sampling"]:
        sampling = summary["sampling"]
        lines += ["", "## 保留随机性的正流支持采样", "", f"来源：{sampling['source']}", "",
                  "复用上述每个查询的同一非负流与同一校准模型。支持条件只将flow>1e-6作为全局动作掩码，与不断变化的学习G门控取交集。每查询16个候选，两个种子；同一任务在所有条件下使用相同候选/深度/动作坐标的高斯随机数。真实图仅用于全部规划结束后的审计。",
                  "", "| 条件 | 种子 | 选中路线成功 | 到达候选/请求候选 | 多路线任务 | 模型预测 | 成功任务平均选中长度 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in sampling["conditions"]:
            c = row["counts"]
            length = row["mean_selected_steps_on_success"]
            lines.append(f"| {row['condition']['name']} | {row['seed']} | {c['successes']}/{row['tasks']} | "
                         f"{c['goal_candidates']}/{c['requested_candidates']} | {c['tasks_with_multiple_routes']} | "
                         f"{c['model_transitions']} | {length:.2f} |" if length is not None else
                         f"| {row['condition']['name']} | {row['seed']} | 0/{row['tasks']} | 0/{c['requested_candidates']} | 0 | {c['model_transitions']} | — |")
        lines += ["", f"数值阈值后的支持图有{sampling['support_condition_passes']}/{sampling['support_tasks']}个满足：从起点可达目标、可达部分无环、无非目标终点。因此，在这些固定支持图和正确门控/状态更新条件下，任意支持内选择都可到达。此检查发生在规划后，没有用于修复掩码或选候选。",
                  "", "random_support把效用排名置零后也能到达，说明这组结果的到达保证主要来自全局非负流构造的支持结构；效用大小是否改善长度分布是另一问题。不同路线仍然被生成，因此不能将该结果归结为关闭噪声。",
                  "", "每种支持条件的1696条候选来自同样53个开发任务、两个种子和每次16次采样，不能计成1696个独立环境。无支持条件常因循环提前终止，较少预测不能解释为达到相同质量时更高效；成功子集的平均长度也有选择偏差。",
                  "", f"已独立重建{sampling['audited_candidate_routes']}条候选及{sampling['audited_steps']}步评分，逐个核对噪声、掩码、效用和候选选择。最大重建潜状态偏差为{sampling['max_reconstructed_latent_error']:.3g}。",
                  "", "![成功、候选有效性与多样性](flow_sampling.png)"]
        _plot_sampling(output, sampling)
    lines += ["", "## 独立复核", "", f"复核{summary['audited_routes']}条任务记录和{summary['audited_solves']}个优化解，检查路径连续性、声明的动作选择、队列配对、非负性、约束残差和KKT/对偶间隙。",
              "", f"最大数值残差：{summary['maximum_certificate_errors']}。收敛解的审计阈值为1e-6；这不是有限精度的全域形式证明。",
              "", "仍需比较近似学习前向模型、低秩/部分覆盖输入，以及层次结构能否降低约束求解成本。当前结果不代表未见场景或真机100%。"]
    if summary["observed_model_identity"]:
        lines += ["", "保存的原生模型已重新加载核验Q/W未变、V与求解器前向矩阵一致、G来自声明的校准；原型门控全部正确。身份与间隔检查结果见summary.json的observed_model_identity。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_sampling(output, sampling):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(r["condition"]["name"] for r in sampling["conditions"]))
    label_map = {"noise02_free": "Noise .2\nfree", "noise02_support": "Noise .2\nsupport",
                 "noise10_free": "Noise 1\nfree", "noise10_support": "Noise 1\nsupport",
                 "random_support": "Random\nsupport"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    metrics = [("successes", "tasks", "Selected route success"),
               ("goal_candidates", "requested_candidates", "Candidate arrival"),
               ("tasks_with_multiple_routes", "tasks", "Tasks with multiple goal routes")]
    for ax, (numerator, denominator, title) in zip(axes, metrics):
        for i, name in enumerate(names):
            rows = [r for r in sampling["conditions"] if r["condition"]["name"] == name]
            values = [100 * r["counts"][numerator] / (r["tasks"] if denominator == "tasks" else r["counts"][denominator]) for r in rows]
            ax.bar(i, np.mean(values), color="#27888e" if rows[0]["condition"]["support_mask"] else "#bfc8cf")
            ax.scatter(np.linspace(i-.09, i+.09, len(values)), values, color="#182c45", s=18, zorder=3)
        ax.set_xticks(range(len(names)), [label_map.get(name, name) for name in names], fontsize=8)
        ax.set_ylim(0, 108)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Percent")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same 53 development queries; dots are two seeds, not confidence intervals", fontsize=11)
    fig.savefig(output / "flow_sampling.png", dpi=180)
    plt.close(fig)
