"""Paired graph-task audit for training high-level models on tested macro actions."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.reporting.partitioned_cml import audit_partitioned_record
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint
from cmnav.runtime.source_snapshot import archive_package_sources


CONDITIONS = ("full", "full_projected", "pruned_retrained")
CONTRASTS = (
    ("full", "full_projected"),
    ("full_projected", "pruned_retrained"),
    ("full", "pruned_retrained"),
)
MATRICES = ("Q", "V", "W", "G")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def matrix_hash(model):
    digest = hashlib.sha256()
    for name in MATRICES:
        digest.update(name.encode())
        digest.update(model[name].tobytes())
    return digest.hexdigest()


def check_projection(full, reduced, retained):
    """Check the numbers actually used for inference, including the state code."""
    expected = {"Q": full["Q"], "W": full["W"][retained], "G": full["G"][retained],
                "V": full["V"][:, retained]}
    if any(not np.array_equal(reduced[name], expected[name]) for name in MATRICES):
        raise ValueError("Projected checkpoint differs from the saved full model slice")


def paired_outcomes(left, right):
    if left.keys() != right.keys():
        raise ValueError("Conditions have different task cohorts")
    counts = Counter(tasks=len(left), wins=0, losses=0, joint_successes=0,
                     joint_failures=0, left_steps_on_joint=0, right_steps_on_joint=0,
                     left_model_decisions_on_joint=0, right_model_decisions_on_joint=0,
                     left_successes=0, right_successes=0)
    for pair, before in left.items():
        after = right[pair]
        counts["left_successes"] += int(before["success"])
        counts["right_successes"] += int(after["success"])
        if before["success"] and after["success"]:
            counts["joint_successes"] += 1
            for side, record in (("left", before), ("right", after)):
                counts[f"{side}_steps_on_joint"] += record["graph_steps"]
                counts[f"{side}_model_decisions_on_joint"] += record["model_decisions"]
        elif before["success"]:
            counts["losses"] += 1
        elif after["success"]:
            counts["wins"] += 1
        else:
            counts["joint_failures"] += 1
    return dict(counts)


def high_model_census(model, edges):
    """Goal-independent one-step prediction and affordance checks at prototypes."""
    q, v, w, g = (model[k].astype(np.float64) for k in MATRICES)
    edges = np.asarray(edges, dtype=int)
    src, dest = edges.T
    displacement = q[:, dest] - q[:, src]
    successor = (q[:, src] + v).T
    nearest = np.argmin(((successor[:, :, None] - q[None, :, :]) ** 2).sum(axis=1), axis=1)
    mask = np.arange(q.shape[1])[None, :] == src[:, None]
    gate = g @ q >= .5
    utilities = w @ displacement
    legal_best = [np.flatnonzero(src == s)[utilities[src == s, i].argmax()]
                  for i, s in enumerate(src)]
    return {"actions": len(edges), "states": q.shape[1],
            "forward_correct": int(np.count_nonzero(nearest == dest)),
            "forward_error_l2_mean": float(np.linalg.norm(v - displacement, axis=0).mean()),
            "inverse_legal_correct": int(np.count_nonzero(legal_best == np.arange(len(edges)))),
            "gate_fp": int(np.count_nonzero(gate & ~mask)),
            "gate_fn": int(np.count_nonzero(~gate & mask)),
            "states_with_exact_gate": int(np.all(mask == gate, axis=0).sum())}


def verify_replay(seed_record, full, reduced):
    retained = seed_record["retained_full_actions"]
    if [full["edges"][a] for a in retained] != reduced["edges"] or full["port_nodes"] != reduced["port_nodes"]:
        raise ValueError("Retained high action columns do not match endpoint identities")
    if [full["macros"][a]["cost"] for a in retained] != [m["cost"] for m in reduced["macros"]]:
        raise ValueError("Symbolic costs changed between paired interfaces")
    source = read_json(seed_record["full_replay_path"])
    target = read_json(seed_record["pruned_replay_path"])
    inverse = {a: i for i, a in enumerate(retained)}
    projected = []
    for trajectory in source["trajectories"]:
        chunk = []
        for s, a, t in trajectory["transitions"]:
            if list(full["edges"][a]) != [s, t]:
                raise ValueError("High replay transition violates the interface")
            if a in inverse:
                chunk.append([s, inverse[a], t])
            elif chunk:
                projected.append(chunk)
                chunk = []
        if chunk:
            projected.append(chunk)
    if projected != [row["transitions"] for row in target["trajectories"]]:
        raise ValueError("Projected macro replay crossed a deleted transition or reset")
    full_count = sum(len(t["transitions"]) for t in source["trajectories"])
    return {"full_transitions_per_epoch": full_count,
            "full_batches_per_epoch": len(source["trajectories"]),
            "pruned_transitions_per_epoch": sum(map(len, projected)),
            "pruned_batches_per_epoch": len(projected)}


def _check_candidate_choice(step, action, depth):
    eligible = step["eligible_edges"]
    scores = np.asarray(step["eligible_normalized_utilities"], np.float32)
    noise = np.asarray(step["eligible_noise"], np.float32)
    if (len(eligible) != len(scores) or scores.shape != noise.shape or
            not eligible or step["index"] != depth or step["action"] != action or
            eligible[int(np.argmax(scores + noise))] != action):
        raise ValueError("GCML proposed a different action from its recorded logits")


def audit_high_imagination(record, model, interface):
    """Audit every stored argmax and reconstruct candidate 0 from Q, V, W and G."""
    high_plan = record["high_plan"]
    if not high_plan or "planning" not in high_plan:
        return Counter()
    plan = high_plan["planning"]
    params = plan["planning"]
    starts, goals = (interface["port_nodes"].index(record["attachments"][k])
                     for k in ("entry", "exit"))
    legal = [a for a, (s, _) in enumerate(interface["edges"]) if s == starts]
    if params["first_step_mask"] != "true_current_outgoing" or plan["candidate_edges"] != legal:
        raise ValueError("GCML first-step eligibility differs from observed current actions")
    candidates = plan["candidates"]
    if [c["id"] for c in candidates] != list(range(params["candidates"])):
        raise ValueError("GCML candidate IDs do not match the requested sample")
    result = Counter()
    for candidate in candidates:
        for depth, (action, step) in enumerate(zip(candidate["actions"], candidate["steps"])):
            _check_candidate_choice(step, action, depth)
            result["gcml_step_argmax_checks"] += 1
    if not candidates:
        return result
    candidate = candidates[0]
    z = model["Q"][:, starts].copy()
    rows = []
    for action in candidate["actions"]:
        rows.append(z)
        z = z + model["V"][:, action]
    if not rows:
        return result
    z_before = np.stack(rows, axis=1)
    gate = model["G"] @ z_before
    utility = model["W"] @ (model["Q"][:, goals, None] - z_before)
    for i, step in enumerate(candidate["steps"]):
        eligible = step["eligible_edges"]
        if i == 0:
            if eligible != legal:
                raise ValueError("GCML initial candidate mask differs from observed actions")
        else:
            logged_mask = np.zeros(gate.shape[0], bool)
            logged_mask[eligible] = True
            disagreement = logged_mask != (gate[:, i] >= params["affordance_threshold"])
            if np.any(np.abs(gate[disagreement, i] - params["affordance_threshold"]) > 2e-4):
                raise ValueError("Candidate gate changed relative to the learned readout")
        for expected, saved in ((gate[eligible, i], step["eligible_affordances"]),
                                (utility[eligible, i], step["eligible_raw_utilities"])):
            if not np.allclose(expected, saved, atol=2e-4, rtol=5e-4):
                raise ValueError("Recorded imagined readouts differ from frozen model")
        after = rows[i + 1] if i + 1 < len(rows) else z
        distances = np.linalg.norm(model["Q"] - after[:, None], axis=0)
        node = step["decoded_state_after"]
        if not np.isclose(distances[node], distances.min(), rtol=5e-4, atol=2e-4):
            raise ValueError("Decoded imagined successor disagrees with nearest state")
        if not np.isclose(distances[node], step["nearest_distance"], rtol=5e-4, atol=2e-4):
            raise ValueError("Imagined successor is inconsistent with the forward map")
        result["gcml_first_candidate_model_steps"] += 1
    return result


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_training_history(run, seed, epochs, budget):
    """Check chunk continuity and gradient-update counts against the two replays."""
    rows = []
    for condition, prefix in (("full", "full"), ("pruned_retrained", "pruned")):
        expected_batches = budget[f"{prefix}_batches_per_epoch"]
        expected_transitions = budget[f"{prefix}_transitions_per_epoch"]
        for start, end in zip(epochs, epochs[1:]):
            log = read_json(run/f"seed_{seed}"/f"{condition}_training_to_{end}.json")
            if (log["epochs_completed"] != end or log["epochs"] != end-start or
                    log["transitions_per_epoch"] != expected_transitions or
                    log["updates_total"] != end * expected_transitions or
                    log["trajectory_updates_total"] != end * expected_batches):
                raise ValueError("Training exposure differs from epoch and replay accounting")
            if [r["epoch"] for r in log["epochs_detail"]] != list(range(start+1, end+1)):
                raise ValueError("High-level training log skips or repeats an epoch")
            for row in log["epochs_detail"]:
                if not row["finite"] or not np.isfinite(list(row["transition_weighted"].values())).all():
                    raise ValueError("Nonfinite high-level training losses")
                rows.append(dict(seed=seed, condition=condition, epoch=row["epoch"],
                                 transitions_this_epoch=expected_transitions,
                                 batches_this_epoch=expected_batches, **row["transition_weighted"]))
    return rows


def _row_summary(identity, cohort, records):
    count = Counter(tasks=0, successes=0, successful_steps=0, shortest_on_success=0,
                    model_decisions=0, dense_readout_macs=0, high_planner_calls=0,
                    successes_after_high_call=0, candidate_count=0, arriving_candidates=0)
    failures = Counter()
    for record in records.values():
        count["tasks"] += 1
        count["successes"] += int(record["success"])
        count["model_decisions"] += record["model_decisions"]
        count["dense_readout_macs"] += record["dense_readout_macs"]
        count["candidate_count"] += record["candidate_count"]
        count["arriving_candidates"] += record["arriving_candidates"]
        count["high_planner_calls"] += int(record["high_called"])
        if record["success"]:
            count["successful_steps"] += record["graph_steps"]
            count["shortest_on_success"] += record["shortest_steps"]
            count["successes_after_high_call"] += int(record["high_called"])
        else:
            failures[(record["failure_stage"], record["status"])] += 1
    seed, epoch, condition, method = identity
    base = dict(seed=seed, epoch=epoch, condition=condition, method=method, cohort=cohort)
    return ({**base, **count},
            [{**base, "failure_stage": stage, "status": status, "count": n}
             for (stage, status), n in sorted(failures.items())])


def _render_report(output, protocol, summary, paired, census, failures, budgets, agreement):
    primary = protocol["primary_epoch"]
    primary_method = "cml"
    cohort = "heldout" if any(r["cohort"] == "heldout" for r in summary) else "development"
    relevant = [r for r in paired if r["epoch"] == primary and r["method"] == primary_method
                and r["cohort"] == cohort and
                (r["left"], r["right"]) == ("full_projected", "pruned_retrained")]
    if not relevant:
        raise ValueError("Missing primary endpoint comparison")
    all_wins = sum(r["wins"] for r in relevant)
    all_losses = sum(r["losses"] for r in relevant)
    task_count = sum(r["tasks"] for r in relevant)
    pairs = relevant[0]["tasks"]
    lines = ["# MP3D 高层认知地图训练与可执行接口",
             "",
             f"第 {primary} 轮高层 CML 在 {pairs} 个同场景"
             + ("新增" if cohort == "heldout" else "开发") + "起终点对上，"
             + f"重新训练相对直接裁剪已训练模型新增成功 {all_wins} 次，新增失败 {all_losses} 次。"
               f"共 {task_count} 次配对评测，同一起终点在 {len(relevant)} 个种子下重复使用。",
             "", f"只计不同起终点，{agreement['all_win']} 个在全部模型种子上转为成功，"
             f"{agreement['all_lose']} 个在全部种子上转为失败，"
             f"{agreement['all_unchanged']} 个在全部种子上维持相同的成功或失败判定。"
             f"其余 {agreement['mixed']} 个的变化因种子而异，见[逐项对照](primary_pairs.csv)。",
             "",
             "full 在完整宏图上训练并执行。full_projected 直接提取该模型的保留动作行与列，"
             "在删边宏图上执行。pruned_retrained 从同一初始切片开始，用投影到保留动作的重放重新训练。"
             "后两者的宏动作编号、底层模型、符号代价与任务相同。"
             "三个条件均使用区域模型原始读出，高层对每个当前门户重新查询目标。",
             "", "对带噪声 GCML，full 与 full_projected 的动作词表不同，"
             "动作评分的归一化和同一随机种子下各动作的噪声位置均可能改变。"
             "full_projected 与 pruned_retrained 使用相同动作词表、同一任务索引和同一采样设置。",
             "", "## 预定轮数的逐种子对照", "",
             "|任务组|种子|规划器|完整图成功|裁剪成功|重训成功|重训新增成功 / 失败|共同成功|共同成功时执行步数（裁剪 / 重训）|",
             "|---|---:|---|---:|---:|---:|---|---:|---|"]
    for row in paired:
        if row["epoch"] != primary or (row["left"], row["right"]) != ("full_projected", "pruned_retrained"):
            continue
        full = next(x for x in summary if x["condition"] == "full"
                    and all(x[k] == row[k] for k in ("seed", "cohort", "epoch", "method")))
        denom = row["tasks"]
        lines.append(f"|{row['cohort']}|{row['seed']}|{row['method']}|{full['successes']}/{denom}|"
                     f"{row['left_successes']}/{denom}|{row['right_successes']}/{denom}|{row['wins']} / {row['losses']}|"
                     f"{row['joint_successes']}|{row['left_steps_on_joint']} / {row['right_steps_on_joint']}|")
    lines.extend(["", "路径长度以实际执行的底层有向边数计。上表的步数只在同一任务、同一种子、"
                  "两个条件都成功时相加。development 是既有任务，heldout 是新增同场景起终点。"
                  "初始模型和接口构图已接触本场景的转移。", "",
                  "## 高层 CML 的训练过程", "",
                  "|任务组|种子|轮数|完整图|裁剪|重新训练|", "|---|---:|---:|---:|---:|---:|"])
    ordered = sorted({(r["cohort"], r["seed"], r["epoch"]) for r in summary})
    lookup = {(r["cohort"], r["seed"], r["epoch"], r["condition"], r["method"]): r
              for r in summary}
    for c, seed, epoch in ordered:
        rows = [lookup[c, seed, epoch, mode, "cml"] for mode in CONDITIONS]
        lines.append(f"|{c}|{seed}|{epoch}|" +
                     "|".join(f"{r['successes']}/{r['tasks']}" for r in rows) + "|")
    lines.extend(["", "## 高层一步诊断与训练量", "",
                  "G 预测当前动作可用性。FP 和 FN 分别计数误报与漏报。"
                  "V 预测执行一个动作后的状态变化，在全部高层边上检查最近状态是否为正确后继。"
                  "W 先对目标位移评分，再在正确的当前可用动作内检查单步选择。", "",
                  "|种子|条件|轮数|G 误报 / 漏报|V 后继正确|W 合法动作内正确|",
                  "|---:|---|---:|---|---:|---:|"])
    for row in census:
        if row["epoch"] == primary:
            lines.append(f"|{row['seed']}|{row['condition']}|{row['epoch']}|"
                         f"{row['gate_fp']} / {row['gate_fn']}|{row['forward_correct']}/{row['actions']}|"
                         f"{row['inverse_legal_correct']}/{row['actions']}|")
    for seed, b in budgets.items():
        lines.extend(["", f"种子 {seed} 每轮重放，完整图含 {b['full_transitions_per_epoch']} 次转移、"
                      f"{b['full_batches_per_epoch']} 个轨迹批次，删边图含 "
                      f"{b['pruned_transitions_per_epoch']} 次转移、{b['pruned_batches_per_epoch']} 个批次。"
                      "删边会截断轨迹，各保留动作在每轮的访问次数保持一致。"])
    lines.extend(["", "## 预定轮数的失败阶段", "",
                  "|任务组|种子|条件|规划器|失败阶段|原因|次数|", "|---|---:|---|---|---|---|---:|"])
    for row in failures:
        if row["epoch"] == primary and row["cohort"] == cohort and row["method"] == primary_method:
            lines.append("|" + "|".join(str(row[key]) for key in (
                "cohort", "seed", "condition", "method", "failure_stage", "status", "count")) + "|")
    lines.extend(["", "## 可复核数据", "",
                  "[逐任务压缩记录](task_scores.csv.gz)保存实际步数、最短步数、规划决策计数、调用与状态。"
                  "[条件汇总](cohort_results.csv)、[配对比较](paired_results.csv)、"
                  "[失败原因](failures.csv)与[检查点诊断](high_model_census.csv)覆盖所有预定轮数。"
                  "[训练历史](training_history.csv)保存每种训练条件逐轮按转移数加权的预测、逆模型和可用性损失。",
                  "", "记录审计覆盖实际路线、CML动作分数、GCML全部候选的合法性、已记录噪声下的动作选择、"
                  "候选选择和决策计数。每个想象查询的第一个候选还从冻结Q/V/W/G复算状态与读出。"
                  "噪声数值采用记录中保存的采样结果。"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_report(run: Path, output: Path):
    run, output = Path(run).resolve(), Path(output).resolve()
    manifest = read_json(run / "manifest.json")
    protocol = read_json(run / "protocol.json")
    if manifest["status"] != "completed":
        raise ValueError("Training run is incomplete")
    output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(output / "source")
    inputs = {}

    def verify(path, expected=None):
        path = Path(path).resolve()
        if str(path) not in inputs:
            inputs[str(path)] = sha256_file(path)
        if expected is not None and expected != inputs[str(path)]:
            raise ValueError(f"Artifact hash changed: {path}")
        return path

    for path, digest in {**manifest["input_hashes"], **manifest["output_hashes"]}.items():
        verify(path, digest)
    verify(run / "protocol.json")
    verify(run / "manifest.json")
    graph_data = read_json(verify(manifest["graph_path"]))
    graph = BenchmarkGraph(graph_data["n_states"], tuple(map(tuple, graph_data["edges"])),
                           graph_data["family"], graph_data.get("metadata", {}))
    distances = shortest_step_distances(graph)
    task_data = read_json(verify(manifest["tasks_path"]))
    cohort_of = {}
    for name, pairs in task_data["cohorts"].items():
        for pair in pairs:
            key = tuple(pair)
            if key in cohort_of or not all(0 <= x < graph.n_states for x in key) or distances[key] <= 0:
                raise ValueError("Task endpoints overlap, coincide or have no directed fine route")
            cohort_of[key] = name
    ordered_pairs = list(map(tuple, task_data["tasks"]))
    if len(ordered_pairs) != len(cohort_of) or set(ordered_pairs) != set(cohort_of):
        raise ValueError("Declared cohorts differ from evaluated tasks")
    if "heldout" in task_data["cohorts"] and protocol.get("fresh_tasks_provenance"):
        fresh_rows = read_json(verify(protocol["fresh_tasks_path"], protocol["fresh_tasks_sha256"]))
        metadata = read_json(verify(protocol["fresh_tasks_provenance"], protocol["fresh_tasks_provenance_sha256"]))
        if task_data["cohorts"]["heldout"] != fresh_rows:
            raise ValueError("Held-out task identities differ from the frozen protocol")
        excluded_pairs = set(map(tuple, metadata["excluded_attachment_pairs"] + metadata["excluded_local_macro_pairs"]))
        fresh_pairs = set(map(tuple, fresh_rows))
        if fresh_pairs & excluded_pairs:
            raise ValueError("Held-out queries repeat procedure-development pairs")
        for row in metadata["selection"]["bins"]:
            size = sum(row["lower"] <= distances[pair] <= row["upper"] for pair in fresh_pairs)
            if size != row["selected"]:
                raise ValueError("Held-out distance strata differ from selection protocol")
    parent_protocol = read_json(verify(manifest["source_protocol_path"]))
    audit_protocol = {**parent_protocol, "high_dimension": protocol["high_dimension"]}
    matrices = {}

    def load_model(path, edges, n_states):
        if path is None:
            if edges:
                raise ValueError("A nontrivial model is missing")
            return None
        path = verify(path)
        if path not in matrices:
            state = load_checkpoint(path)
            if state["n_states"] != n_states or [tuple(x) for x in state["edges"]] != list(map(tuple, edges)):
                raise ValueError("Frozen model vocabulary does not match the evaluation interface")
            matrices[path] = {key: np.asarray(state[key], dtype=np.float32) for key in MATRICES}
        return matrices[path]

    budgets, interface_by_path, low_models, training_history = {}, {}, {}, []
    for seed in protocol["seeds"]:
        info = manifest["seeds"][str(seed)]
        full_path = verify(info["full_interface_path"])
        pruned_path = verify(info["pruned_interface_path"])
        full = read_json(full_path)
        reduced = read_json(pruned_path)
        if reduced["regions"] != full["regions"] or reduced["owner"] != full["owner"]:
            raise ValueError("Low-level vocabulary changed across conditions")
        interface_by_path[full_path] = full
        interface_by_path[pruned_path] = reduced
        verify(info["full_replay_path"])
        verify(info["pruned_replay_path"])
        budgets[str(seed)] = verify_replay(info, full, reduced)
        training_history.extend(audit_training_history(run, seed, protocol["checkpoints"], budgets[str(seed)]))
        if len(info["local_paths"]) != len(full["regions"]):
            raise ValueError("Incomplete local model bank")
        low_models[seed] = {
            "global": load_model(info["global_path"], graph.edges, graph.n_states),
            "local": [load_model(path, region["edges"], len(region["nodes"]))
                      for path, region in zip(info["local_paths"], full["regions"])]}
    seen_blocks, task_data_by_block, checkpoints = set(), {}, {}
    rows, census, failures, checks = [], [], [], Counter()
    task_csv = output / "task_scores.csv.gz"
    with gzip.open(task_csv, "xt", encoding="utf-8", newline="") as stream:
        writer = None
        for block in manifest["blocks"]:
            seed, epoch, condition = block["seed"], block["epoch"], block["condition"]
            ident = seed, epoch, condition
            if ident in seen_blocks or condition not in CONDITIONS:
                raise ValueError("Duplicate or unexpected checkpoint block")
            seen_blocks.add(ident)
            info = manifest["seeds"][str(seed)]
            expected_path = info["full_interface_path"] if condition == "full" else info["pruned_interface_path"]
            path = verify(block["interface_path"])
            if path != Path(expected_path).resolve():
                raise ValueError("Evaluation block has the wrong macro interface")
            interface = interface_by_path[path]
            model = load_model(block["checkpoint_path"], interface["edges"], len(interface["port_nodes"]))
            if matrix_hash(model) != block["high_parameter_hash"]:
                raise ValueError("Saved high parameters differ from the evaluated model")
            checkpoints[ident] = model
            census.append(dict(seed=seed, epoch=epoch, condition=condition,
                               **high_model_census(model, interface["edges"])))
            models = {**low_models[seed], "high": model}
            wanted = protocol["task_methods"] if epoch >= protocol["full_methods_from_epoch"] else protocol["early_task_methods"]
            if sorted(x["high_method"] for x in block["methods"]) != sorted(wanted):
                raise ValueError("Checkpoint does not cover the declared planners")
            for method in block["methods"]:
                name = method["high_method"]
                result = {}
                counts, statuses, failure_counts = Counter(), Counter(), Counter()
                ident_method = (*ident, name)
                with gzip.open(verify(method["file"], method["sha256"]), "rt", encoding="utf-8") as source:
                    for idx, line in enumerate(source):
                        record = json.loads(line)
                        pair = (record["start"], record["goal"])
                        if idx >= len(ordered_pairs) or ordered_pairs[idx] != pair:
                            raise ValueError("Changed task identity, ordering or pairing")
                        if record["cohort"] != cohort_of[pair] or record["shortest_steps_audit_only"] != distances[pair]:
                            raise ValueError("Task cohort or shortest distance changed")
                        if (record["controller"] != "regional" or record["high_method"] != name or
                                record["config"] != manifest["planning"]):
                            raise ValueError("Unexpected planner or low-controller identity")
                        candidate_counts = audit_partitioned_record(record, graph, interface, {"reference": "current"}, audit_protocol, models)
                        checks.update(candidate_counts)
                        checks.update(audit_high_imagination(record, model, interface))
                        checks["task_records"] += 1
                        counts["tasks"] += 1
                        counts["successes"] += int(record["success"])
                        counts.update(record["counts"])
                        if record["success"]:
                            counts["successful_graph_steps"] += record["graph_steps"]
                        else:
                            failure_counts[record["failure_stage"]] += 1
                        statuses[record["status"]] += 1
                        score = {"cohort": cohort_of[pair], "start": pair[0], "goal": pair[1],
                                 "success": record["success"], "status": record["status"],
                                 "failure_stage": record["failure_stage"], "graph_steps": record["graph_steps"],
                                 "shortest_steps": int(distances[pair]),
                                 "model_decisions": record["counts"]["model_decisions"],
                                 "dense_readout_macs": record["counts"]["dense_readout_macs"],
                                 "high_called": bool(record["high_decisions"] or record["high_plan"]),
                                 "candidate_count": candidate_counts["candidates"],
                                 "arriving_candidates": candidate_counts["arriving_candidates"]}
                        result[pair] = score
                        csv_row = dict(seed=seed, epoch=epoch, condition=condition, method=name, **score)
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(csv_row))
                            writer.writeheader()
                        writer.writerow(csv_row)
                if (len(result) != len(ordered_pairs) or dict(statuses) != method["statuses"] or
                        dict(counts) != method["counts"] or dict(failure_counts) != method["failure_stages"]):
                    raise ValueError("Task results differ from training-run aggregates")
                for cohort in task_data["cohorts"]:
                    items = {k:v for k, v in result.items() if cohort_of[k] == cohort}
                    task_data_by_block[(*ident_method, cohort)] = items
                    row, failure_rows = _row_summary(ident_method, cohort, items)
                    rows.append(row)
                    failures.extend(failure_rows)
    expected = {(seed, epoch, condition) for seed in protocol["seeds"]
                for epoch in protocol["checkpoints"] for condition in CONDITIONS}
    if seen_blocks != expected:
        raise ValueError("Missing or unexpected training checkpoints")
    paired = []
    for seed in protocol["seeds"]:
        info = manifest["seeds"][str(seed)]
        retained = info["retained_full_actions"]
        for epoch in protocol["checkpoints"]:
            full = checkpoints[seed, epoch, "full"]
            check_projection(full, checkpoints[seed, epoch, "full_projected"], retained)
            if epoch == 0:
                check_projection(full, checkpoints[seed, epoch, "pruned_retrained"], retained)
            names = protocol["task_methods"] if epoch >= protocol["full_methods_from_epoch"] else protocol["early_task_methods"]
            for name in names:
                for cohort in task_data["cohorts"]:
                    for left, right in CONTRASTS:
                        before = task_data_by_block[(seed, epoch, left, name, cohort)]
                        after = task_data_by_block[(seed, epoch, right, name, cohort)]
                        if name == "dijkstra" and left == "full_projected" and before != after:
                            raise ValueError("Dijkstra changed with weights on an identical graph")
                        if name == "dijkstra" and epoch != 0:
                            for cond, recorded in ((left, before), (right, after)):
                                reference = task_data_by_block[(seed, 0, cond, name, cohort)]
                                if reference != recorded:
                                    raise ValueError("Dijkstra output changed between epochs")
                        paired.append(dict(seed=seed, epoch=epoch, cohort=cohort, method=name,
                                           left=left, right=right, **paired_outcomes(before, after)))
    _write_csv(output/"cohort_results.csv", rows)
    _write_csv(output/"paired_results.csv", paired)
    _write_csv(output/"high_model_census.csv", census)
    _write_csv(output/"training_history.csv", training_history)
    _write_csv(output/"failures.csv", failures)
    primary_cohort = "heldout" if "heldout" in task_data["cohorts"] else "development"
    agreement = Counter(all_win=0, all_lose=0, all_unchanged=0, mixed=0)
    primary_pairs = []
    for pair in map(tuple, task_data["cohorts"][primary_cohort]):
        deltas = []
        pair_row = {"start":pair[0], "goal":pair[1], "cohort":primary_cohort,
                    "shortest_steps":int(distances[pair])}
        for seed in protocol["seeds"]:
            key = (seed, protocol["primary_epoch"])
            left = task_data_by_block[(*key, "full_projected", "cml", primary_cohort)][pair]
            right = task_data_by_block[(*key, "pruned_retrained", "cml", primary_cohort)][pair]
            deltas.append(int(right["success"])-int(left["success"]))
            pair_row[f"seed_{seed}_projected"] = left["status"]
            pair_row[f"seed_{seed}_retrained"] = right["status"]
        category = "mixed"
        if len(set(deltas)) == 1:
            category = {1:"all_win", -1:"all_lose", 0:"all_unchanged"}[deltas[0]]
        pair_row["across_seed_change"] = category
        agreement[category] += 1
        primary_pairs.append(pair_row)
    _write_csv(output/"primary_pairs.csv", primary_pairs)
    _render_report(output, protocol, rows, paired, census, failures, budgets, agreement)
    verification = dict(status="passed", source_run=str(run), checkpoint_blocks=len(seen_blocks),
                        distinct_task_pairs=len(cohort_of), cohorts={n:len(v) for n,v in task_data["cohorts"].items()},
                        high_seed_epochs_with_training_histories=len(training_history),
                        **dict(checks))
    atomic_write_json(output/"summary.json", {
        "protocol":protocol, "training_replay":budgets, "cohort_results":rows, "paired_results":paired,
        "high_model_census":census, "failures":failures, "primary_pair_agreement":dict(agreement),
        "verification":verification})
    for path, expected_hash in inputs.items():
        if sha256_file(Path(path)) != expected_hash:
            raise RuntimeError("An audit input changed during verification")
    atomic_write_json(output/"input_hashes.json", inputs)
    atomic_write_json(output/"verification.json", verification)
    print(f"Verified macro training report: {output.resolve()}/report.md", flush=True)
    return verification


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or Path("outputs/verified_macro_training_reports") / (stamp+"_"+uuid.uuid4().hex[:8])
    generate_report(args.run, output)
    return 0
