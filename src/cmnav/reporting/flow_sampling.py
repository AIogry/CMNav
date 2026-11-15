"""Recheck saved noisy-flow candidates without rerunning the planner.

The audit regenerates the declared indexed noise, checks action scores and
selection, and evaluates support topology only after reading completed runs.
No audit result is returned to a planner or used to repair its candidates.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.runtime.artifacts import sha256_file


def support_properties(graph, start, goal, support):
    """DFS cycle detection independent of the workflow's indegree audit."""
    neighbors = [[] for _ in range(graph.n_states)]
    for enabled, (source, target) in zip(support, graph.edges):
        if enabled:
            neighbors[source].append(target)
    colors = np.zeros(graph.n_states, dtype=np.int8)
    colors[start] = 1
    stack = [(start, iter(neighbors[start]))]
    cyclic = False
    while stack:
        node, children = stack[-1]
        target = next(children, None)
        if target is None:
            colors[node] = 2
            stack.pop()
        elif colors[target] == 1:
            cyclic = True
        elif colors[target] == 0:
            colors[target] = 1
            stack.append((target, iter(neighbors[target])))
    return {
        "start": start, "goal": goal, "goal_reachable": bool(colors[goal]),
        "reachable_support_is_acyclic": not cyclic,
        "non_goal_terminals": [node for node in range(graph.n_states)
                               if colors[node] and node != goal and not neighbors[node]],
        "support_actions": int(np.count_nonzero(support)),
        "audit_used_for_planning": False,
    }


def _close(actual, expected, description, *, atol=2e-6):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape or not np.allclose(a, b, atol=atol, rtol=2e-6):
        raise ValueError(description)


def _audit_plan(record, source, condition, protocol, model, graph, noise, decision_seed):
    task, plan = record["task"], record["planning"]
    start, goal = source["task"]["start"], source["task"]["goal"]
    if (task["start"], task["goal"]) != (start, goal):
        raise ValueError("Sampling cohort order/identity differs from source")
    counts = Counter(requested_candidates=protocol["candidates"], successes=0,
                     generated_candidates=0, goal_candidates=0, invalid_candidates=0,
                     tasks_with_multiple_routes=0, model_transitions=0)
    if plan is None:
        if source["solver"]["converged"] or task["success"] or task["model_transitions"]:
            raise ValueError("A converged source solve has no sampling record")
        return counts, None, 0., 0
    if not source["solver"]["converged"]:
        raise ValueError("Sampling used an unconverged inverse")
    meta = plan["planning"]
    expected_meta = {
        "utility_provider": "external_fixed_vector", "global_W_used": False,
        "utility_reference": "initial", "affordance_mode": "learned",
        "first_step_mask": "true_current_outgoing", "noise_schedule": "indexed_full",
        "ground_truth_candidate_audit_used_for_selection": False,
        "latent_update": "continuous_z_plus_v_no_snapping",
        "selection": "minimum_observed_edge_cost_among_predicted_arrivals",
        "noise_index_order": ["depth", "candidate_id", "action_id"],
        "noise_table_shape": list(noise.shape), "decision_noise_seed": decision_seed,
        "noise_generator_device": "cpu", "noise_decision_index": 1,
        "candidates": protocol["candidates"], "horizon": 2 * graph.n_states,
        "proposal": condition.get("proposal", "utility"), "noise_scale": condition["noise_scale"],
    }
    if any(meta.get(key) != value for key, value in expected_meta.items()):
        raise ValueError("Sampling mechanism/noise identity differs from protocol")
    flow = np.asarray(source["solver"]["flow"], dtype=np.float32)
    _close(meta["external_utility_values"], flow, "Sampling utilities changed")
    support = np.asarray(source["solver"]["flow"]) > protocol["positive_threshold"]
    if condition["support_mask"]:
        if meta.get("global_action_mask") != support.tolist():
            raise ValueError("Sampling mask differs from thresholded source flow")
        if meta.get("mask_combination") != "state_dependent_mask_intersection_external_support":
            raise ValueError("Sampling mask did not retain state-dependent gating")
    elif "global_action_mask" in meta:
        raise ValueError("The unmasked control unexpectedly has a support mask")
    enabled = support if condition["support_mask"] else np.ones(len(graph.edges), dtype=bool)
    outgoing = graph.outgoing()
    q, forward, gate, prototype_scores, gate_norm = model
    norm = float(torch.linalg.vector_norm(torch.from_numpy(flow)))
    normalized = flow / max(norm, 1e-12)
    if condition.get("proposal", "utility") == "random":
        normalized = np.zeros_like(normalized)
    if len(plan["candidates"]) != protocol["candidates"]:
        raise ValueError("Some requested candidates were omitted")
    if [c["id"] for c in plan["candidates"]] != list(range(protocol["candidates"])):
        raise ValueError("Candidate IDs differ from indexed-noise coordinates")
    audits, max_error, checked_steps = [], 0., 0
    for candidate in plan["candidates"]:
        actions, steps = candidate["actions"], candidate["steps"]
        if len(actions) != len(steps) or candidate["cost"] != len(actions):
            raise ValueError("Candidate action/step/cost accounting differs")
        audit = audit_graph_actions(actions, start, goal, graph.edges, [1.] * len(graph.edges))
        audits.append(audit)
        if audit != record["audits"][candidate["id"]]:
            raise ValueError("Saved candidate graph audit differs from recomputation")
        if not audit["continuous_valid"]:
            raise ValueError("A calibrated-model candidate has an invalid transition")
        latent = q[:, start].copy()
        node = start
        for depth, (action, step) in enumerate(zip(actions, steps)):
            if step["index"] != depth or step["action"] != action or step["decoded_state_before"] != node:
                raise ValueError("Candidate step coordinates/state disagree with its route")
            error = float(np.linalg.norm(latent.astype(np.float64) - q[:, node]))
            max_error = max(max_error, error)
            if depth == 0:
                state_mask = np.zeros(len(graph.edges), dtype=bool)
                state_mask[list(outgoing[start])] = True
            else:
                # Certify that latent drift cannot change the prototype gate
                # classification. A numerical guard covers float32 matmul error.
                if np.min(np.abs(prototype_scores[:, node] - meta["affordance_threshold"])) <= gate_norm * error + 1e-4:
                    raise ValueError("Latent drift/gate margin does not certify prototype eligibility")
                state_mask = prototype_scores[:, node] >= meta["affordance_threshold"]
            eligible = np.flatnonzero(state_mask & enabled)
            if step["eligible_edges"] != eligible.tolist() or action not in eligible:
                raise ValueError("Recorded eligibility differs from learned gate and declared support")
            actual_noise = (noise[depth, candidate["id"], eligible] * condition["noise_scale"]).numpy()
            _close(step["eligible_noise"], actual_noise, "Indexed noise values were not shared as declared", atol=1e-7)
            _close(step["eligible_raw_utilities"], flow[eligible], "Candidate raw flow scores differ")
            _close(step["eligible_normalized_utilities"], normalized[eligible], "Candidate normalized scores differ")
            _close(step["utility_l2_norm"], norm, "Utility normalization changed")
            _close(step["eligible_affordances"], gate[eligible].astype(np.float64) @ latent,
                   "Logged affordances differ from frozen G and evolving latent", atol=1e-4)
            logits = normalized[eligible] + actual_noise
            chosen = int(np.flatnonzero(eligible == action)[0])
            if logits[chosen] < logits.max() - 3e-6:
                raise ValueError("Selected action does not maximize its declared noisy score")
            _close(step["logit"], logits[chosen], "Chosen logit is inconsistent")
            latent += forward[:, action]
            node = graph.edges[action][1]
            if step["decoded_state_after"] != node or not step["associated_after"]:
                raise ValueError("Predicted successor retrieval differs from the real graph")
            error_after = float(np.linalg.norm(latent.astype(np.float64) - q[:, node]))
            if error_after > meta["association_radius"] or bool(step["goal_after"]) != (node == goal):
                raise ValueError("Latent successor/goal check differs from declared association")
            max_error = max(max_error, error_after)
            checked_steps += 1
        if bool(candidate["predicted_arrived"]) != audit["graph_arrived"]:
            raise ValueError("Predicted arrival does not match true graph arrival")
    complete = [c for c in plan["candidates"] if c["predicted_arrived"] and c["actions"]]
    selected = min(complete, key=lambda c: (c["cost"], c["id"])) if complete else None
    selected_id = selected["id"] if selected else None
    if plan["selected_candidate_id"] != selected_id:
        raise ValueError("Selected candidate is not the declared minimum-cost predicted arrival")
    successes = selected is not None and audits[selected_id]["graph_arrived"]
    goal_count = sum(a["graph_arrived"] for a in audits)
    distinct = len({tuple(c["actions"]) for c, a in zip(plan["candidates"], audits) if a["graph_arrived"]})
    predicted_work = sum(len(c["actions"]) for c in plan["candidates"])
    expected_task = {"start": start, "goal": goal, "success": successes,
                     "goal_candidates": goal_count, "distinct_goal_routes": distinct,
                     "model_transitions": predicted_work}
    if task != expected_task or plan["model_transitions"] != predicted_work:
        raise ValueError("Task success/diversity/work differs from raw candidates")
    counts.update(successes=int(successes), generated_candidates=len(audits), goal_candidates=goal_count,
                  invalid_candidates=sum(not a["continuous_valid"] for a in audits),
                  tasks_with_multiple_routes=int(distinct > 1), model_transitions=predicted_work)
    return counts, len(selected["actions"]) if selected else None, max_error, checked_steps


def audit_sampling(directory, observed, graph, source_records, calibrated, inputs):
    directory = Path(directory).resolve()
    def read(path):
        inputs[str(path.resolve())] = sha256_file(path)
        return json.loads(path.read_text())
    manifest = read(directory / "manifest.json")
    protocol = read(directory / "protocol.json")
    if manifest["status"] != "completed" or Path(manifest["source_run"]).resolve() != Path(observed).resolve():
        raise ValueError("Sampling run incomplete or refers to a different observed source")
    if protocol["schema"] != "cmnav.flow_sampling_protocol.v1" or protocol["device"] != "cpu":
        raise ValueError("This noise audit supports the declared CPU flow sampling protocol")
    source_manifest = read(Path(observed) / "manifest.json")
    if manifest["parameter_hash"] != source_manifest["calibrated_parameter_hash"]:
        raise ValueError("Sampling calibrated model identity differs from its source")
    for path, digest in manifest["input_hashes"].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("Sampling source input changed")
        inputs[path] = digest
    blocks = {(r["condition"]["name"], r["seed"]): r for r in manifest["conditions"]}
    expected = {(r["name"], seed) for r in protocol["conditions"] for seed in protocol["seeds"]}
    if set(blocks) != expected or len(blocks) != len(manifest["conditions"]):
        raise ValueError("Missing/duplicated sampling conditions or seeds")
    matrices = [getattr(calibrated, name).detach().cpu().numpy() for name in ("Q", "V", "G")]
    q, forward, gate = matrices
    prototype_scores = gate.astype(np.float64) @ q.astype(np.float64)
    gate_norm = float(np.max(np.linalg.norm(gate.astype(np.float64), axis=1)))
    model = q, forward, gate, prototype_scores, gate_norm
    support_checks = [support_properties(graph, r["task"]["start"], r["task"]["goal"],
                     np.asarray(r["solver"]["flow"]) > protocol["positive_threshold"]) for r in source_records]
    if support_checks != manifest["support_audits"]:
        raise ValueError("Independent support topology check disagrees with recorded audit")
    summaries, checked_steps, max_error = [], 0, 0.
    for seed in protocol["seeds"]:
        with ExitStack() as stack:
            streams, counters, lengths = {}, {}, {}
            for condition in protocol["conditions"]:
                name = condition["name"]
                row = blocks[name, seed]
                if row["condition"] != condition:
                    raise ValueError("Condition content differs from protocol")
                path = directory / row["file"]
                inputs[str(path)] = sha256_file(path)
                streams[name] = stack.enter_context(gzip.open(path, "rt", encoding="utf-8"))
                counters[name], lengths[name] = Counter(), []
            for index, source in enumerate(source_records):
                key = f"cmnav.gcml.indexed_full.v1:{seed + index}:1"
                decision_seed = int.from_bytes(hashlib.sha256(key.encode("ascii")).digest()[:8], "big")
                noise = torch.randn((2 * graph.n_states, protocol["candidates"], len(graph.edges)),
                                    generator=torch.Generator(device="cpu").manual_seed(decision_seed), dtype=torch.float32)
                for condition in protocol["conditions"]:
                    name = condition["name"]
                    line = next(streams[name], None)
                    if line is None:
                        raise ValueError("Sampling file has missing tasks")
                    record = json.loads(line)
                    if record["task"] != blocks[name, seed]["tasks"][index]:
                        raise ValueError("Sampling manifest task differs from its raw record")
                    if record["planning"] and record["planning"]["planning"]["noise_base_planning_seed"] != seed + index:
                        raise ValueError("Task-specific planning seed changed")
                    counts, length, error, steps = _audit_plan(record, source, condition, protocol, model, graph, noise, decision_seed)
                    counters[name].update(counts)
                    if length is not None:
                        lengths[name].append(length)
                    max_error, checked_steps = max(max_error, error), checked_steps + steps
            for condition in protocol["conditions"]:
                name = condition["name"]
                row = blocks[name, seed]
                if next(streams[name], None) is not None or len(row["tasks"]) != len(source_records):
                    raise ValueError("Sampling file/manifest has extra tasks")
                if dict(counters[name]) != row["counts"]:
                    raise ValueError("Sampling aggregate counts disagree with candidates")
                summaries.append({"condition": condition, "seed": seed, "tasks": len(source_records),
                                  "counts": dict(counters[name]),
                                  "mean_selected_steps_on_success": float(np.mean(lengths[name])) if lengths[name] else None})
    guaranteed = [r for r in support_checks if r["goal_reachable"] and r["reachable_support_is_acyclic"] and not r["non_goal_terminals"]]
    return {"source": str(directory), "conditions": summaries, "support_audits": support_checks,
            "support_condition_passes": len(guaranteed), "support_tasks": len(support_checks),
            "audited_candidate_routes": sum(r["counts"]["generated_candidates"] for r in summaries),
            "audited_steps": checked_steps, "max_reconstructed_latent_error": max_error,
            "indexed_noise_values_reproduced": True, "goal_check_and_candidate_selection_reaudited": True}
