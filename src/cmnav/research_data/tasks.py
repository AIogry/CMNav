"""Conditioned mechanism tasks and separate ordinary development episodes."""
from __future__ import annotations

import gzip
import heapq
import itertools
import json
import math
import random
import time
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from cmnav.collection_config import data_path

from .audit import load_run
from .common import (_now, _save, _sha, distance, pose_error,
                     quaternion_angle, source_state)


def experience_graph(rows, attachments):
    graph = defaultdict(list)
    for tid, row in rows.items():
        for i, transition in enumerate(row["transitions"]):
            graph[(tid, i)].append({"to": (tid, i + 1), "source": tid,
                                   "index": i, "action": transition["action"]})
    for attachment in attachments:
        a, b = tuple(attachment["source"]), tuple(attachment["destination"])
        graph[a].append({"to": b, "source": None})
        graph[b].append({"to": a, "source": None})
    return graph


def least_source_route(graph, start, goals):
    """Lexicographic minimum (source runs, real actions), no geometric edges.

    This minimum is relative to the explicitly certified graph. A zero-cost
    reset identity never counts as a move, and cannot create a spatial edge.
    """
    start = tuple(start)
    goals = set(goals)
    counter = itertools.count()
    queue = [(0, 0, next(counter), start, None)]
    best = {(start, None): (0, 0)}
    previous = {}
    while queue:
        runs, actions, _, node, last = heapq.heappop(queue)
        state = (node, last)
        if best[state] != (runs, actions):
            continue
        if node in goals:
            path = []
            while state in previous:
                before, edge = previous[state]
                path.append({"from": before[0], **edge})
                state = before
            return {"source_runs": runs, "actions": actions, "path": list(reversed(path))}
        for edge in graph.get(node, []):
            source = edge["source"]
            next_last = source if source is not None else last
            cost = (runs + int(source is not None and source != last), actions + int(source is not None))
            target = (tuple(edge["to"]), next_last)
            if cost < best.get(target, (math.inf, math.inf)):
                best[target] = cost
                previous[target] = ((node, last), edge)
                heapq.heappush(queue, (*cost, next(counter), target[0], target[1]))
    return None


def near(pf, a, b, radius):
    return float(np.linalg.norm(np.asarray(a) - b)) <= radius + 1e-6 and distance(pf, a, b) < radius


def raw_solution(rows, pf, start_pose, goal, success_radius=.2):
    """Conservatively exclude ordered raw traces under broader start matching."""
    for tid, row in rows.items():
        first_start = None
        for index, state in enumerate(row["truth"]):
            if first_start is None and near(pf, state["position"], start_pose["position"], .25):
                if quaternion_angle(state["rotation_xyzw"], start_pose["rotation_xyzw"]) <= 30:
                    first_start = index
            if first_start is not None and near(pf, state["position"], goal, success_radius):
                return {"trajectory_id": tid, "start_index": first_start, "goal_index": index}
    return None


def ordinary_tasks(plan, count=32, seed=271828):
    dataset = plan["config"]["environment_config"]["dataset"]
    if dataset["split"] != "train":
        raise ValueError("Development task sampling is restricted to official train")
    source = Path(dataset["episodes_path"]).parent / "content" / (plan["scene_id"] + ".json.gz")
    with gzip.open(source, "rt") as stream:
        population = json.load(stream)["episodes"]
    candidates = random.Random(seed).sample(population, min(len(population), count * 4))
    selected, rejected, examined = [], [], 0
    for episode in candidates:
        examined += 1
        duplicate = next((e for e in selected if e["episode_id"] == episode["episode_id"] or (
            np.linalg.norm(np.asarray(e["start_position"]) - episode["start_position"]) <= .25
            and quaternion_angle(e["start_rotation"], episode["start_rotation"]) <= 30
            and np.linalg.norm(np.asarray(e["goals"][0]["position"]) - episode["goals"][0]["position"]) <= .25)), None)
        if duplicate is not None:
            rejected.append({"episode_id": episode["episode_id"], "reason": "duplicate_or_near_duplicate",
                             "matches_episode_id": duplicate["episode_id"]})
            continue
        selected.append(episode)
        if len(selected) == count:
            break
    return {"episodes": selected}, {"name": "official_train_development", "seed": seed,
        "source": str(source), "sha256": _sha(source), "population": len(population),
        "sampled_candidates": len(candidates), "examined": examined, "selected": len(selected),
        "rejected": rejected, "coverage_filter": False,
        "near_duplicate_rule": "start/goal Euclidean <=0.25m and start quaternion angle <=30deg",
        "scope": "development only; reserve these IDs and nearby definitions from future final evaluation"}


def create_tasks(run, output):
    import habitat_sim
    run, manifest, plan, rows, attachments = load_run(run)
    output = data_path(Path(plan["config"]["project_root"]), output)
    output.mkdir(parents=True, exist_ok=False)
    pf = habitat_sim.PathFinder()
    if _sha(Path(plan["navmesh"])) != plan["fingerprints"][plan["navmesh"]] or not pf.load_nav_mesh(plan["navmesh"]):
        raise ValueError("NavMesh changed or unavailable")
    graph = experience_graph(rows, attachments)
    accepted, evidence, screened = [], {}, []
    for source_tid in rows:
        start = (source_tid, 0)
        start_pose = rows[source_tid]["truth"][0]
        for goal_tid, goal_row in rows.items():
            if goal_tid == source_tid:
                continue
            target = goal_row["truth"][-1]["position"]
            record = {"start": list(start), "goal_reference": [goal_tid, len(goal_row["transitions"])]}
            d = distance(pf, start_pose["position"], target)
            if not math.isfinite(d) or d < 1:
                screened.append({**record, "reason": "unreachable_or_under_1m"})
                continue
            existing = raw_solution(rows, pf, start_pose, target)
            if existing:
                screened.append({**record, "reason": "ordered_raw_experience_exists", "raw_witness": existing})
                continue
            goals = {(tid, i) for tid, row in rows.items() for i, state in enumerate(row["truth"])
                     if near(pf, state["position"], target, .2)}
            solution = least_source_route(graph, start, goals)
            if not solution or solution["source_runs"] < 2:
                screened.append({**record, "reason": "no_multi_source_certificate"})
                continue
            if solution["actions"] + 1 > 500:
                screened.append({**record, "reason": "least_source_witness_exceeds_500_including_stop"})
                continue
            duplicate = any(near(pf, start_pose["position"], e["start_position"], .25)
                            and quaternion_angle(start_pose["rotation_xyzw"], e["start_rotation"]) <= 30
                            and near(pf, target, e["goals"][0]["position"], .25) for e in accepted)
            if duplicate:
                screened.append({**record, "reason": "near_duplicate_accepted_task"})
                continue
            task_id = f"mechanism-dev-{len(accepted):04d}"
            accepted.append({"episode_id": task_id, "scene_id": plan["scene_asset"],
                             "start_position": start_pose["position"], "start_rotation": start_pose["rotation_xyzw"],
                             "goals": [{"position": target, "radius": .2}]})
            evidence[task_id] = {**record, **solution, "geodesic_distance_m": d,
                                 "distinct_sources_in_witness": sorted({e["source"] for e in solution["path"] if e["source"]}),
                                 "identity_joints_in_witness": sum(e["source"] is None for e in solution["path"]),
                                 "label": "registered_graph_multi_source_and_raw_trace_excluded",
                                 "physical_replay_status": "pending"}
            screened.append({**record, "reason": "accepted_pending_replay", "task_id": task_id})
    ordinary, ordinary_info = ordinary_tasks(plan)
    _save(output / "ordinary_development.json", ordinary)
    _save(output / "mechanism_development.json", {"episodes": accepted})
    _save(output / "audit/mechanism_evidence.json", evidence)
    _save(output / "audit/screening.json", screened)
    suite = {"schema_version": 1, "created_at": _now(), "purpose": "development", "run": str(run),
             "input_run_sha256": _sha(run / "dataset.json"), "ordinary": ordinary_info,
             "mechanism": {"candidates": len(screened), "accepted": len(accepted),
                           "rejection_counts": dict(__import__("collections").Counter(x["reason"] for x in screened)),
                           "success_distance_m": .2, "action_budget_including_stop": 500,
                           "claim_scope": "necessity is relative to registered graph, not all possible visual associations",
                           "goal_matching": "geodesic <0.2m, any orientation", "raw_start_matching": "geodesic <0.25m, angle <=30deg",
                           "experience_graph_edges": "real transitions and certified same-pose reset identities only"},
             "permissions": "task positions to environment; PointGoal only to policy; evidence is privileged audit only",
             "source": source_state(Path(plan["config"]["project_root"])),
             "files": {str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob("*.json"))}}
    _save(output / "suite.json", suite)
    return output / "suite.json"


def replay_tasks(suite_path, output):
    from habitat.tasks.nav.nav import NavigationEpisode, NavigationGoal
    from cmnav.envs.habitat_env import HabitatEnvironment
    suite_path = Path(suite_path).resolve()
    suite = json.loads(suite_path.read_text())
    for rel, sha in suite["files"].items():
        if _sha(suite_path.parent / rel) != sha:
            raise ValueError("Task suite changed")
    run, manifest, plan, rows, attachments = load_run(suite["run"])
    if _sha(run / "dataset.json") != suite["input_run_sha256"]:
        raise ValueError("Input collection changed")
    for path, sha in plan["fingerprints"].items():
        if _sha(Path(path)) != sha:
            raise ValueError(f"Changed replay asset: {path}")
    task_definitions = json.loads((suite_path.parent / "mechanism_development.json").read_text())["episodes"]
    evidence = json.loads((suite_path.parent / "audit/mechanism_evidence.json").read_text())
    output = data_path(Path(plan["config"]["project_root"]), output)
    output.mkdir(parents=True, exist_ok=False)
    results = {"created_at": _now(), "suite": str(suite_path), "suite_sha256": _sha(suite_path),
               "status": "running", "tasks": [], "action_calls_attempted": 0, "reset_calls_attempted": 0,
               "permission": "privileged evidence replay; NOT training or pre-exploration data",
               "source": source_state(Path(plan["config"]["project_root"]))}
    _save(output / "replay.json", results)
    if not task_definitions:
        results["status"] = "no_accepted_tasks"
        _save(output / "replay.json", results)
        return output / "replay.json"
    episodes = [NavigationEpisode(episode_id=t["episode_id"], scene_id=t["scene_id"],
                                 start_position=t["start_position"], start_rotation=t["start_rotation"],
                                 goals=[NavigationGoal(position=t["goals"][0]["position"], radius=.2)]) for t in task_definitions]
    config = deepcopy(plan["config"]["environment_config"])
    config["environment"]["max_episode_steps"] = 500
    env, started = None, time.monotonic()
    try:
        env = HabitatEnvironment(config, episodes=episodes)
        _save(output / "habitat_config.json", env.resolved_config())
        for task in task_definitions:
            tid = task["episode_id"]
            results["reset_calls_attempted"] += 1
            observation = env.reset()
            # Verify task input really is the fixed PointGoal interface.
            if set(observation) != {"rgb", "depth", "pointgoal"}:
                raise RuntimeError("Unexpected replay policy observation fields")
            certificate = evidence[tid]
            executed = []
            max_position_error = max_angle_error = 0.0
            with (output / (tid + ".jsonl")).open("x") as stream:
                for edge in certificate["path"]:
                    if edge["source"] is None:
                        continue
                    results["action_calls_attempted"] += 1
                    env.step(edge["action"])
                    truth = env.audit()
                    target_tid, target_index = edge["to"]
                    error = pose_error(truth, rows[target_tid]["truth"][target_index])
                    max_position_error = max(max_position_error, error["position_m"])
                    max_angle_error = max(max_angle_error, error["angle_degrees"])
                    executed.append(edge["action"])
                    stream.write(json.dumps({"action_index": len(executed) - 1, "action": edge["action"],
                                             "source": [edge["source"], edge["index"]], "error": error, **truth}) + "\n")
                results["action_calls_attempted"] += 1
                env.step("STOP")
                stream.write(json.dumps({"action_index": len(executed), "action": "STOP", **env.audit()}) + "\n")
            metrics = env.metrics()
            passed = bool(metrics["success"]) and max_position_error <= .001 and max_angle_error <= .01
            results["tasks"].append({"task_id": tid, "passed": passed, "actions_including_stop": len(executed) + 1,
                                     "max_position_error_m": max_position_error, "max_angle_error_degrees": max_angle_error,
                                     "metrics": metrics})
            _save(output / "replay.json", results)
        results["status"] = "passed" if all(t["passed"] for t in results["tasks"]) else "failed_certificates"
    except BaseException as exc:
        results["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        results["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if env:
            env.close()
        results["wall_seconds"] = time.monotonic() - started
        _save(output / "replay.json", results)
    return output / "replay.json"
