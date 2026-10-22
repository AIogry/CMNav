"""Oracle-assisted collection with real actions and certified reset origins."""
from __future__ import annotations

import json
import math
import time
import uuid
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

import numpy as np

from cmnav.envs.exploration_env import ExplorationEnvironment
from cmnav.runner import _versions
from cmnav.trajectories import TrajectoryWriter
from .common import (_now, _save, _sha, certified, digest, distance,
                     geometry_digest, pose_error, source_state)


def create_plan(cfg):
    import habitat_sim
    started = time.monotonic()
    dataset = cfg["environment_config"]["dataset"]
    scene = dataset["scene_ids"][0]
    asset = Path(dataset["scenes_dir"]) / "mp3d" / scene / (scene + ".glb")
    navmesh = asset.with_suffix(".navmesh")
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(navmesh)):
        raise ValueError(f"Cannot load {navmesh}")
    pf.seed(cfg["seed"])
    areas = [float(pf.island_area(i)) for i in range(pf.num_islands)]
    island = int(np.argmax(areas))
    params = cfg["planning"]
    candidates, cells = [], set()
    invalid = 0
    for _ in range(params["candidate_count"]):
        p = np.asarray(pf.get_random_navigable_point(island_index=island), dtype=float)
        if not np.isfinite(p).all():
            invalid += 1
            continue
        cell = tuple(np.floor(p / params["candidate_cell_m"]).astype(int))
        if cell not in cells:
            candidates.append(p.tolist())
            cells.add(cell)
    if len(candidates) < 2:
        raise ValueError("Insufficient navigation candidates")
    landmarks = [{"id": 0, "position": candidates[0], "kind": "dispersed"}]
    nearest = np.full(len(candidates), math.inf)
    while len(landmarks) < params["max_landmarks"]:
        last = landmarks[-1]["position"]
        nearest = np.minimum(nearest, [distance(pf, last, p) for p in candidates])
        index = int(np.argmax(nearest))
        if nearest[index] < params["landmark_spacing_m"]:
            break
        if not np.isfinite(nearest[index]):
            raise ValueError("Selected island contained unreachable candidates")
        landmarks.append({"id": len(landmarks), "position": candidates[index], "kind": "dispersed"})
    dispersed = list(landmarks)
    for index in range(1, len(dispersed)):
        if len(landmarks) - len(dispersed) >= params["max_connectors"]:
            break
        p = dispersed[index]["position"]
        parent = min(dispersed[:index], key=lambda x: distance(pf, p, x["position"]))
        path = distance(pf, p, parent["position"], points=True)
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        half, cumulative = float(sum(lengths)) / 2, 0.0
        midpoint = None
        for j, length in enumerate(lengths):
            if length > 0 and cumulative + length >= half:
                midpoint = np.asarray(path[j]) + (half - cumulative) / length * (np.asarray(path[j + 1]) - path[j])
                break
            cumulative += float(length)
        if midpoint is None:
            continue
        midpoint = np.asarray(pf.snap_point(midpoint, island_index=island), dtype=float)
        if np.isfinite(midpoint).all() and min(distance(pf, midpoint, x["position"]) for x in landmarks) >= 0.5:
            landmarks.append({"id": len(landmarks), "position": midpoint.tolist(), "kind": "geometric_connector"})
    yaw = float(np.random.default_rng(cfg["seed"]).integers(12)) * math.pi / 6
    assets = [p for p in asset.parent.iterdir() if p.is_file() and p.suffix in (".glb", ".navmesh", ".house", ".ply")]
    if dataset.get("scene_dataset_config"):
        assets.append(Path(dataset["scene_dataset_config"]))
    plan = {
        "schema_version": 1, "protocol": cfg["protocol"], "purpose": cfg["purpose"],
        "created_at": _now(), "config_sha256": digest(cfg), "config": cfg,
        "scene_id": scene, "scene_asset": str(asset), "navmesh": str(navmesh),
        "fingerprints": {str(p): _sha(p) for p in sorted(assets)},
        "geometry_sha256": geometry_digest(pf),
        "scope": {"island_index": island, "island_areas_m2": areas,
                  "excluded_islands": [i for i in range(len(areas)) if i != island],
                  "requested_candidate_draws": params["candidate_count"], "invalid_draws": invalid,
                  "unique_candidate_count": len(candidates),
                  "coverage_denominator": "fixed sampled, 3D-cell-deduplicated candidates in selected island"},
        "candidates": candidates, "landmarks": landmarks,
        "root_pose": {"position": landmarks[0]["position"],
                      "rotation_xyzw": [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]},
        "permissions": {"collector": ["rgb", "depth", "actions", "navmesh", "pose", "geodesic_distance"],
                        "learning_observation": ["rgb", "depth"], "evaluation_targets_read": False,
                        "semantic_annotations_used_for_planning": False},
        "source": source_state(Path(cfg["project_root"])),
        "wall_seconds": time.monotonic() - started,
    }
    path = Path(cfg["collection"]["plan_dir"]) / (uuid.uuid4().hex + ".json")
    _save(path, plan)
    return path


class OracleEnvironment(ExplorationEnvironment):
    """Explicitly privileged adapter, pinned to the local Habitat 0.3.3 wrapper.

    Private backend access is confined here; the original visual-only adapter
    and its observation contract remain unchanged.
    """

    @property
    def simulator(self):
        return self._backend._env.sim


def make_start(plan, pose, trajectory_id):
    return {"trajectory_id": trajectory_id, "scene_id": plan["scene_asset"],
            "source_episode_id": "geometry:" + trajectory_id,
            "start_position": pose["position"], "start_rotation": pose["rotation_xyzw"]}


def choose_origin(anchors, visits, landmarks, pf):
    # Prefer internal observed states; this creates incoming AND outgoing
    # evidence at a joint, unlike several excursions starting only at a root.
    candidates = anchors[1:] or anchors
    underexplored = [x for x in landmarks if visits[x["id"]] == min(visits)]
    return min(candidates, key=lambda a: (
        a["reset_uses"],
        min(distance(pf, a["pose"]["position"], x["position"]) for x in underexplored),
        a["id"],
    ))


def choose_target(pf, position, landmarks, visits, excluded, arrivals, revisit_every, radius):
    possible = []
    for landmark in landmarks:
        d = distance(pf, position, landmark["position"])
        if landmark["id"] not in excluded and math.isfinite(d) and d > radius:
            possible.append((landmark, d))
    revisit = arrivals > 0 and arrivals % revisit_every == 0
    revisits = [(p, d) for p, d in possible if visits[p["id"]] > 0]
    pool = revisits if revisit and revisits else possible
    if not pool:
        return None
    return min(pool, key=lambda x: (visits[x[0]["id"]], x[1], x[0]["id"]))[0]


def collect(cfg, plan_path):
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    from habitat_sim.errors import GreedyFollowerError
    import habitat_sim

    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    if plan["config_sha256"] != digest(cfg):
        raise ValueError("Plan/config mismatch")
    for path, sha in plan["fingerprints"].items():
        if _sha(Path(path)) != sha:
            raise ValueError(f"Changed input: {path}")
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(plan["navmesh"]):
        raise ValueError("Cannot load planned NavMesh")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    directory = Path(cfg["collection"]["output_dir"]) / run_id
    directory.mkdir(parents=True, exist_ok=False)
    audit = directory / "audit"
    _save(audit / "plan.json", plan)
    _save(audit / "runtime.json", _versions())
    _save(audit / "dependencies.json", {d.metadata["Name"]: d.version for d in distributions()})
    _save(audit / "source.json", source_state(Path(cfg["project_root"])))
    manifest = {"schema_version": 1, "run_id": run_id, "status": "collecting", "started_at": _now(),
                "protocol": cfg["protocol"], "purpose": "development", "plan_sha256": _sha(plan_path),
                "requested_actions": cfg["collection"]["trajectories"] * cfg["collection"]["actions_per_trajectory"],
                "action_calls_attempted": 0, "reset_calls_attempted": 0, "trajectories": [],
                "data_roles": {"scene_memory": "all completed trajectories", "generic_parameter_training": "unassigned",
                               "navigation_tasks": "separate development manifests"}}
    _save(directory / "dataset.json", manifest)
    started, anchors = time.monotonic(), []
    visits = [0] * len(plan["landmarks"])
    writer = env = None
    try:
        for ti in range(cfg["collection"]["trajectories"]):
            tid = f"traj_{ti:06d}"
            origin = choose_origin(anchors, visits, plan["landmarks"], pf) if anchors else None
            pose = deepcopy(origin["pose"] if origin else plan["root_pose"])
            start = make_start(plan, pose, tid)
            env = OracleEnvironment(cfg["environment_config"], [start])
            manifest["reset_calls_attempted"] += 1
            observation = env.reset()
            truth = env.audit()
            if geometry_digest(env.simulator.pathfinder) != plan["geometry_sha256"]:
                raise RuntimeError("Runtime NavMesh differs from planning mesh")
            if not certified(pose, truth):
                raise RuntimeError("Reset did not reproduce planned physical state")
            _save(audit / "habitat_config.json", env.resolved_config())
            attachment = None
            if origin:
                origin["reset_uses"] += 1
                attachment = {"source": origin["source"], "destination": [tid, 0],
                              "error": pose_error(origin["pose"], truth)}
            else:
                anchors.append({"id": 0, "landmark_id": 0, "source": [tid, 0],
                                "pose": truth, "reset_uses": 1})
                visits[0] += 1
            _save(audit / f"{tid}.start.json", {"start": start, "attachment": attachment})
            metadata = {"trajectory_id": tid, "scene_id": plan["scene_id"], "collection_id": run_id,
                        "collection_protocol": cfg["protocol"], "purpose": "development",
                        "collector": "Habitat ShortestPathFollower with privileged geometry",
                        "plan_sha256": manifest["plan_sha256"], "seed": cfg["seed"],
                        "sensor_spec": cfg["environment_config"]["environment"]["rgbd"],
                        "action_spec": {"forward_step_m": cfg["environment_config"]["environment"]["forward_step_size"],
                                        "turn_angle_degrees": cfg["environment_config"]["environment"]["turn_angle"]},
                        "coordinate_convention": "body x right, y up, -z forward; camera translated +sensor_height on y",
                        "depth_interpretation": "unnormalized metres; zero unknown; max_depth may be saturated"}
            destination = directory / "trajectories" / tid
            writer = TrajectoryWriter(destination, metadata)
            writer.start(observation)
            params = cfg["execution"]
            follower = ShortestPathFollower(env.simulator, params["arrival_radius_m"], return_one_hot=False, stop_on_error=False)
            queue = deque([("TURN_LEFT", "scan")] * params["scan_turns"])
            target, excluded, pending = None, set(), None
            count = arrivals = selections_failed = segment_steps = stale = 0
            best_distance = math.inf
            end_reason = "collector_budget"
            with (audit / f"{tid}.jsonl").open("x") as truth_log, (audit / f"{tid}.events.jsonl").open("x") as events:
                def log_truth(index, state):
                    truth_log.write(json.dumps({"observation_index": index, **state}, allow_nan=False) + "\n")
                    truth_log.flush()

                def event(kind, **details):
                    events.write(json.dumps({"observation_index": count, "kind": kind, **details}, allow_nan=False) + "\n")
                    events.flush()

                def fail_target(reason):
                    nonlocal target, selections_failed, follower
                    event("waypoint_failed", waypoint_id=target["id"] if target else None, reason=reason)
                    if target:
                        excluded.add(target["id"])
                    target = None
                    selections_failed += 1
                    queue.extend([("TURN_LEFT", "recovery")] * params["recovery_turns"])
                    follower = ShortestPathFollower(env.simulator, params["arrival_radius_m"], return_one_hot=False, stop_on_error=False)

                log_truth(0, truth)
                event("reset", attachment=attachment)
                while count < cfg["collection"]["actions_per_trajectory"]:
                    if selections_failed >= params["max_selection_failures"]:
                        end_reason = "selection_failures_exhausted"
                        break
                    if queue:
                        action, phase = queue.popleft()
                    else:
                        if target is None:
                            target = choose_target(pf, truth["position"], plan["landmarks"], visits, excluded,
                                                   arrivals, params["revisit_every"], params["arrival_radius_m"])
                            if target is None:
                                end_reason = "waypoints_exhausted"
                                break
                            segment_steps = stale = 0
                            best_distance = distance(pf, truth["position"], target["position"])
                            event("waypoint_selected", waypoint_id=target["id"], distance_m=best_distance)
                        current_distance = distance(pf, truth["position"], target["position"])
                        if current_distance <= params["arrival_radius_m"]:
                            event("waypoint_reached", waypoint_id=target["id"], distance_m=current_distance)
                            visits[target["id"]] += 1
                            arrivals += 1
                            selections_failed = 0
                            if not any(a["landmark_id"] == target["id"] for a in anchors):
                                anchors.append({"id": len(anchors), "landmark_id": target["id"],
                                                "source": [tid, count], "pose": deepcopy(truth), "reset_uses": 0})
                            target = None
                            queue.extend([("TURN_LEFT", "scan")] * params["scan_turns"])
                            continue
                        if current_distance < best_distance - params["progress_epsilon_m"]:
                            best_distance, stale = current_distance, 0
                        if stale >= params["no_progress_actions"] or segment_steps >= params["segment_actions"]:
                            fail_target("no_progress" if stale >= params["no_progress_actions"] else "segment_budget")
                            continue
                        try:
                            raw_action = follower.get_next_action(target["position"])
                        except GreedyFollowerError:
                            fail_target("follower_error")
                            continue
                        action = {1: "MOVE_FORWARD", 2: "TURN_LEFT", 3: "TURN_RIGHT"}.get(raw_action)
                        if action is None:
                            fail_target("follower_stop_outside_radius" if raw_action == 0 else "invalid_follower_action")
                            continue
                        phase = "navigate"
                        stale += 1
                        segment_steps += 1
                    if pending is not None:
                        writer.append(*pending)
                        pending = None
                    manifest["action_calls_attempted"] += 1
                    # The operation journal distinguishes attempted calls without
                    # a returned successor from completed transitions on failure.
                    event("action_attempt", action=action, phase=phase)
                    observation = env.step(action)
                    count += 1
                    truth = env.audit()
                    log_truth(count, truth)
                    pending = (action, observation)
                    if env.episode_over:
                        raise RuntimeError("Exploration environment ended before collector boundary")
                    if count == cfg["collection"]["actions_per_trajectory"] // 2:
                        anchors.append({"id": len(anchors), "landmark_id": None,
                                        "source": [tid, count], "pose": deepcopy(truth), "reset_uses": 0})
                if pending is None:
                    raise RuntimeError("No complete action available for trajectory boundary")
                writer.append(*pending, truncated=True, end_reason=end_reason)
                writer.finish()
                event("trajectory_finished", actions=count, end_reason=end_reason)
            writer = None
            env.close()
            env = None
            manifest["trajectories"].append({"trajectory_id": tid, "scene_id": plan["scene_id"],
                                             "path": str(destination.relative_to(directory)), "actions": count,
                                             "end_reason": end_reason,
                                             "manifest_sha256": _sha(destination / "manifest.json")})
            _save(audit / "anchors.json", anchors)
            _save(directory / "dataset.json", manifest)
            print(json.dumps({"trajectory": tid, "actions": count, "end_reason": end_reason}), flush=True)
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        if writer:
            writer.abort(manifest["error"])
        raise
    finally:
        try:
            if env:
                env.close()
        finally:
            manifest["finished_at"] = _now()
            manifest["wall_seconds"] = time.monotonic() - started
            _save(directory / "dataset.json", manifest)
            print("RUN_DIRECTORY=" + str(directory), flush=True)
    return directory
