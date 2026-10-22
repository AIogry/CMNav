"""Independent integrity, movement, sampled coverage and revisit analysis."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from cmnav.trajectories import TrajectoryReader
from cmnav.collection_config import data_path
from .common import (_now, _save, _sha, certified, distance, pose_error, quaternion_angle,
                     source_state)


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_run(run, *, verify_arrays=False):
    run = Path(run).resolve()
    manifest = json.loads((run / "dataset.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete collection cannot enter a frozen learning set")
    plan = json.loads((run / "audit/plan.json").read_text())
    rows, attachments = {}, []
    for item in manifest["trajectories"]:
        path = (run / item["path"]).resolve()
        if not path.is_relative_to(run / "trajectories"):
            raise ValueError("Trajectory reference escapes run")
        if _sha(path / "manifest.json") != item["manifest_sha256"]:
            raise ValueError("Changed trajectory manifest")
        reader = TrajectoryReader(path)
        if verify_arrays:
            for index in range(len(reader) + 1):
                reader.observation(index)
        tid = item["trajectory_id"]
        truth = jsonl(run / "audit" / (tid + ".jsonl"))
        transitions = jsonl(path / "transitions.jsonl")
        events = jsonl(run / "audit" / (tid + ".events.jsonl"))
        if len(truth) != len(reader) + 1 or [x["observation_index"] for x in truth] != list(range(len(truth))):
            raise ValueError("Truth/observation alignment mismatch")
        attempts = [x for x in events if x["kind"] == "action_attempt"]
        if len(attempts) != len(reader) or any(x["action"] != y["action"] for x, y in zip(attempts, transitions)):
            raise ValueError("Action journal differs from recorded transitions")
        if any(x["observation_index"] != i for i, x in enumerate(attempts)):
            raise ValueError("Action journal index mismatch")
        start = json.loads((run / "audit" / (tid + ".start.json")).read_text())
        if start["attachment"]:
            attachments.append(start["attachment"])
        rows[tid] = {"truth": truth, "transitions": transitions, "events": events, "path": path}
    offsets, elapsed = {}, 0
    for tid, row in rows.items():
        offsets[tid] = elapsed
        elapsed += len(row["transitions"])
    for attachment in attachments:
        src_tid, src_index = attachment["source"]
        dst_tid, dst_index = attachment["destination"]
        if dst_index != 0 or src_tid == dst_tid:
            raise ValueError("Invalid reset attachment")
        a, b = rows[src_tid]["truth"][src_index], rows[dst_tid]["truth"][dst_index]
        if not certified(a, b):
            raise ValueError("Uncertified reset joint; cannot create identity connection")
        attachment["verified_error"] = pose_error(a, b)
        attachment["intervening_recorded_actions"] = offsets[dst_tid] - offsets[src_tid] - src_index
        attachment["rgb_and_depth_identical"] = all(
            _sha(rows[src_tid]["path"] / "frames" / f"{src_index:06d}.{suffix}") ==
            _sha(rows[dst_tid]["path"] / "frames" / f"{dst_index:06d}.{suffix}")
            for suffix in ("rgb.png", "depth.npy"))
    if sum(len(r["transitions"]) for r in rows.values()) != manifest["action_calls_attempted"]:
        raise ValueError("Dataset action accounting mismatch")
    if len(rows) != manifest["reset_calls_attempted"]:
        raise ValueError("Dataset reset accounting mismatch")
    return run, manifest, plan, rows, attachments


def longest_run(values):
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def make_preview(rows, candidates, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    points = np.asarray(candidates)
    ax.scatter(points[:, 0], points[:, 2], s=12, color="#b0b5bb", label="fixed candidate set")
    for tid, row in rows.items():
        positions = np.asarray([x["position"] for x in row["truth"]])
        line, = ax.plot(positions[:, 0], positions[:, 2], linewidth=1.2, alpha=.8, label=tid)
        ax.scatter(*positions[0, [0, 2]], marker="o", color=line.get_color(), s=40)
        ax.scatter(*positions[-1, [0, 2]], marker="x", color=line.get_color(), s=40)
    ax.set(xlabel="World X (m)", ylabel="World Z (m)",
           title="Actual action trajectories: XZ projection\nCircles: resets; crosses: truncations; not area coverage")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(output / "paths.png", dpi=160)
    plt.close(fig)
    frames = []
    for tid, row in rows.items():
        for index in np.unique(np.linspace(0, len(row["truth"]) - 1, 16).astype(int)):
            with Image.open(row["path"] / "frames" / f"{index:06d}.rgb.png") as im:
                canvas = Image.new("RGB", (256, 280), "#152030")
                canvas.paste(im.convert("RGB").resize((256, 256)), (0, 24))
                ImageDraw.Draw(canvas).text((6, 5), f"{tid} / obs {index}", fill="white")
                frames.append(canvas)
    frames[0].save(output / "preview.gif", save_all=True, append_images=frames[1:], duration=200, loop=0)


def audit_run(run, output):
    import habitat_sim
    run, manifest, plan, rows, attachments = load_run(run, verify_arrays=True)
    output = data_path(Path(plan["config"]["project_root"]), output)
    output.mkdir(parents=True, exist_ok=False)
    pf = habitat_sim.PathFinder()
    if _sha(Path(plan["navmesh"])) != plan["fingerprints"][plan["navmesh"]] or not pf.load_nav_mesh(plan["navmesh"]):
        raise ValueError("NavMesh changed or unavailable")
    reports, total_actions, failures, phase_counts = [], Counter(), Counter(), Counter()
    candidates = np.asarray(plan["candidates"])
    seen_candidates = set()
    heading_sets = [set() for _ in candidates]
    per_traj_candidates = {}
    directed_connections, same_traj_revisits = [], []
    all_y = []
    for tid, row in rows.items():
        truth, transitions, events = row["truth"], row["transitions"], row["events"]
        positions = np.asarray([x["position"] for x in truth])
        all_y.extend(positions[:, 1].tolist())
        movement = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        actions = [x["action"] for x in transitions]
        forward = np.asarray([a == "MOVE_FORWARD" for a in actions])
        collisions = np.asarray([bool(x["collisions"]["is_collision"]) for x in truth[1:]])
        counts = Counter(actions)
        total_actions.update(counts)
        phases = Counter(x["phase"] for x in events if x["kind"] == "action_attempt")
        phase_counts.update(phases)
        failures.update(x["reason"] for x in events if x["kind"] == "waypoint_failed")
        reached = [x for x in events if x["kind"] == "waypoint_reached"]
        previous_by_landmark = {}
        for visit in reached:
            waypoint = visit["waypoint_id"]
            if waypoint in previous_by_landmark:
                previous = previous_by_landmark[waypoint]
                same_traj_revisits.append({"trajectory_id": tid, "waypoint_id": waypoint,
                                          "gap_actions": visit["observation_index"] - previous["observation_index"],
                                          "view_angle_difference_degrees": quaternion_angle(
                                              truth[visit["observation_index"]]["rotation_xyzw"],
                                              truth[previous["observation_index"]]["rotation_xyzw"]),
                                          "geodesic_separation_m": distance(pf,
                                              truth[visit["observation_index"]]["position"],
                                              truth[previous["observation_index"]]["position"])})
            previous_by_landmark[waypoint] = visit
        for a, b in zip(reached, reached[1:]):
            directed_connections.append({"source_waypoint": a["waypoint_id"], "destination_waypoint": b["waypoint_id"],
                                         "trajectory_id": tid, "start_index": a["observation_index"], "end_index": b["observation_index"]})
        covered = set()
        for observation, pos in zip(truth, positions):
            q = observation["rotation_xyzw"]
            yaw = (2 * np.arctan2(q[1], q[3])) % (2 * np.pi)
            bucket = int(np.floor((yaw + 1e-6) / (np.pi / 6))) % 12
            for ci in np.flatnonzero(np.linalg.norm(candidates - pos, axis=1) <= .50001):
                if distance(pf, pos, candidates[ci]) <= .5:
                    covered.add(int(ci))
                    heading_sets[ci].add(bucket)
        per_traj_candidates[tid] = covered
        seen_candidates.update(covered)
        reports.append({"trajectory_id": tid, "actions": len(actions), "observations": len(truth),
                        "action_counts": dict(counts), "phase_counts": dict(phases),
                        "actual_path_m": float(sum(movement)), "forward_count": int(sum(forward)),
                        "forward_collisions": int(sum(forward & collisions)),
                        "forward_no_translation": int(sum(forward & (movement <= .001))),
                        "longest_no_translation_all_actions": longest_run(movement <= .001),
                        "longest_consecutive_stalled_forward": longest_run(forward & (movement <= .001)),
                        "waypoint_arrivals": len(reached), "covered_candidates": len(covered)})
    forward = sum(r["forward_count"] for r in reports)
    colliding = sum(r["forward_collisions"] for r in reports)
    stalled = sum(r["forward_no_translation"] for r in reports)
    overlap = []
    ids = list(rows)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            overlap.append({"trajectories": [a, b], "shared_candidate_neighborhoods": len(per_traj_candidates[a] & per_traj_candidates[b])})
    # Every trajectory is a continuous chain; certified reset joints connect
    # these chains. This count is weak connectivity, never directed reachability.
    groups = {tid: {tid} for tid in ids}
    for a in attachments:
        merged = groups[a["source"][0]] | groups[a["destination"][0]]
        for tid in merged:
            groups[tid] = merged
    report = {
        "schema_version": 1, "created_at": _now(), "run": str(run), "run_sha256": _sha(run / "dataset.json"),
        "integrity": {"status": "passed", "complete_trajectories": len(rows), "all_frame_arrays_checked": True,
                      "actions": sum(total_actions.values()), "observations": sum(r["observations"] for r in reports),
                      "reset_joint_certificates": attachments},
        "budget": {"requested_actions": manifest["requested_actions"], "attempted_actions": manifest["action_calls_attempted"],
                   "resets": manifest["reset_calls_attempted"], "action_counts": dict(total_actions),
                   "phase_counts": dict(phase_counts), "waypoint_failures": dict(failures),
                   "wall_seconds": manifest["wall_seconds"],
                   "raw_bytes": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
                   "end_reasons": dict(Counter(x["end_reason"] for x in manifest["trajectories"]))},
        "motion": {"path_m": sum(r["actual_path_m"] for r in reports), "forward_denominator": forward,
                   "forward_collisions": colliding, "forward_collision_fraction": colliding / forward if forward else None,
                   "no_translation_threshold_m": .001, "stalled_forward": stalled,
                   "stalled_forward_fraction": stalled / forward if forward else None,
                   "longest_no_translation_all_actions": max(r["longest_no_translation_all_actions"] for r in reports),
                   "longest_consecutive_stalled_forward": max(r["longest_consecutive_stalled_forward"] for r in reports)},
        "coverage": {"definition": "geodesic distance <= 0.5 m to fixed plan candidates; no area claim",
                     "numerator": len(seen_candidates), "denominator": len(candidates),
                     "fraction": len(seen_candidates) / len(candidates),
                     "unvisited_candidate_indices": sorted(set(range(len(candidates))) - seen_candidates),
                     "candidate_heading_bins_observed": sum(map(len, heading_sets)),
                     "candidate_heading_bins_possible": len(candidates) * 12,
                     "y_range_m": [min(all_y), max(all_y)], "scope": plan["scope"]},
        "relations": {"weak_components": len({frozenset(g) for g in groups.values()}),
                      "certified_cross_trajectory_joints": len(attachments),
                      "planned_landmarks": len(plan["landmarks"]),
                      "landmarks_with_reached_event": sorted({e["waypoint_id"] for row in rows.values()
                                                             for e in row["events"] if e["kind"] == "waypoint_reached"}),
                      "observed_directed_landmark_connections": directed_connections,
                      "same_trajectory_landmark_revisits": same_traj_revisits,
                      "cross_trajectory_candidate_overlap": overlap},
        "trajectories": reports, "source": source_state(Path(plan["config"]["project_root"])),
    }
    _save(output / "quality.json", report)
    make_preview(rows, candidates, output)
    return output / "quality.json"
