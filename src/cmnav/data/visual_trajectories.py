"""Read RGB/action experiences without opening privileged audit records."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cmnav.runtime.artifacts import sha256_file


PRIMITIVE_ACTIONS = {"MOVE_FORWARD": 0, "TURN_LEFT": 1, "TURN_RIGHT": 2}


def read_visual_session(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    frames, transitions, identities, trajectories = [], [], {}, []
    for trajectory_id, entry in enumerate(manifest["trajectories"]):
        root = Path(entry["path"])
        if sha256_file(root / "manifest.json") != entry["manifest_sha256"]:
            raise ValueError("Trajectory manifest no longer matches the sealed delivery")
        observations = [json.loads(line) for line in (root / "observations.jsonl").read_text().splitlines()]
        records = [json.loads(line) for line in (root / "transitions.jsonl").read_text().splitlines()]
        if len(observations) != len(records) + 1 or len(records) != entry["actions"]:
            raise ValueError("Visual trajectory violates action/observation alignment")
        offset = len(frames)
        for index, observation in enumerate(observations):
            if observation["index"] != index:
                raise ValueError("Observation indices are not continuous")
            identities[(entry["trajectory_id"], index)] = offset + index
            frames.append({"trajectory": trajectory_id, "trajectory_id": entry["trajectory_id"], "step": index,
                           "rgb": str(root / observation["rgb"]), "depth": str(root / observation["depth"])})
        for index, row in enumerate(records):
            if row["observation_index"] != index or row["next_observation_index"] != index + 1:
                raise ValueError("Nonconsecutive recorded transition")
            if row["action"] not in PRIMITIVE_ACTIONS:
                raise ValueError("This pilot expects only forward and turn actions")
            transitions.append((offset + index, PRIMITIVE_ACTIONS[row["action"]], offset + index + 1))
        trajectories.append({"id": entry["trajectory_id"], "path": str(root), "offset": offset,
                             "observations": len(observations), "actions": len(records)})
    return {"frames": frames, "transitions": np.asarray(transitions, dtype=np.int64),
            "identities": identities, "trajectories": trajectories,
            "manifest_path": str(manifest_path), "manifest_sha256": sha256_file(manifest_path),
            "information": "RGB_paths_primitive_actions_and_within_trajectory_indices;no_audit_read"}


def causal_history(features, trajectories, transitions, length=4):
    features = np.asarray(features)
    history = np.zeros_like(features)
    action_history = np.zeros((len(features), len(PRIMITIVE_ACTIONS)), dtype=np.float32)
    incoming = {int(target): int(action) for _, action, target in transitions}
    for trajectory in trajectories:
        offset = trajectory["offset"]
        for step in range(trajectory["observations"]):
            node = offset + step
            begin = offset + max(0, step - length)
            history[node] = features[begin:node + 1].mean(axis=0)
            actions = [incoming[index] for index in range(begin + 1, node + 1)]
            if actions:
                action_history[node] = np.bincount(actions, minlength=3) / len(actions)
    norms = np.linalg.norm(history, axis=1, keepdims=True)
    return history / np.maximum(norms, 1e-12), action_history


def cross_trajectory_candidates(features, trajectory_ids, neighbors=10):
    similarity = np.asarray(features) @ np.asarray(features).T
    trajectory_ids = np.asarray(trajectory_ids)
    similarity[trajectory_ids[:, None] == trajectory_ids[None, :]] = -np.inf
    pairs = set()
    for source, scores in enumerate(similarity):
        targets = np.argsort(-scores, kind="stable")[:neighbors]
        for target in targets:
            if np.isfinite(scores[target]):
                pairs.add(tuple(sorted((source, int(target)))))
    return np.asarray(sorted(pairs), dtype=np.int64)
