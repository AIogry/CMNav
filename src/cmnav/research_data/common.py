"""Small shared contracts for privileged research tools."""
from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path

import numpy as np
import yaml

from cmnav.collection import _json, _now, _save, _sha
from cmnav.collection_config import data_path
from cmnav.config import ConfigError, _keys, _number, load_config

PROTOCOL = "oracle_waypoints_v1"
POSITION_TOLERANCE = 1e-5
ANGLE_TOLERANCE = 0.001


def load_config_file(path):
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    _keys(cfg, {"schema_version", "protocol", "purpose", "base_config", "seed",
                "collection", "planning", "execution"}, "research collection")
    if type(cfg["schema_version"]) is not int or cfg["schema_version"] != 1:
        raise ConfigError("Research config schema_version must be 1")
    if cfg["protocol"] != PROTOCOL or cfg["purpose"] != "development":
        raise ConfigError("Only oracle_waypoints_v1 development is supported")
    _number(cfg["seed"], "seed", 0, 2**32 - 1, integer=True)
    groups = {
        "collection": {"trajectories", "actions_per_trajectory", "output_dir", "plan_dir"},
        "planning": {"candidate_count", "candidate_cell_m", "max_landmarks",
                     "landmark_spacing_m", "max_connectors"},
        "execution": {"arrival_radius_m", "scan_turns", "revisit_every", "progress_epsilon_m",
                      "no_progress_actions", "segment_actions", "recovery_turns", "max_selection_failures"},
    }
    for group, keys in groups.items():
        _keys(cfg[group], keys, group)
        for key in keys - {"output_dir", "plan_dir"}:
            _number(cfg[group][key], key, 0 if key == "max_connectors" else 0.00001,
                    integer=not key.endswith("_m"))
    base = load_config(path.parent / cfg["base_config"])
    if base["dataset"]["name"] != "mp3d" or len(base["dataset"]["scene_ids"]) != 1:
        raise ConfigError("Pilot requires one explicit MP3D scene")
    rgbd = base["environment"]["rgbd"]
    if rgbd["normalize_depth"] or rgbd["min_depth"] != 0:
        raise ConfigError("Metric depth with min_depth=0 is required")
    if base["environment"]["turn_angle"] * cfg["execution"]["scan_turns"] != 360:
        raise ConfigError("The pilot scan must comprise a full 360 degrees of actual turns")
    base["seed"] = cfg["seed"]
    base["environment"]["max_episode_steps"] = cfg["collection"]["actions_per_trajectory"]
    cfg["environment_config"] = base
    cfg["project_root"] = base["project_root"]
    cfg["base_config"] = str((path.parent / cfg["base_config"]).resolve())
    for key in ("output_dir", "plan_dir"):
        cfg["collection"][key] = str(data_path(Path(base["project_root"]), cfg["collection"][key]))
    return cfg


def digest(value):
    return hashlib.sha256(_json(value)).hexdigest()


def geometry_digest(pathfinder):
    return hashlib.sha256(np.asarray(pathfinder.build_navmesh_vertices(), dtype="<f4").tobytes()).hexdigest()


def distance(pathfinder, a, b, *, points=False):
    import habitat_sim
    path = habitat_sim.ShortestPath()
    path.requested_start = np.asarray(a, dtype=np.float32)
    path.requested_end = np.asarray(b, dtype=np.float32)
    found = pathfinder.find_path(path)
    if points:
        return [np.asarray(p, dtype=float).tolist() for p in path.points] if found else []
    return float(path.geodesic_distance) if found else math.inf


def quaternion_angle(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cosine = abs(float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))))
    return math.degrees(2 * math.acos(np.clip(cosine, -1, 1)))


def pose_error(a, b):
    return {"position_m": float(np.linalg.norm(np.asarray(a["position"]) - b["position"])),
            "angle_degrees": quaternion_angle(a["rotation_xyzw"], b["rotation_xyzw"])}


def certified(a, b):
    error = pose_error(a, b)
    return error["position_m"] <= POSITION_TOLERANCE and error["angle_degrees"] <= ANGLE_TOLERANCE


def source_state(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    return {"commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--porcelain")),
            "files": {str(p.relative_to(root)): _sha(p)
                      for folder in ("src", "configs") for p in sorted((root / folder).rglob("*"))
                      if p.is_file() and p.suffix in (".py", ".yaml")}}
