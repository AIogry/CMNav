"""Seal a development delivery without modifying its completed raw inputs."""
import json
import uuid
from pathlib import Path

from cmnav.collection_config import data_path
from .audit import load_run
from .common import _now, _save, _sha, source_state


def inventory_roots(roots):
    records = []
    for label, directory in sorted(roots.items()):
        root = Path(directory).resolve()
        for path in sorted(root.rglob("*")):
            if path.is_file():
                if not path.resolve().is_relative_to(root):
                    raise ValueError("Frozen inputs may not link outside their declared root")
                records.append({"root": label, "path": str(path.relative_to(root)),
                                "size_bytes": path.stat().st_size, "sha256": _sha(path)})
    return records


def freeze(run, quality_path, suite_path, replay_path, output, version):
    run, dataset, plan, rows, attachments = load_run(run)
    root = Path(plan["config"]["project_root"])
    quality_path, suite_path, replay_path = [Path(p).resolve() for p in (quality_path, suite_path, replay_path)]
    quality, suite, replay = [json.loads(p.read_text()) for p in (quality_path, suite_path, replay_path)]
    run_sha = _sha(run / "dataset.json")
    if quality["run_sha256"] != run_sha or quality["integrity"]["status"] != "passed":
        raise ValueError("Integrity report does not certify this run")
    if not quality["integrity"]["all_frame_arrays_checked"]:
        raise ValueError("Full frame validation is required")
    if suite["input_run_sha256"] != run_sha or replay["suite_sha256"] != _sha(suite_path):
        raise ValueError("Task and replay provenance mismatch")
    for rel, sha in suite["files"].items():
        if _sha(suite_path.parent / rel) != sha:
            raise ValueError("Task artifact changed after certification")
    if replay["status"] != "passed" or not all(x["passed"] for x in replay["tasks"]):
        raise ValueError("This delivery requires physical replay certificates")
    expected_ids = {e["episode_id"] for e in json.loads((suite_path.parent / "mechanism_development.json").read_text())["episodes"]}
    actual_ids = [x["task_id"] for x in replay["tasks"]]
    if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != expected_ids:
        raise ValueError("Replay does not cover each accepted task exactly once")
    output = data_path(root, output)
    if output.exists():
        raise FileExistsError(f"Delivery already exists: {output}")
    stage = output.with_name(".pending_" + output.name + "_" + uuid.uuid4().hex[:8])
    stage.mkdir(parents=True, exist_ok=False)
    roots = {"raw": str(run), "quality": str(quality_path.parent),
             "tasks": str(suite_path.parent), "replay": str(replay_path.parent)}
    inventory = {"roots": roots, "files": inventory_roots(roots)}
    learning = {"schema_version": 1, "dataset_version": version, "purpose": "development",
                "trajectory_schema_version": 1, "observation_fields": ["rgb", "depth"],
                "data_role": "scene_memory_construction", "generic_parameter_training_split": "unassigned",
                "collection_protocol": dataset["protocol"], "collector_uses_privileged_geometry": True,
                "reader": "cmnav.trajectories.TrajectoryReader",
                "trajectories": [{"trajectory_id": item["trajectory_id"], "collection_id": dataset["run_id"],
                                  "scene_id": item["scene_id"], "path": str(run / item["path"]),
                                  "actions": item["actions"], "manifest_sha256": item["manifest_sha256"]}
                                 for item in dataset["trajectories"]]}
    _save(stage / "learning.json", learning)
    _save(stage / "inventory.json", inventory)
    release = {"schema_version": 1, "dataset_version": version, "created_at": _now(), "status": "frozen_development",
               "learning_manifest": str(output / "learning.json"), "roots": roots,
               "quality_report": str(quality_path), "task_suite": str(suite_path), "privileged_replay_report": str(replay_path),
               "scope": "single-scene development; mechanism necessity relative to certified registered experience graph",
               "permissions": {"policy_observations": ["rgb", "depth"], "policy_actions": "recorded actual actions",
                               "additional_training_supervision": "none in default reader",
                               "task_goals": "environment uses task file; method receives protocol A/B/C PointGoal only",
                               "audit_access": "explicit only; do not use anchor identities, world poses, or witnesses as learning inputs"},
               "memory_protocol": "fixed pre-exploration; online/reset or frozen/reset; shared networks and statistics frozen",
               "cost": {"collection_actions": dataset["action_calls_attempted"], "collection_resets": dataset["reset_calls_attempted"],
                        "collection_wall_seconds": dataset["wall_seconds"], "replay_actions": replay["action_calls_attempted"],
                        "replay_resets": replay["reset_calls_attempted"], "replay_wall_seconds": replay["wall_seconds"],
                        "total_simulator_actions": dataset["action_calls_attempted"] + replay["action_calls_attempted"],
                        "total_resets": dataset["reset_calls_attempted"] + replay["reset_calls_attempted"]},
               "task_counts": {"ordinary_development": suite["ordinary"]["selected"], "mechanism_candidates": suite["mechanism"]["candidates"],
                               "mechanism_replay_passed": len(actual_ids)},
               "source": source_state(root)}
    _save(stage / "release.json", release)
    _save(stage / "seal.json", {"algorithm": "sha256", "files": {name: _sha(stage / name)
          for name in ("learning.json", "inventory.json", "release.json")}})
    try:
        verify(stage)
        stage.rename(output)
    except BaseException as exc:
        _save(stage / "failure.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise
    return output / "release.json"


def verify(directory):
    directory = Path(directory).resolve()
    seal = json.loads((directory / "seal.json").read_text())
    if set(seal["files"]) != {"learning.json", "inventory.json", "release.json"}:
        raise ValueError("Unexpected release seal structure")
    for rel, sha in seal["files"].items():
        if _sha(directory / rel) != sha:
            raise ValueError(f"Changed release file: {rel}")
    inventory = json.loads((directory / "inventory.json").read_text())
    if inventory_roots(inventory["roots"]) != inventory["files"]:
        raise ValueError("Frozen artifact inventory changed")
    return {"status": "passed", "sealed_files": len(inventory["files"])}
