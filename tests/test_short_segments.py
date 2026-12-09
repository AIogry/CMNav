"""Tests for CMNav short-trajectory-segment extraction and verification."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cmnav.research_data.short_segments import (
    PRESETS,
    extract_short_segments,
    verify_short_segments,
)
from cmnav.trajectories import TrajectoryReader, TrajectoryWriter


def _make_obs(step: int, seed_val: int = 0) -> dict[str, np.ndarray]:
    rgb = np.full((8, 8, 3), (step * 7 + seed_val) % 256, dtype=np.uint8)
    depth = np.full((8, 8), float(step + 1) * 0.25, dtype=np.float32)
    return {"rgb": rgb, "depth": depth}


def _write_synthetic_trajectory(
    directory: Path,
    trajectory_id: str,
    scene_id: str,
    actions: list[str],
    *,
    collection_id: str = "run_test_001",
    seed_val: int = 0,
) -> Path:
    writer = TrajectoryWriter(
        directory,
        {"trajectory_id": trajectory_id, "scene_id": scene_id, "collection_id": collection_id},
    )
    writer.start(_make_obs(0, seed_val))
    for index, action in enumerate(actions):
        is_last = index == len(actions) - 1
        if is_last:
            if action == "STOP":
                writer.append(action, _make_obs(index + 1, seed_val), terminated=True, end_reason="stopped")
            else:
                writer.append(action, _make_obs(index + 1, seed_val), truncated=True, end_reason="budget")
        else:
            writer.append(action, _make_obs(index + 1, seed_val))
    writer.finish()
    return directory


def _write_synthetic_delivery(root: Path) -> Path:
    """Create a realistic CMNav learning.json with 3 trajectories across 2 scenes."""
    trajs_root = root / "raw" / "trajectories"
    trajs_root.mkdir(parents=True)
    # traj_0: 16 actions — first 8 are pure scan turns, next 8 are mostly forward
    t0_actions = ["TURN_LEFT"] * 8 + ["MOVE_FORWARD", "MOVE_FORWARD", "TURN_RIGHT", "MOVE_FORWARD"] * 2
    # traj_1: 20 actions — all forward/mixed
    t1_actions = ["MOVE_FORWARD", "TURN_LEFT", "MOVE_FORWARD", "MOVE_FORWARD"] * 5
    # traj_2: 16 actions in another scene
    t2_actions = ["MOVE_FORWARD"] * 12 + ["TURN_RIGHT"] * 4

    specs = [
        ("traj_000", "17DRP5sb8fy", t0_actions, 1),
        ("traj_001", "17DRP5sb8fy", t1_actions, 2),
        ("traj_002", "pRbA3pwrgk9", t2_actions, 3),
    ]
    learning_entries = []
    for tid, scene_id, actions, sv in specs:
        tdir = _write_synthetic_trajectory(trajs_root / tid, tid, scene_id, actions, seed_val=sv)
        sha = hashlib.sha256((tdir / "manifest.json").read_bytes()).hexdigest()
        learning_entries.append({
            "trajectory_id": tid,
            "collection_id": "run_test_001",
            "scene_id": scene_id,
            "path": str(tdir),
            "actions": len(actions),
            "manifest_sha256": sha,
        })

    delivery_dir = root / "delivery"
    delivery_dir.mkdir(parents=True)
    learning_path = delivery_dir / "learning.json"
    learning_path.write_text(
        json.dumps({
            "schema_version": 1,
            "dataset_version": "synthetic_dev_v1",
            "purpose": "development",
            "trajectory_schema_version": 1,
            "observation_fields": ["rgb", "depth"],
            "data_role": "scene_memory_construction",
            "collection_protocol": "oracle_waypoints_v1",
            "reader": "cmnav.trajectories.TrajectoryReader",
            "trajectories": learning_entries,
        }, indent=2),
        encoding="utf-8",
    )
    return learning_path


def test_extract_raw_non_overlapping_preserves_frames_and_schema(tmp_path: Path):
    learning_path = _write_synthetic_delivery(tmp_path / "src")
    out_dir = tmp_path / "out_short8_raw"

    result = extract_short_segments(
        learning_path,
        out_dir,
        dataset_version="synthetic_short8_raw",
        length=8,
        stride=8,
    )
    assert result["status"] == "passed"
    # traj_0 (16 -> 2), traj_1 (20 -> 2), traj_2 (16 -> 2) => 6 segments
    assert result["accepted_segments"] == 6
    assert result["rejected_windows"] == 0

    learning = json.loads((out_dir / "delivery/learning.json").read_text(encoding="utf-8"))
    assert learning["trajectory_schema_version"] == 1
    assert learning["observation_fields"] == ["rgb", "depth"]
    assert len(learning["trajectories"]) == 6

    # Check pixel-exact alignment with original trajectory 0, second window [8..16]
    orig_reader = TrajectoryReader(tmp_path / "src/raw/trajectories/traj_000")
    seg_entry = learning["trajectories"][1]
    assert seg_entry["source_trajectory_id"] == "traj_000"
    assert seg_entry["source_start_action"] == 8
    assert seg_entry["source_end_action"] == 16

    seg_reader = TrajectoryReader(Path(seg_entry["path"]))
    assert len(seg_reader) == 8
    assert seg_reader.summary["observation_count"] == 9
    assert seg_reader.metadata["truncated"] is True
    assert seg_reader.metadata["terminated"] is False
    assert seg_reader.metadata["end_reason"] == "short_segment_window"
    for offset in range(9):
        orig_obs = orig_reader.observation(8 + offset)
        seg_obs = seg_reader.observation(offset)
        assert np.array_equal(orig_obs["rgb"], seg_obs["rgb"])
        assert np.array_equal(orig_obs["depth"], seg_obs["depth"])


def test_motion_filter_rejects_pure_scan_window(tmp_path: Path):
    learning_path = _write_synthetic_delivery(tmp_path / "src")
    out_dir = tmp_path / "out_short8_motion"

    result = extract_short_segments(
        learning_path,
        out_dir,
        dataset_version="synthetic_short8_motion",
        length=8,
        stride=8,
        min_forward_actions=1,
        max_turn_ratio=0.75,
    )
    # traj_0 first window [0..8] is 8 TURN_LEFT -> rejected! Other 5 windows pass.
    assert result["accepted_segments"] == 5
    assert result["rejected_windows"] == 1

    seg_index = json.loads((out_dir / "delivery/segments_index.json").read_text(encoding="utf-8"))
    assert len(seg_index["rejected"]) == 1
    assert seg_index["rejected"][0]["source_trajectory_id"] == "traj_000"
    assert seg_index["rejected"][0]["source_start_action"] == 0
    assert any("forward_actions_below_min" in r for r in seg_index["rejected"][0]["reasons"])


def test_split_by_trajectory_prevents_source_leakage(tmp_path: Path):
    learning_path = _write_synthetic_delivery(tmp_path / "src")
    out_dir = tmp_path / "out_split"

    extract_short_segments(
        learning_path,
        out_dir,
        dataset_version="synthetic_split",
        length=4,
        stride=2,  # overlapping windows!
        split_by="trajectory",
        val_ratio=0.33,
        test_ratio=0.33,
        seed=42,
    )
    learning = json.loads((out_dir / "delivery/learning.json").read_text(encoding="utf-8"))
    source_splits: dict[str, set[str]] = {}
    for item in learning["trajectories"]:
        source_splits.setdefault(item["source_trajectory_id"], set()).add(item["split"])
    # Every source trajectory must appear in strictly ONE split despite overlapping windows
    for tid, splits in source_splits.items():
        assert len(splits) == 1, f"Leakage detected for {tid}: {splits}"


def test_tamper_detection_fails_verification(tmp_path: Path):
    learning_path = _write_synthetic_delivery(tmp_path / "src")
    out_dir = tmp_path / "out_tamper"
    extract_short_segments(learning_path, out_dir, dataset_version="synthetic_tamper", length=8)

    # Verify clean passes
    assert verify_short_segments(out_dir, verify_arrays=True)["status"] == "passed"

    # Tamper with summary.json -> seal check must fail
    summary_path = out_dir / "delivery/summary.json"
    summary_path.write_text(summary_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Sealed delivery file modified"):
        verify_short_segments(out_dir)


def test_session_catalog_with_remap_and_consumer_script(tmp_path: Path):
    learning_path = _write_synthetic_delivery(tmp_path / "local_data")
    # Simulate Linux server absolute path in catalog that gets remapped locally
    fake_server_learning = "/home/eai/Navigation/CMNav/.worktrees/proto-data/delivery/learning.json"
    catalog_path = tmp_path / "index.json"
    catalog_path.write_text(
        json.dumps({
            "kind": "session_catalog",
            "schema_version": 1,
            "sessions": [{
                "session_key": "batch::sess_0",
                "seed": 104759,
                "learning_manifest": fake_server_learning,
            }],
        }),
        encoding="utf-8",
    )
    out_suite = tmp_path / "suite_out"
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts/extract_short_segments.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--input", str(catalog_path),
            "--output", str(out_suite),
            "--presets", "short8_raw,short8_motion",
            "--remap-prefix", f"/home/eai/Navigation/CMNav/.worktrees/proto-data={tmp_path / 'local_data'}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "passed"
    assert len(payload["datasets"]) == 2

    # Verify existing CMNav read_research_delivery.py can directly consume our output learning.json!
    consumer_script = repo_root / "scripts/read_research_delivery.py"
    consumer_proc = subprocess.run(
        [
            sys.executable,
            str(consumer_script),
            "--manifest", str(out_suite / "short8_motion/delivery/learning.json"),
            "--trajectory", "0",
        ],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
    )
    consumer_out = json.loads(consumer_proc.stdout)
    assert consumer_out["actions"] == 8
    assert consumer_out["observations"] == 9
    assert consumer_out["observation_fields"] == ["depth", "rgb"]
