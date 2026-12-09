"""Extract verified short trajectory segments in CMNav schema v1 format.

Supports reading sealed ``learning.json`` manifests, ``session_catalog``
``index.json`` files, raw collection run directories (``dataset.json``), or
individual complete trajectory directories. Writes each extracted short segment
using CMNav's ``TrajectoryWriter`` (schema v1, T transitions / T+1 RGB-D
observations, atomic ``manifest.json`` SHA-256 verification) and seals the
derived dataset with ``learning.json``, ``segments_index.json``,
``summary.json``, ``inventory.json``, ``release.json``, and ``seal.json``.

Protocol invariants preserved:
- Segments never cross trajectory / reset boundaries.
- Truncated segments never forge a ``STOP`` action; they end with
  ``truncated=True`` and an explicit ``end_reason``.
- No privileged audit fields (world poses, collisions, GPS, goals) are written
  into learning trajectory directories.
- Optional train/val/test assignment splits at the source trajectory or scene
  level BEFORE slicing, preventing overlapping-window leakage.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from cmnav.data.trajectories import TrajectoryReader, TrajectoryWriter
    READER_IMPORT_PATH = "cmnav.data.trajectories.TrajectoryReader"
except ModuleNotFoundError as exc:
    if exc.name not in {"cmnav.data", "cmnav.data.trajectories"}:
        raise
    from cmnav.trajectories import TrajectoryReader, TrajectoryWriter
    READER_IMPORT_PATH = "cmnav.trajectories.TrajectoryReader"


PRESETS: dict[str, dict[str, Any]] = {
    "short4_raw": {
        "length": 4,
        "stride": 4,
        "min_forward_actions": 0,
        "max_turn_ratio": 1.0,
        "description": "Non-overlapping 4-action segments (matches 1-4 query length stratum), unfiltered.",
    },
    "short8_raw": {
        "length": 8,
        "stride": 8,
        "min_forward_actions": 0,
        "max_turn_ratio": 1.0,
        "description": "Non-overlapping 8-action segments (matches CMNav consumer verification window), unfiltered.",
    },
    "short16_raw": {
        "length": 16,
        "stride": 16,
        "min_forward_actions": 0,
        "max_turn_ratio": 1.0,
        "description": "Non-overlapping 16-action segments (matches 5-16 query length stratum), unfiltered.",
    },
    "short32_raw": {
        "length": 32,
        "stride": 32,
        "min_forward_actions": 0,
        "max_turn_ratio": 1.0,
        "description": "Non-overlapping 32-action segments (matches default graph walk horizon), unfiltered.",
    },
    "short8_motion": {
        "length": 8,
        "stride": 8,
        "min_forward_actions": 1,
        "max_turn_ratio": 0.75,
        "description": "Non-overlapping 8-action segments excluding pure in-place 360-degree scans.",
    },
    "short16_motion": {
        "length": 16,
        "stride": 16,
        "min_forward_actions": 2,
        "max_turn_ratio": 0.75,
        "description": "Non-overlapping 16-action segments with >=2 forward steps and <=75% turns.",
    },
    "short32_motion": {
        "length": 32,
        "stride": 32,
        "min_forward_actions": 4,
        "max_turn_ratio": 0.75,
        "description": "Non-overlapping 32-action segments with >=4 forward steps and <=75% turns.",
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".pending-", delete=False
        ) as stream:
            tmp = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _remap_path(raw_path: str | Path, remap: tuple[str, str] | None) -> Path:
    text = str(raw_path)
    if remap is not None:
        old_prefix, new_prefix = remap
        normalized = text.replace("\\", "/")
        old_norm = old_prefix.replace("\\", "/").rstrip("/")
        if normalized == old_norm or normalized.startswith(old_norm + "/"):
            suffix = normalized[len(old_norm):].lstrip("/")
            return (Path(new_prefix) / suffix).resolve() if suffix else Path(new_prefix).resolve()
    return Path(text).resolve()


def _resolve_input_trajectories(
    source: Path,
    *,
    remap: tuple[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve supported CMNav inputs into a list of verified source trajectories."""
    source = Path(source).resolve()
    if source.is_file():
        payload = json.loads(source.read_text(encoding="utf-8"))
        # Case 1: session_catalog index.json (from research_batches/*_catalog_v1/index.json)
        if payload.get("kind") == "session_catalog" and isinstance(payload.get("sessions"), list):
            entries: list[dict[str, Any]] = []
            for session in payload["sessions"]:
                manifest_path = _remap_path(session["learning_manifest"], remap)
                sub_entries, _ = _resolve_input_trajectories(manifest_path, remap=remap)
                for item in sub_entries:
                    item["session_key"] = session.get("session_key")
                    item["session_seed"] = session.get("seed")
                entries.extend(sub_entries)
            return entries, {
                "input_kind": "session_catalog",
                "input_path": str(source),
                "input_sha256": _sha256(source),
                "session_count": len(payload["sessions"]),
            }

        # Case 2: delivery learning.json
        if isinstance(payload.get("trajectories"), list) and "trajectory_schema_version" in payload:
            if payload["trajectory_schema_version"] != 1:
                raise ValueError(f"Unsupported trajectory_schema_version: {payload['trajectory_schema_version']}")
            if payload.get("observation_fields") != ["rgb", "depth"]:
                raise ValueError(f"Unsupported observation_fields: {payload.get('observation_fields')}")
            entries = []
            for item in payload["trajectories"]:
                traj_dir = _remap_path(item["path"], remap)
                expected_sha = item.get("manifest_sha256")
                if expected_sha is not None and _sha256(traj_dir / "manifest.json") != expected_sha:
                    raise ValueError(f"Trajectory manifest SHA mismatch for {item['trajectory_id']}")
                entries.append({
                    "trajectory_id": item["trajectory_id"],
                    "collection_id": item.get("collection_id"),
                    "scene_id": item["scene_id"],
                    "path": traj_dir,
                    "manifest_sha256": _sha256(traj_dir / "manifest.json"),
                    "source_manifest": str(source),
                    "source_dataset_version": payload.get("dataset_version"),
                })
            return entries, {
                "input_kind": "learning_manifest",
                "input_path": str(source),
                "input_sha256": _sha256(source),
                "source_dataset_version": payload.get("dataset_version"),
                "source_collection_protocol": payload.get("collection_protocol"),
            }

        # Case 3: raw run dataset.json
        if isinstance(payload.get("trajectories"), list) and "run_id" in payload:
            run_dir = source.parent
            if payload.get("status") != "complete":
                raise ValueError("Cannot extract from an incomplete collection run")
            entries = []
            for item in payload["trajectories"]:
                traj_dir = (run_dir / item["path"]).resolve()
                expected_sha = item.get("manifest_sha256")
                if expected_sha is not None and _sha256(traj_dir / "manifest.json") != expected_sha:
                    raise ValueError(f"Trajectory manifest SHA mismatch for {item['trajectory_id']}")
                entries.append({
                    "trajectory_id": item["trajectory_id"],
                    "collection_id": payload["run_id"],
                    "scene_id": item["scene_id"],
                    "path": traj_dir,
                    "manifest_sha256": _sha256(traj_dir / "manifest.json"),
                    "source_manifest": str(source),
                    "source_dataset_version": payload["run_id"],
                })
            return entries, {
                "input_kind": "raw_run_dataset",
                "input_path": str(source),
                "input_sha256": _sha256(source),
                "source_collection_protocol": payload.get("protocol"),
            }

        raise ValueError(f"Unrecognized CMNav data manifest: {source}")

    if source.is_dir():
        # Case 4: delivery directory containing learning.json
        if (source / "learning.json").is_file():
            return _resolve_input_trajectories(source / "learning.json", remap=remap)
        # Case 5: raw run directory containing dataset.json
        if (source / "dataset.json").is_file():
            return _resolve_input_trajectories(source / "dataset.json", remap=remap)
        # Case 6: single trajectory directory containing manifest.json
        if (source / "manifest.json").is_file() and (source / "metadata.json").is_file():
            meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
            return [{
                "trajectory_id": meta["trajectory_id"],
                "collection_id": meta.get("collection_id"),
                "scene_id": meta["scene_id"],
                "path": source,
                "manifest_sha256": _sha256(source / "manifest.json"),
                "source_manifest": None,
                "source_dataset_version": None,
            }], {
                "input_kind": "single_trajectory",
                "input_path": str(source),
                "input_sha256": _sha256(source / "manifest.json"),
            }
        # Case 7: directory of trajectory subdirectories
        traj_dirs = sorted(
            child for child in source.iterdir()
            if child.is_dir() and (child / "manifest.json").is_file() and (child / "metadata.json").is_file()
        )
        if traj_dirs:
            entries = []
            for traj_dir in traj_dirs:
                meta = json.loads((traj_dir / "metadata.json").read_text(encoding="utf-8"))
                entries.append({
                    "trajectory_id": meta["trajectory_id"],
                    "collection_id": meta.get("collection_id"),
                    "scene_id": meta["scene_id"],
                    "path": traj_dir,
                    "manifest_sha256": _sha256(traj_dir / "manifest.json"),
                    "source_manifest": None,
                    "source_dataset_version": None,
                })
            return entries, {
                "input_kind": "trajectory_directory_collection",
                "input_path": str(source),
                "input_sha256": None,
            }

    raise ValueError(f"Could not resolve CMNav trajectory input at: {source}")


def _assign_group_splits(
    entries: Sequence[Mapping[str, Any]],
    *,
    split_by: str,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[int, str]:
    """Assign splits at the source trajectory or scene level to prevent window leakage."""
    if split_by == "none":
        return {index: "unassigned" for index in range(len(entries))}
    if split_by not in {"trajectory", "scene"}:
        raise ValueError("split_by must be one of: none, trajectory, scene")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")

    groups: list[str] = []
    entry_keys: list[str] = []
    for index, entry in enumerate(entries):
        if split_by == "scene":
            key = str(entry["scene_id"])
        else:
            key = f"{entry.get('session_key') or entry.get('collection_id') or 'src'}::{entry['trajectory_id']}::{index}"
        entry_keys.append(key)
        if key not in groups:
            groups.append(key)

    rng = random.Random(seed)
    shuffled = list(groups)
    rng.shuffle(shuffled)
    n_groups = len(shuffled)
    n_test = int(round(n_groups * test_ratio)) if test_ratio > 0 else 0
    n_val = int(round(n_groups * val_ratio)) if val_ratio > 0 else 0
    if n_test + n_val >= n_groups and n_groups > 1:
        # Ensure at least one group remains in train
        while n_test + n_val >= n_groups:
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1

    group_to_split: dict[str, str] = {}
    for idx, group_key in enumerate(shuffled):
        if idx < n_test:
            group_to_split[group_key] = "test"
        elif idx < n_test + n_val:
            group_to_split[group_key] = "val"
        else:
            group_to_split[group_key] = "train"

    return {index: group_to_split[entry_keys[index]] for index in range(len(entries))}


def _evaluate_window_filter(
    actions: Sequence[str],
    *,
    min_forward_actions: int,
    max_turn_ratio: float,
    exclude_stop: bool,
) -> tuple[bool, list[str], dict[str, Any]]:
    counts = Counter(actions)
    length = len(actions)
    forward_count = counts.get("MOVE_FORWARD", 0)
    turn_count = counts.get("TURN_LEFT", 0) + counts.get("TURN_RIGHT", 0)
    stop_count = counts.get("STOP", 0)
    turn_ratio = turn_count / length if length else 0.0

    reasons: list[str] = []
    if exclude_stop and stop_count > 0:
        reasons.append("contains_stop_action")
    if forward_count < min_forward_actions:
        reasons.append(f"forward_actions_below_min({forward_count}<{min_forward_actions})")
    if turn_ratio > max_turn_ratio + 1e-12:
        reasons.append(f"turn_ratio_above_max({turn_ratio:.4f}>{max_turn_ratio:.4f})")

    stats = {
        "length": length,
        "forward_actions": forward_count,
        "turn_left_actions": counts.get("TURN_LEFT", 0),
        "turn_right_actions": counts.get("TURN_RIGHT", 0),
        "stop_actions": stop_count,
        "turn_ratio": round(turn_ratio, 6),
    }
    return (len(reasons) == 0), reasons, stats


def _inventory_directory(root: Path, *, exclude: set[str] | None = None) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    excluded = exclude or set()
    records = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in excluded:
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Output file escapes dataset root: {rel}")
        records.append({
            "path": rel,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        })
    return records


def extract_short_segments(
    source: Path,
    output: Path,
    *,
    dataset_version: str,
    length: int = 16,
    stride: int | None = None,
    min_forward_actions: int = 0,
    max_turn_ratio: float = 1.0,
    exclude_stop: bool = False,
    include_short_tail: bool = False,
    min_tail_length: int = 4,
    max_segments_per_trajectory: int | None = None,
    split_by: str = "none",
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    seed: int = 20261206,
    remap: tuple[str, str] | None = None,
    purpose: str = "development",
) -> dict[str, Any]:
    """Extract verified short trajectory segments into a sealed CMNav dataset.

    Each accepted segment is written using ``TrajectoryWriter`` (schema v1)
    under ``<output>/trajectories/<segment_id>/`` and indexed in
    ``<output>/delivery/learning.json`` alongside ``segments_index.json``,
    ``summary.json``, ``inventory.json``, ``release.json``, and ``seal.json``.
    """
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    stride = length if stride is None else stride
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    if type(min_forward_actions) is not int or min_forward_actions < 0:
        raise ValueError("min_forward_actions must be a nonnegative integer")
    if not (0.0 <= max_turn_ratio <= 1.0):
        raise ValueError("max_turn_ratio must be in [0.0, 1.0]")
    if include_short_tail and (type(min_tail_length) is not int or min_tail_length < 1):
        raise ValueError("min_tail_length must be a positive integer")
    if max_segments_per_trajectory is not None and (
        type(max_segments_per_trajectory) is not int or max_segments_per_trajectory < 1
    ):
        raise ValueError("max_segments_per_trajectory must be a positive integer or None")

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output dataset directory already exists: {output}")

    entries, input_provenance = _resolve_input_trajectories(source, remap=remap)
    if not entries:
        raise ValueError(f"No trajectories found in source: {source}")

    split_map = _assign_group_splits(
        entries,
        split_by=split_by,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f".pending_{output.name}_{uuid.uuid4().hex[:8]}")
    trajectories_root = stage / "trajectories"
    delivery_root = stage / "delivery"
    trajectories_root.mkdir(parents=True, exist_ok=False)
    delivery_root.mkdir(parents=True, exist_ok=False)

    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    learning_trajectories: list[dict[str, Any]] = []
    action_totals: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    length_counts: Counter[int] = Counter()
    reject_reason_counts: Counter[str] = Counter()

    try:
        segment_serial = 0
        for source_index, entry in enumerate(entries):
            reader = TrajectoryReader(entry["path"])
            src_meta = reader.metadata
            src_len = len(reader)
            split_label = split_map[source_index]

            # Build candidate (start_action, seg_len) spans strictly within this single trajectory
            spans: list[tuple[int, int]] = []
            if src_len >= length:
                for start in range(0, src_len - length + 1, stride):
                    spans.append((start, length))
                if include_short_tail:
                    last_end = spans[-1][0] + spans[-1][1]
                    tail_len = src_len - last_end
                    if tail_len >= min_tail_length:
                        spans.append((last_end, tail_len))
            elif include_short_tail and src_len >= min_tail_length:
                spans.append((0, src_len))

            # Preload transition metadata without decoding frames for rejected windows
            raw_transitions = [
                json.loads(line)
                for line in (entry["path"] / "transitions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

            kept_for_source = 0
            for start, seg_len in spans:
                window_rows = raw_transitions[start : start + seg_len]
                actions = [row["action"] for row in window_rows]
                passed, reasons, stats = _evaluate_window_filter(
                    actions,
                    min_forward_actions=min_forward_actions,
                    max_turn_ratio=max_turn_ratio,
                    exclude_stop=exclude_stop,
                )

                if not passed:
                    for reason in reasons:
                        reject_reason_counts[reason.split("(")[0]] += 1
                    rejected_records.append({
                        "source_trajectory_id": entry["trajectory_id"],
                        "source_collection_id": entry.get("collection_id"),
                        "scene_id": entry["scene_id"],
                        "source_start_action": start,
                        "source_end_action": start + seg_len,
                        "reasons": reasons,
                        "stats": stats,
                    })
                    continue

                if max_segments_per_trajectory is not None and kept_for_source >= max_segments_per_trajectory:
                    reject_reason_counts["max_segments_per_trajectory_cap"] += 1
                    rejected_records.append({
                        "source_trajectory_id": entry["trajectory_id"],
                        "source_collection_id": entry.get("collection_id"),
                        "scene_id": entry["scene_id"],
                        "source_start_action": start,
                        "source_end_action": start + seg_len,
                        "reasons": ["max_segments_per_trajectory_cap"],
                        "stats": stats,
                    })
                    continue

                segment_id = (
                    f"seg_{segment_serial:06d}_{entry['scene_id']}_"
                    f"t{source_index:03d}_a{start:04d}_l{seg_len:03d}"
                )
                segment_dir = trajectories_root / segment_id

                seg_metadata = {
                    "trajectory_id": segment_id,
                    "scene_id": entry["scene_id"],
                    "collection_id": dataset_version,
                    "source_trajectory_id": entry["trajectory_id"],
                    "source_collection_id": entry.get("collection_id"),
                    "source_manifest_sha256": entry["manifest_sha256"],
                    "source_start_action": start,
                    "source_end_action": start + seg_len,
                    "source_observation_start": start,
                    "source_observation_end": start + seg_len,
                    "segment_length": seg_len,
                    "segment_stride": stride,
                    "overlapping_windows": stride < length,
                    "split": split_label,
                    "derived_from_schema_version": src_meta.get("schema_version", 1),
                }
                if entry.get("session_key") is not None:
                    seg_metadata["source_session_key"] = entry["session_key"]

                writer = TrajectoryWriter(segment_dir, seg_metadata)
                writer.start(reader.observation(start))
                for offset, row in enumerate(window_rows):
                    is_last = offset == seg_len - 1
                    obs_next = reader.observation(start + offset + 1)
                    if is_last:
                        if row["terminated"]:
                            writer.append(
                                row["action"],
                                obs_next,
                                terminated=True,
                                truncated=False,
                                end_reason=row["end_reason"],
                            )
                        else:
                            writer.append(
                                row["action"],
                                obs_next,
                                terminated=False,
                                truncated=True,
                                end_reason="short_segment_window",
                            )
                    else:
                        writer.append(row["action"], obs_next)
                writer.finish()

                manifest_sha = _sha256(segment_dir / "manifest.json")
                final_seg_path = output / "trajectories" / segment_id
                learning_trajectories.append({
                    "trajectory_id": segment_id,
                    "collection_id": dataset_version,
                    "scene_id": entry["scene_id"],
                    "path": str(final_seg_path),
                    "relative_path": f"../trajectories/{segment_id}",
                    "actions": seg_len,
                    "observations": seg_len + 1,
                    "manifest_sha256": manifest_sha,
                    "split": split_label,
                    "source_trajectory_id": entry["trajectory_id"],
                    "source_start_action": start,
                    "source_end_action": start + seg_len,
                })
                accepted_records.append({
                    "segment_id": segment_id,
                    "scene_id": entry["scene_id"],
                    "split": split_label,
                    "source_trajectory_id": entry["trajectory_id"],
                    "source_collection_id": entry.get("collection_id"),
                    "source_session_key": entry.get("session_key"),
                    "source_start_action": start,
                    "source_end_action": start + seg_len,
                    "manifest_sha256": manifest_sha,
                    "stats": stats,
                })

                action_totals.update(actions)
                scene_counts[entry["scene_id"]] += 1
                split_counts[split_label] += 1
                length_counts[seg_len] += 1
                segment_serial += 1
                kept_for_source += 1

        extraction_config = {
            "length": length,
            "stride": stride,
            "overlapping_windows": stride < length,
            "min_forward_actions": min_forward_actions,
            "max_turn_ratio": max_turn_ratio,
            "exclude_stop": exclude_stop,
            "include_short_tail": include_short_tail,
            "min_tail_length": min_tail_length if include_short_tail else None,
            "max_segments_per_trajectory": max_segments_per_trajectory,
            "split_by": split_by,
            "val_ratio": val_ratio,
            "test_ratio": test_ratio,
            "seed": seed,
        }

        learning = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "purpose": purpose,
            "trajectory_schema_version": 1,
            "observation_fields": ["rgb", "depth"],
            "data_role": "short_trajectory_segments",
            "generic_parameter_training_split": "assigned_by_source_group" if split_by != "none" else "unassigned",
            "collection_protocol": "derived_short_segments_v1",
            "reader": READER_IMPORT_PATH,
            "extraction": extraction_config,
            "trajectories": learning_trajectories,
        }
        segments_index = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "extraction": extraction_config,
            "source_trajectories": [
                {
                    "trajectory_id": item["trajectory_id"],
                    "collection_id": item.get("collection_id"),
                    "scene_id": item["scene_id"],
                    "session_key": item.get("session_key"),
                    "manifest_sha256": item["manifest_sha256"],
                    "split": split_map[idx],
                }
                for idx, item in enumerate(entries)
            ],
            "accepted": accepted_records,
            "rejected": rejected_records,
        }
        total_actions = sum(action_totals.values())
        summary = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "created_at": _now(),
            "source_trajectories": len(entries),
            "candidate_windows": len(accepted_records) + len(rejected_records),
            "accepted_segments": len(accepted_records),
            "rejected_windows": len(rejected_records),
            "acceptance_rate": round(
                len(accepted_records) / max(1, len(accepted_records) + len(rejected_records)), 6
            ),
            "total_actions": total_actions,
            "total_observations": sum(r["stats"]["length"] + 1 for r in accepted_records),
            "action_counts": dict(sorted(action_totals.items())),
            "scene_segment_counts": dict(sorted(scene_counts.items())),
            "split_segment_counts": dict(sorted(split_counts.items())),
            "length_distribution": {str(k): v for k, v in sorted(length_counts.items())},
            "rejection_reason_counts": dict(sorted(reject_reason_counts.items())),
            "extraction": extraction_config,
        }

        _atomic_json(delivery_root / "learning.json", learning)
        _atomic_json(delivery_root / "segments_index.json", segments_index)
        _atomic_json(delivery_root / "summary.json", summary)

        inventory = {
            "schema_version": 1,
            "root": str(output),
            "files": _inventory_directory(
                stage,
                exclude={
                    "delivery/inventory.json",
                    "delivery/release.json",
                    "delivery/seal.json",
                },
            ),
        }
        _atomic_json(delivery_root / "inventory.json", inventory)

        release = {
            "schema_version": 1,
            "dataset_version": dataset_version,
            "created_at": _now(),
            "status": "frozen_short_segments",
            "purpose": purpose,
            "input_provenance": input_provenance,
            "learning_manifest": str(output / "delivery/learning.json"),
            "segments_index": str(output / "delivery/segments_index.json"),
            "summary": str(output / "delivery/summary.json"),
            "permissions": {
                "policy_observations": ["rgb", "depth"],
                "policy_actions": "recorded actual actions sliced within single trajectories",
                "additional_training_supervision": "none in default reader",
                "audit_access": "not stored inside learning trajectory directories",
            },
            "invariants": {
                "no_cross_reset_stitching": True,
                "no_forged_stop_on_truncation": True,
                "split_assigned_before_slicing": split_by != "none",
                "t_plus_1_alignment_enforced": True,
            },
            "counts": {
                "source_trajectories": len(entries),
                "accepted_segments": len(accepted_records),
                "rejected_windows": len(rejected_records),
                "total_actions": total_actions,
            },
        }
        _atomic_json(delivery_root / "release.json", release)

        sealed_names = ("learning.json", "segments_index.json", "summary.json", "inventory.json", "release.json")
        seal = {
            "algorithm": "sha256",
            "files": {name: _sha256(delivery_root / name) for name in sealed_names},
        }
        _atomic_json(delivery_root / "seal.json", seal)

        stage.rename(output)
        verification = verify_short_segments(output, verify_arrays=True)
        return {
            "status": "passed",
            "output": str(output),
            "dataset_version": dataset_version,
            "accepted_segments": len(accepted_records),
            "rejected_windows": len(rejected_records),
            "verification": verification,
        }
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        raise


def verify_short_segments(dataset_dir: Path, *, verify_arrays: bool = False) -> dict[str, Any]:
    """Verify seal, inventory, learning manifest bindings, and TrajectoryReader contracts."""
    dataset_dir = Path(dataset_dir).resolve()
    delivery = dataset_dir / "delivery"
    seal = json.loads((delivery / "seal.json").read_text(encoding="utf-8"))
    expected_sealed = {"learning.json", "segments_index.json", "summary.json", "inventory.json", "release.json"}
    if set(seal.get("files", {})) != expected_sealed:
        raise ValueError("Unexpected short-segment seal structure")
    for name, expected_sha in seal["files"].items():
        if _sha256(delivery / name) != expected_sha:
            raise ValueError(f"Sealed delivery file modified: {name}")

    inventory = json.loads((delivery / "inventory.json").read_text(encoding="utf-8"))
    actual_inventory = _inventory_directory(
        dataset_dir,
        exclude={"delivery/inventory.json", "delivery/release.json", "delivery/seal.json"},
    )
    if actual_inventory != inventory["files"]:
        raise ValueError("Short-segment dataset inventory mismatch")

    learning = json.loads((delivery / "learning.json").read_text(encoding="utf-8"))
    if learning["trajectory_schema_version"] != 1 or learning["observation_fields"] != ["rgb", "depth"]:
        raise ValueError("Invalid learning contract")

    checked = 0
    for item in learning["trajectories"]:
        seg_dir = (delivery / item["relative_path"]).resolve()
        if not seg_dir.is_relative_to(dataset_dir / "trajectories"):
            raise ValueError(f"Segment escapes trajectories directory: {item['trajectory_id']}")
        if _sha256(seg_dir / "manifest.json") != item["manifest_sha256"]:
            raise ValueError(f"Segment manifest SHA mismatch: {item['trajectory_id']}")
        reader = TrajectoryReader(seg_dir)
        if len(reader) != item["actions"] or reader.summary["observation_count"] != item["actions"] + 1:
            raise ValueError(f"T+1 alignment mismatch in segment {item['trajectory_id']}")
        if verify_arrays:
            reader.observation(0)
            reader.observation(len(reader))
        checked += 1

    return {
        "status": "passed",
        "verified_segments": checked,
        "sealed_files": len(inventory["files"]),
    }
