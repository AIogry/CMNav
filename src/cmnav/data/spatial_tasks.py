"""Strict continuous-position tasks for known-geometry planning diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

from cmnav.configuration.validation import validate_keys
from cmnav.memory.spatial_map import RectangleSpatialMap


def validate_spatial_point(value: Sequence[float], name: str = "point") -> tuple[float, float]:
    """Normalize two finite real coordinates without accepting Boolean values."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two coordinates")
    coordinates = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, Real):
            raise ValueError(f"{name} coordinates must be finite real numbers")
        try:
            coordinate = float(item)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} coordinates must be finite real numbers") from exc
        if not math.isfinite(coordinate):
            raise ValueError(f"{name} coordinates must be finite")
        coordinates.append(0.0 if coordinate == 0.0 else coordinate)
    return coordinates[0], coordinates[1]


@dataclass(frozen=True)
class SpatialTask:
    """One independent position-to-position request, without orientation state."""
    task_id: str
    start: tuple[float, float]
    goal: tuple[float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise ValueError("task_id must be a nonempty string")
        object.__setattr__(self, "start", validate_spatial_point(self.start, "start"))
        object.__setattr__(self, "goal", validate_spatial_point(self.goal, "goal"))


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate JSON field: {key}")
        value[key] = item
    return value


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant: {value}")


def load_spatial_problem(path: str | Path) -> tuple[RectangleSpatialMap, tuple[SpatialTask, ...]]:
    """Load exactly one explicit geometry map and a nonempty frozen task list."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"),
                         object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    validate_keys(payload, {"schema", "map", "tasks"}, "spatial problem")
    if payload["schema"] != "cmnav.spatial_problem.v1":
        raise ValueError("Unsupported spatial problem schema")
    spatial_map = RectangleSpatialMap.from_dict(payload["map"])
    if not isinstance(payload["tasks"], list) or not payload["tasks"]:
        raise ValueError("tasks must be a nonempty list")
    tasks, identities = [], set()
    for index, row in enumerate(payload["tasks"]):
        validate_keys(row, {"task_id", "start", "goal"}, f"tasks[{index}]")
        task = SpatialTask(**row)
        if task.task_id in identities:
            raise ValueError(f"Duplicate task_id: {task.task_id!r}")
        if not spatial_map.contains(task.start) or not spatial_map.contains(task.goal):
            raise ValueError(f"Task {task.task_id!r} endpoints must lie in free space")
        identities.add(task.task_id)
        tasks.append(task)
    return spatial_map, tuple(tasks)
