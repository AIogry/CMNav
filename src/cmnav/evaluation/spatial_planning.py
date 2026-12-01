"""Independent geometry-based evaluation of selected continuous paths."""
from __future__ import annotations

import math
from typing import Any, Mapping

from cmnav.configuration.validation import validate_number
from cmnav.data.spatial_tasks import SpatialTask, validate_spatial_point
from cmnav.memory.spatial_map import RectangleSpatialMap


def evaluate_spatial_plan(result: Mapping[str, Any], spatial_map: RectangleSpatialMap,
                          task: SpatialTask, goal_tolerance: float) -> dict[str, Any]:
    """Recompute selected-path validity and success without trusting planner flags.

    A missing or empty path never succeeds, including start-equals-goal tasks.
    Starting coordinates must match within 1e-9 map units. Goal proximity uses
    the declared tolerance and a free segment to the goal, preventing success
    through a thin wall. The endpoint is not moved or snapped to the goal; no
    shortest-path or neural information is consulted.
    """
    validate_number(goal_tolerance, "goal_tolerance", 0.0)
    if not isinstance(result, Mapping):
        raise ValueError("planning result must be a mapping")
    error = None
    points = ()
    try:
        raw_path = result.get("path", [])
        if not isinstance(raw_path, (list, tuple)):
            raise ValueError("selected path must be a sequence of positions")
        points = tuple(validate_spatial_point(point, f"path[{index}]")
                       for index, point in enumerate(raw_path))
    except ValueError as exc:
        error = str(exc)
    start_distance = math.dist(points[0], task.start) if points else None
    goal_distance = math.dist(points[-1], task.goal) if points else None
    start_matches = bool(points) and start_distance <= 1e-9
    path_valid = bool(points) and spatial_map.path_is_free(points)
    goal_connector_is_free = bool(points) and spatial_map.segment_is_free(points[-1], task.goal)
    goal_reached = bool(points) and goal_distance <= goal_tolerance and goal_connector_is_free
    success = bool(start_matches and path_valid and goal_reached and error is None)
    reported_status = result.get("status")
    return {
        "schema": "cmnav.spatial_plan_evaluation.v1", "task_id": task.task_id,
        "success": success, "reported_status": reported_status,
        "status_consistent": ((reported_status == "success" and success)
                              or (reported_status == "no_candidate" and not success)),
        "path_valid": path_valid, "start_matches": start_matches,
        "goal_reached": goal_reached, "goal_connector_is_free": goal_connector_is_free,
        "endpoint_snapped_to_goal": False, "start_distance": start_distance,
        "goal_distance": goal_distance, "goal_tolerance": float(goal_tolerance),
        "start_tolerance": 1e-9, "point_count": len(points),
        "path_length": spatial_map.path_length(points) if points else None,
        "path_error": error, "map_fingerprint": spatial_map.fingerprint,
        "path_length_is_optimality_measure": False,
    }
