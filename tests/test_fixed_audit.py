import copy
import json
import math

import pytest

from cmnav.research_data.fixed_audit import (
    SETTINGS, _exclusive_json, _read_sealed, _sealed, heading_bin,
    measure_rows, scene_seed, validate_points,
)
from cmnav.research_data.common import digest


def observation(x, yaw=0, y=0):
    return {"position": [x, y, 0], "rotation_xyzw": [0, math.sin(yaw / 2), 0, math.cos(yaw / 2)]}


def row(*observations):
    return {"truth": observations, "transitions": [{}] * (len(observations) - 1), "events": []}


def euclidean(pf, a, b):
    return math.dist(a, b)


def test_wall_is_not_covered_by_euclidean_proximity():
    report = measure_rows({"a": row(observation(0))}, [[.1, 0, 0], [.2, 0, 0]], None,
                          geodesic=lambda pf, a, b: .1 if b[0] == .1 else 9)
    assert report["coverage"]["covered_point_indices"] == [0]
    assert report["coverage"]["denominator"] == 2


def test_heading_and_denominator_fixed_across_prefixes():
    points = [[0, 0, 0], [2, 0, 0], [3, -2.01, 0]]
    first = row(observation(0), observation(0, math.pi / 2))
    second = row(observation(0), observation(2))
    a = measure_rows({"a": first}, points, None, geodesic=euclidean)
    b = measure_rows({"a": first, "b": second}, points, None, geodesic=euclidean)
    assert a["coverage"]["denominator"] == b["coverage"]["denominator"] == 3
    assert a["coverage"]["point_heading_bins_possible"] == b["coverage"]["point_heading_bins_possible"] == 36
    assert a["coverage"]["point_heading_bins_observed"] == 2
    assert b["trajectories"][1]["new_points"] == 1
    assert b["trajectories"][1]["previously_visited_points"] == 1
    assert b["trajectories"][1]["new_point_heading_bins"] == 1
    assert b["trajectories"][1]["previously_visited_point_heading_bins"] == 1
    assert b["coverage"]["height_bins"][0]["height_bin"] == -2
    assert b["coverage"]["height_bins"][0]["covered_points"] == 0
    # Scanning adds observed headings, but never repeated position counts in a
    # trajectory or a fabricated stalled-motion diagnosis.
    assert a["trajectories"][0]["visited_points"] == 1
    assert "stalled" not in a["trajectories"][0]


def test_heading_boundary_and_quaternion_sign():
    for index in range(12):
        q = observation(0, index * math.pi / 6)["rotation_xyzw"]
        assert heading_bin(q) == heading_bin([-x for x in q]) == index


def test_pointset_rejects_wrong_scene_or_geometry():
    plan = {"scene_id": "a", "geometry_sha256": "g", "navmesh": "nav", "scene_asset": "glb",
            "fingerprints": {"nav": "n", "glb": "s"}, "scope": {"island_index": 0}}
    points = {"scene_id": "a", "geometry_sha256": "g", "navmesh_sha256": "n", "scene_asset_sha256": "s",
              "scope": {"island_index": 0}, "settings": SETTINGS, "points": [[0, 0, 0]],
              "sampling": {"unique_points": 1}, "point_coordinates_sha256": digest([[0, 0, 0]])}
    validate_points(plan, points)
    for key, value in [("scene_id", "b"), ("geometry_sha256", "other")]:
        altered = copy.deepcopy(points)
        altered[key] = value
        with pytest.raises(ValueError, match="mismatch"):
            validate_points(plan, altered)


def test_artifacts_are_exclusive_and_detect_tampering(tmp_path):
    path = tmp_path / "points.json"
    _exclusive_json(path, _sealed({"points": [[0, 0, 0]]}))
    assert _read_sealed(path)["points"] == [[0, 0, 0]]
    with pytest.raises(FileExistsError):
        _exclusive_json(path, {})
    value = json.loads(path.read_text())
    value["points"][0][0] = 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="self seal"):
        _read_sealed(path)


def test_independent_seed_stable_and_scene_specific():
    assert scene_seed("pRbA3pwrgk9") == scene_seed("pRbA3pwrgk9")
    assert scene_seed("pRbA3pwrgk9") != scene_seed("D7N2EKCX4Sj")
    assert scene_seed("pRbA3pwrgk9") not in [104759, 104761, 104773]


def test_changed_collection_plan_rejected_before_audit_publication(tmp_path, monkeypatch):
    from cmnav.research_data import fixed_audit
    from cmnav.research_data.common import _sha

    run = tmp_path / "run"
    (run / "audit").mkdir(parents=True)
    plan_path = run / "audit/plan.json"
    plan_path.write_text(json.dumps({"scene_id": "original"}))
    manifest = {"plan_sha256": _sha(plan_path)}
    plan_path.write_text(json.dumps({"scene_id": "tampered"}))
    # load_run verifies trajectory arrays/journals, but its historical contract
    # does not bind the plan file to dataset.json. The independent audit must.
    monkeypatch.setattr(fixed_audit, "load_run", lambda *args, **kwargs: (run, manifest, {}, {}, []))
    output = tmp_path / "new_audit"
    with pytest.raises(ValueError, match="Changed collection plan"):
        fixed_audit.audit_run(run, tmp_path / "points.json", output)
    assert not output.exists()
