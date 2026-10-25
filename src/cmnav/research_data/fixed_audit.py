"""Frozen, collector-independent sampled-point audits (privileged diagnostics).

This module intentionally has its own CLI; the collection code never imports it.
The constants below are settings for this development audit, not area estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from cmnav.collection_config import data_path
from .audit import load_run
from .common import _now, _sha, digest, distance, geometry_digest

SETTINGS = {"seed_base": 20261025, "requested_draws": 4096,
            "deduplication_cell_m": .25, "coverage_radius_m": .5,
            "heading_bins": 12, "height_bin_m": 2.0, "height_origin_m": 0.0}


def _exclusive_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _sealed(value):
    return {**value, "self_seal": {"algorithm": "sha256_canonical_json_excluding_self_seal",
                                  "payload_sha256": digest(value)}}


def _read_sealed(path):
    value = json.loads(Path(path).read_text())
    body = {k: v for k, v in value.items() if k != "self_seal"}
    if value.get("self_seal", {}).get("payload_sha256") != digest(body):
        raise ValueError("Changed fixed audit artifact: invalid self seal")
    return value


def scene_seed(scene_id):
    """Python-process-independent uint32 seed, unrelated to collection seeds."""
    hashed = int.from_bytes(hashlib.sha256(scene_id.encode("utf-8")).digest()[:4], "big")
    return (SETTINGS["seed_base"] + hashed) % 2**32


def _pathfinder(plan):
    import habitat_sim
    navmesh = Path(plan["navmesh"])
    if _sha(navmesh) != plan["fingerprints"][str(navmesh)]:
        raise ValueError("NavMesh differs from frozen source plan")
    pf = habitat_sim.PathFinder()
    if not pf.load_nav_mesh(str(navmesh)) or geometry_digest(pf) != plan["geometry_sha256"]:
        raise ValueError("Cannot load the source plan's exact NavMesh geometry")
    return pf


def freeze_points(plan_paths, output):
    """Create one point set for a scene after checking all paired baseline plans."""
    paths = [Path(p).resolve() for p in plan_paths]
    if not paths:
        raise ValueError("At least one source plan is required")
    plans = [json.loads(p.read_text()) for p in paths]
    plan = plans[0]
    scene = plan["scene_id"]
    nav_sha = plan["fingerprints"][plan["navmesh"]]
    for other in plans:
        if (other["scene_id"] != scene or other["geometry_sha256"] != plan["geometry_sha256"]
                or other["fingerprints"][other["navmesh"]] != nav_sha
                or other["scope"]["island_index"] != plan["scope"]["island_index"]):
            raise ValueError("Paired plans disagree on scene, NavMesh, or sampled island")
    output = data_path(Path(plan["config"]["project_root"]), output)
    if output.exists():
        raise FileExistsError(output)
    pf = _pathfinder(plan)
    island = plan["scope"]["island_index"]
    areas = [float(pf.island_area(i)) for i in range(pf.num_islands)]
    if island != int(np.argmax(areas)):
        raise ValueError("This audit protocol requires the largest source island")
    seed = scene_seed(scene)
    pf.seed(seed)
    points, cells = [], set()
    invalid = wrong_island = duplicate = 0
    for _ in range(SETTINGS["requested_draws"]):
        p = np.asarray(pf.get_random_navigable_point(island_index=island), dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            invalid += 1
            continue
        if pf.get_island(p) != island:
            wrong_island += 1
            continue
        cell = tuple(np.floor(p / SETTINGS["deduplication_cell_m"]).astype(int))
        if cell in cells:
            duplicate += 1
            continue
        cells.add(cell)
        points.append(p.tolist())
    if not points:
        raise ValueError("Audit point sampling produced an empty denominator")
    xyz = np.asarray(points)
    value = {
        "schema_version": 1, "protocol": "independent_sampled_audit_v1",
        "status": "frozen_development", "created_at": _now(), "scene_id": scene,
        "settings": SETTINGS, "seed": seed,
        "seed_derivation": "(20261025 + big-endian first 4 SHA256 bytes of UTF-8 scene_id) modulo 2**32",
        "navmesh": plan["navmesh"], "navmesh_sha256": nav_sha,
        "geometry_sha256": plan["geometry_sha256"],
        "scene_asset_sha256": plan["fingerprints"][plan["scene_asset"]],
        "scope": {"island_index": island, "island_areas_m2": areas,
                  "excluded_islands": [i for i in range(len(areas)) if i != island],
                  "xyz_min_m": xyz.min(axis=0).tolist(), "xyz_max_m": xyz.max(axis=0).tolist(),
                  "height_bin_definition": "floor((world_y - 0 m) / 2 m); not semantic floors"},
        "sampling": {"requested_draws": SETTINGS["requested_draws"], "nonfinite_draws": invalid,
                     "wrong_island_draws": wrong_island, "duplicate_cell_draws": duplicate,
                     "unique_points": len(points)},
        "points": points, "point_coordinates_sha256": digest(points),
        "denominator_definition": "All fixed 3D-cell-deduplicated samples in the largest NavMesh island; not area coverage",
        "permissions": {"privileged_diagnostic_only": True, "collector_reads_points": False,
                        "collection_candidates_or_task_targets_used": False},
        "source_plan_sha256": {str(p): _sha(p) for p in paths},
        "implementation_sha256": _sha(Path(__file__)),
    }
    _exclusive_json(output, _sealed(value))
    return output


def validate_points(plan, points):
    if points["scene_id"] != plan["scene_id"]:
        raise ValueError("Fixed audit scene mismatch")
    if (points["geometry_sha256"] != plan["geometry_sha256"]
            or points["navmesh_sha256"] != plan["fingerprints"][plan["navmesh"]]
            or points["scene_asset_sha256"] != plan["fingerprints"][plan["scene_asset"]]
            or points["scope"]["island_index"] != plan["scope"]["island_index"]):
        raise ValueError("Fixed audit geometry, asset or scope mismatch")
    if points["settings"] != SETTINGS:
        raise ValueError("Unsupported fixed audit settings")
    coordinates = np.asarray(points["points"], dtype=float)
    if (coordinates.ndim != 2 or coordinates.shape[1] != 3 or not len(coordinates)
            or not np.isfinite(coordinates).all()
            or len(coordinates) != points["sampling"]["unique_points"]
            or digest(points["points"]) != points["point_coordinates_sha256"]):
        raise ValueError("Invalid point coordinates or denominator")


def heading_bin(q, bins=12):
    """Project the quaternion's forward axis on XZ; positive yaw matches Habitat."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid observation quaternion")
    x, y, z, w = q / np.linalg.norm(q)
    forward_x, forward_z = -2 * (x * z + w * y), -(1 - 2 * (x * x + y * y))
    if math.hypot(forward_x, forward_z) < 1e-10:
        raise ValueError("Heading undefined for vertical forward axis")
    yaw = math.atan2(-forward_x, -forward_z) % (2 * math.pi)
    return int(math.floor((yaw + 1e-6) / (2 * math.pi / bins))) % bins


def measure_rows(rows, points, pf, *, geodesic=distance):
    """Measure fixed samples; caches geometry only, never orientation coverage."""
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("A finite, nonempty Nx3 audit point set is required")
    radius, bins = SETTINGS["coverage_radius_m"], SETTINGS["heading_bins"]
    seen, seen_heading, cache = set(), set(), {}
    reports, connections = [], []
    for tid, row in rows.items():
        covered, headings = set(), set()
        for observation in row["truth"]:
            position = np.asarray(observation["position"], dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError("Invalid truth position")
            key = tuple(position)
            if key not in cache:
                # Euclidean distance is only a lower-bound filter. A wall can
                # make nearby points geodesically distant or unreachable.
                near = np.flatnonzero(np.linalg.norm(xyz - position, axis=1) <= radius + 1e-5)
                cache[key] = {int(i) for i in near if geodesic(pf, position, xyz[i]) <= radius}
            covered.update(cache[key])
            bucket = heading_bin(observation["rotation_xyzw"], bins)
            headings.update((index, bucket) for index in cache[key])
        new, repeated = covered - seen, covered & seen
        new_heading = headings - seen_heading
        seen.update(covered)
        seen_heading.update(headings)
        positions = np.asarray([o["position"] for o in row["truth"]])
        reports.append({"trajectory_id": tid, "actions": len(row["transitions"]),
                        "observations": len(row["truth"]),
                        "actual_path_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
                        "visited_points": len(covered), "new_points": len(new),
                        "previously_visited_points": len(repeated),
                        "repeated_point_fraction": len(repeated) / len(covered) if covered else None,
                        "visited_point_indices": sorted(covered), "new_point_indices": sorted(new),
                        "cumulative_covered_points": len(seen),
                        "new_point_heading_bins": len(new_heading),
                        "previously_visited_point_heading_bins": len(headings & (seen_heading - new_heading)),
                        "cumulative_point_heading_bins": len(seen_heading)})
        reached = [e for e in row["events"] if e["kind"] == "waypoint_reached"]
        for a, b in zip(reached, reached[1:]):
            connections.append({"trajectory_id": tid, "source_waypoint": a["waypoint_id"],
                                "destination_waypoint": b["waypoint_id"],
                                "start_index": a["observation_index"], "end_index": b["observation_index"],
                                "actual_actions": b["observation_index"] - a["observation_index"]})
    height_indices = np.floor((xyz[:, 1] - SETTINGS["height_origin_m"]) / SETTINGS["height_bin_m"]).astype(int)
    heights = []
    for height in sorted(set(height_indices)):
        members = set(np.flatnonzero(height_indices == height).tolist())
        count = len(members & seen)
        headings = sum(i in members for i, _ in seen_heading)
        heights.append({"height_bin": int(height), "lower_inclusive_y_m": int(height) * 2,
                        "upper_exclusive_y_m": (int(height) + 1) * 2,
                        "covered_points": count, "total_points": len(members),
                        "fraction": count / len(members), "observed_point_heading_bins": headings,
                        "possible_point_heading_bins": len(members) * bins})
    return {
        "coverage": {"definition": "fixed independent samples within geodesic <= 0.5 m; no area claim",
                     "numerator": len(seen), "denominator": len(xyz), "fraction": len(seen) / len(xyz),
                     "covered_point_indices": sorted(seen),
                     "unvisited_point_indices": sorted(set(range(len(xyz))) - seen),
                     "point_heading_bins_observed": len(seen_heading),
                     "point_heading_bins_possible": len(xyz) * bins,
                     "point_heading_bins_fraction": len(seen_heading) / (len(xyz) * bins),
                     "observed_point_heading_pairs": [list(x) for x in sorted(seen_heading)],
                     "height_bins": heights},
        "repeat_definition": "Per trajectory, each audit point counts once. Previously visited means covered by an earlier complete trajectory in manifest order. Normal scanning is not classified as stalled movement.",
        "heading_definition": "World yaw from quaternion forward XZ projection, 12 equal bins with 1e-6 rad boundary tolerance; actual observed orientations only.",
        "trajectories": reports,
        "relations": {"observed_directed_landmark_connections": connections,
                      "unique_directed_landmark_pairs": len({(c["source_waypoint"], c["destination_waypoint"]) for c in connections}),
                      "definition": "Consecutive reached events within one real trajectory, including actual scans/actions between them; no inferred NavMesh edges or reset movements."},
        "geometry_cache_unique_observation_positions": len(cache),
    }


def audit_run(run, points_path, output):
    """New audit only: never overwrite a source collection or existing report."""
    run, manifest, plan, rows, attachments = load_run(run, verify_arrays=True)
    if _sha(run / "audit/plan.json") != manifest["plan_sha256"]:
        raise ValueError("Changed collection plan")
    output = data_path(Path(plan["config"]["project_root"]), output)
    if output.exists():
        raise FileExistsError(output)
    points_path = Path(points_path).resolve()
    points = _read_sealed(points_path)
    validate_points(plan, points)
    pf = _pathfinder(plan)
    result = measure_rows(rows, points["points"], pf)
    # Full raw hashes make this audit independent of a mutable path. Image arrays
    # were checked by load_run, and every consumed/source file is sealed here.
    hashes = {str(p.relative_to(run)): _sha(p) for p in sorted(run.rglob("*")) if p.is_file()}
    result.update({"schema_version": 1, "protocol": "independent_sampled_audit_v1",
                   "status": "complete", "created_at": _now(), "scene_id": plan["scene_id"],
                   "collection_seed": plan["config"]["seed"], "run": str(run),
                   "run_sha256": hashes["dataset.json"], "source_files_sha256": hashes,
                   "points_path": str(points_path), "points_file_sha256": _sha(points_path),
                   "point_coordinates_sha256": points["point_coordinates_sha256"],
                   "settings": SETTINGS, "scope": points["scope"],
                   "integrity": {"status": "passed", "all_arrays_checked": True,
                                 "actions": manifest["action_calls_attempted"],
                                 "resets": manifest["reset_calls_attempted"],
                                 "certified_cross_trajectory_joints": len(attachments)},
                   "implementation_sha256": _sha(Path(__file__)),
                   "permissions": "privileged diagnostic only; not default learner input"})
    output.mkdir(parents=True, exist_ok=False)
    _exclusive_json(output / "quality.json", _sealed(result))
    _exclusive_json(output / "seal.json", {"schema_version": 1, "status": "complete",
                                         "files_sha256": {"quality.json": _sha(output / "quality.json")}})
    return output / "quality.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("points")
    freeze.add_argument("--plan", action="append", required=True)
    freeze.add_argument("--output", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--run", required=True)
    audit.add_argument("--points", required=True)
    audit.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "points":
        result = freeze_points(args.plan, args.output)
    else:
        result = audit_run(args.run, args.points, args.output)
    print(result)


if __name__ == "__main__":
    main()
