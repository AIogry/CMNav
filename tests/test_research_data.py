"""Research-specific checks: no invented edges, hidden actions, or false stops."""
import json
from pathlib import Path

import numpy as np
import pytest

from cmnav.research_data.common import certified, digest, quaternion_angle
from cmnav.research_data import collector
from cmnav.trajectories import TrajectoryReader
from cmnav.research_data.tasks import experience_graph, least_source_route, raw_solution
from cmnav.research_data.audit import load_run


def pose(x=0, rotation=None):
    return {"position": [x, 0, 0], "rotation_xyzw": rotation or [0, 0, 0, 1]}


def test_joint_requires_position_and_orientation():
    assert certified(pose(), pose(1e-7))
    assert not certified(pose(), pose(0.01))
    assert not certified(pose(), pose(rotation=[0, 1, 0, 0]))
    assert certified(pose(), pose(rotation=[0, 0, 0, -1]))
    assert quaternion_angle([0, 0, 0, 1], [0, 1, 0, 0]) == pytest.approx(180)


@pytest.fixture
def fake_collection(tmp_path, monkeypatch):
    hs = pytest.importorskip("habitat_sim")
    follower_module = pytest.importorskip("habitat.tasks.nav.shortest_path_follower")

    class Pathfinder:
        def load_nav_mesh(self, path):
            return True

    class Environment:
        bad_reset = False
        fail_on_step = None
        def __init__(self, config, starts):
            self.start = starts[0]
            self.simulator = type("Sim", (), {"pathfinder": Pathfinder()})()
            self.episode_over = False

        def observation(self):
            return {"rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                    "depth": np.ones((2, 2), dtype=np.float32)}

        def reset(self):
            self.steps = 0
            self.x = self.start["start_position"][0] + (0.1 if self.bad_reset else 0)
            return self.observation()

        def step(self, action):
            self.steps += 1
            if self.steps == self.fail_on_step:
                raise RuntimeError("simulator failure")
            if action == "MOVE_FORWARD":
                self.x += 0.25
            return self.observation()

        def audit(self):
            return {**pose(self.x), "collisions": {"is_collision": False, "count": 0}}

        def resolved_config(self):
            return {}

        def close(self):
            pass

    class Follower:
        action = 1
        def __init__(self, sim, radius, return_one_hot, stop_on_error):
            assert stop_on_error is False

        def get_next_action(self, target):
            return self.action

    monkeypatch.setattr(hs, "PathFinder", Pathfinder)
    monkeypatch.setattr(collector, "OracleEnvironment", Environment)
    monkeypatch.setattr(follower_module, "ShortestPathFollower", Follower)
    monkeypatch.setattr(collector, "geometry_digest", lambda pf: "geometry")
    monkeypatch.setattr(collector, "source_state", lambda root: {"commit": "unit-test"})
    monkeypatch.setattr(collector, "distributions", lambda: [])
    monkeypatch.setattr(collector, "distance", lambda pf, a, b: float(np.linalg.norm(np.array(a) - b)))
    cfg = {"project_root": str(tmp_path), "seed": 3, "protocol": "oracle_waypoints_v1",
           "purpose": "development", "collection": {"output_dir": str(tmp_path / "data"),
           "trajectories": 2, "actions_per_trajectory": 12},
           "execution": {"arrival_radius_m": 0.1, "scan_turns": 2, "revisit_every": 3,
           "progress_epsilon_m": 0.05, "no_progress_actions": 3, "segment_actions": 10,
           "recovery_turns": 1, "max_selection_failures": 3},
           "environment_config": {"environment": {"rgbd": {}, "forward_step_size": 0.25, "turn_angle": 30}}}

    def run():
        plan = {"config_sha256": digest(cfg), "config": cfg, "fingerprints": {}, "navmesh": "mock",
                "geometry_sha256": "geometry", "root_pose": pose(), "scene_asset": "/mock.glb",
                "scene_id": "mock", "landmarks": [{"id": i, "position": [i, 0, 0]} for i in range(3)]}
        plan_path = tmp_path / "plan.json"
        plan_path.write_text(json.dumps(plan))
        return collector.collect(cfg, plan_path)

    return run, cfg, Environment, Follower


def test_budget_alignment_and_exact_reset_reference(fake_collection):
    run, cfg, _, _ = fake_collection
    directory = run()
    manifest = json.loads((directory / "dataset.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["action_calls_attempted"] == 24
    assert manifest["reset_calls_attempted"] == 2
    for item in manifest["trajectories"]:
        reader = TrajectoryReader(directory / item["path"])
        assert len(reader) == 12
        assert reader.summary["observation_count"] == 13
        rows = list(reader.transitions())
        assert all(row["action"] != "STOP" for row in rows)
        assert rows[-1]["truncated"] and not rows[-1]["terminated"]
        assert set(reader.observation(0)) == {"rgb", "depth"}
    start = json.loads((directory / "audit/traj_000001.start.json").read_text())
    assert start["attachment"]["source"][0] == "traj_000000"
    assert start["attachment"]["source"][1] > 0
    assert start["attachment"]["error"]["position_m"] == 0


def test_follower_stop_outside_radius_is_failure_not_success(fake_collection):
    run, cfg, _, follower = fake_collection
    cfg["collection"]["trajectories"] = 1
    follower.action = 0
    directory = run()
    events = [json.loads(line) for line in (directory / "audit/traj_000000.events.jsonl").read_text().splitlines()]
    assert not any(row["kind"] == "waypoint_reached" for row in events)
    assert any(row.get("reason") == "follower_stop_outside_radius" for row in events)
    reader = TrajectoryReader(directory / "trajectories/traj_000000")
    assert len(reader) < cfg["collection"]["actions_per_trajectory"]
    assert all(t["action"] != "STOP" for t in reader.transitions())


def test_no_progress_is_bounded_and_recovery_counts(fake_collection):
    run, cfg, _, follower = fake_collection
    cfg["collection"]["trajectories"] = 1
    follower.action = 2
    directory = run()
    events = [json.loads(line) for line in (directory / "audit/traj_000000.events.jsonl").read_text().splitlines()]
    assert any(row.get("reason") == "no_progress" for row in events)
    calls = [row for row in events if row["kind"] == "action_attempt"]
    assert any(row.get("phase") == "recovery" for row in calls)
    manifest = json.loads((directory / "dataset.json").read_text())
    assert manifest["action_calls_attempted"] == len(calls)


def test_reset_mismatch_aborts_without_inventing_data(fake_collection):
    run, cfg, environment, _ = fake_collection
    environment.bad_reset = True
    with pytest.raises(RuntimeError, match="Reset did not reproduce"):
        run()
    directories = list(Path(cfg["collection"]["output_dir"]).iterdir())
    manifest = json.loads((directories[0] / "dataset.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["action_calls_attempted"] == 0
    assert manifest["reset_calls_attempted"] == 1
    assert manifest["trajectories"] == []


def test_failed_action_call_remains_counted_and_partial_data_excluded(fake_collection):
    run, cfg, environment, _ = fake_collection
    environment.fail_on_step = 2
    with pytest.raises(RuntimeError, match="simulator failure"):
        run()
    directory = next(Path(cfg["collection"]["output_dir"]).iterdir())
    manifest = json.loads((directory / "dataset.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["action_calls_attempted"] == 2
    assert manifest["trajectories"] == []
    with pytest.raises((ValueError, FileNotFoundError)):
        TrajectoryReader(directory / "trajectories/traj_000000")


def test_graph_never_joins_independent_resets_implicitly():
    rows = {"a": {"transitions": [{"action": "MOVE_FORWARD"}]},
            "b": {"transitions": [{"action": "TURN_LEFT"}]}}
    graph = experience_graph(rows, [])
    assert least_source_route(graph, ("a", 0), {("b", 1)}) is None


def test_two_sources_require_true_joint_and_preserve_evidence():
    rows = {"a": {"transitions": [{"action": "MOVE_FORWARD"}]},
            "b": {"transitions": [{"action": "TURN_LEFT"}]}}
    graph = experience_graph(rows, [{"source": ["a", 1], "destination": ["b", 0]}])
    result = least_source_route(graph, ("a", 0), {("b", 1)})
    assert result["source_runs"] == 2
    assert result["actions"] == 2
    assert [e.get("action") for e in result["path"]] == ["MOVE_FORWARD", None, "TURN_LEFT"]
    # A reverse movement was never observed.
    assert least_source_route(graph, ("b", 1), {("a", 0)}) is None


def test_single_source_alternative_defeats_multi_source_claim():
    rows = {"a": {"transitions": [{"action": "MOVE_FORWARD"}] * 3},
            "b": {"transitions": [{"action": "MOVE_FORWARD"}]}}
    graph = experience_graph(rows, [{"source": ["a", 1], "destination": ["b", 0]}])
    result = least_source_route(graph, ("a", 0), {("b", 1), ("a", 3)})
    assert result["source_runs"] == 1
    assert result["actions"] == 3


def test_full_raw_order_exclusion_ignores_windowing(monkeypatch):
    from cmnav.research_data import tasks
    monkeypatch.setattr(tasks, "distance", lambda pf, a, b: float(np.linalg.norm(np.array(a) - b)))
    rows = {"whole": {"truth": [pose(2), pose(0), pose(1), pose(2)]}}
    assert raw_solution(rows, None, pose(), [2, 0, 0]) == {
        "trajectory_id": "whole", "start_index": 1, "goal_index": 3}
    rows["whole"]["truth"] = [pose(2), pose(0), pose(1)]
    assert raw_solution(rows, None, pose(), [2, 0, 0]) is None


def test_audit_recomputes_joint_certificate(fake_collection):
    run, _, _, _ = fake_collection
    directory = run()
    assert len(load_run(directory)[-1]) == 1
    path = directory / "audit/traj_000001.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[0]["position"][0] += .01
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError, match="Uncertified reset joint"):
        load_run(directory)


def test_inventory_detects_modified_and_added_artifacts(tmp_path):
    from cmnav.research_data.delivery import inventory_roots, verify
    from cmnav.research_data.common import _save, _sha
    data = tmp_path / "raw"
    data.mkdir()
    artifact = data / "example.bin"
    artifact.write_bytes(b"recorded data")
    root = tmp_path / "delivery"
    root.mkdir()
    roots = {"raw": str(data)}
    _save(root / "inventory.json", {"roots": roots, "files": inventory_roots(roots)})
    _save(root / "learning.json", {})
    _save(root / "release.json", {})
    _save(root / "seal.json", {"files": {name: _sha(root / name)
          for name in ("inventory.json", "learning.json", "release.json")}})
    assert verify(root)["sealed_files"] == 1
    (data / "extra.bin").write_bytes(b"late data")
    with pytest.raises(ValueError, match="inventory changed"):
        verify(root)
    (data / "extra.bin").unlink()
    artifact.write_bytes(b"changed data")
    with pytest.raises(ValueError, match="inventory changed"):
        verify(root)


def test_inventory_independent_of_root_dictionary_order(tmp_path):
    from cmnav.research_data.delivery import inventory_roots
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "one").write_bytes(b"one")
    (b / "two").write_bytes(b"two")
    assert inventory_roots({"b": b, "a": a}) == inventory_roots({"a": a, "b": b})


@pytest.mark.parametrize("reject_verify", [False, True])
def test_delivery_publication_follows_verification(fake_collection, monkeypatch, reject_verify):
    from cmnav.research_data import delivery
    from cmnav.research_data.common import _save, _sha
    run, cfg, _, _ = fake_collection
    directory = run()
    base = Path(cfg["project_root"]) / "data"
    quality = base / "quality" / "quality.json"
    suite = base / "tasks" / "suite.json"
    replay = base / "replay" / "replay.json"
    _save(quality, {"run_sha256": _sha(directory / "dataset.json"),
                    "integrity": {"status": "passed", "all_frame_arrays_checked": True}})
    _save(suite.parent / "mechanism_development.json", {"episodes": [{"episode_id": "m1"}]})
    _save(suite, {"input_run_sha256": _sha(directory / "dataset.json"), "files": {
                    "mechanism_development.json": _sha(suite.parent / "mechanism_development.json")},
                  "ordinary": {"selected": 1}, "mechanism": {"candidates": 1}})
    _save(replay, {"suite_sha256": _sha(suite), "status": "passed", "tasks": [{"task_id": "m1", "passed": True}],
                   "action_calls_attempted": 3, "reset_calls_attempted": 1, "wall_seconds": .1})
    monkeypatch.setattr(delivery, "source_state", lambda root: {"commit": "unit-test"})
    target = base / "frozen"
    if reject_verify:
        def fail_verify(path):
            raise ValueError("changed during seal")
        monkeypatch.setattr(delivery, "verify", fail_verify)
        with pytest.raises(ValueError, match="changed during seal"):
            delivery.freeze(directory, quality, suite, replay, target, "test-v1")
        assert not target.exists()
        assert list(base.glob(".pending_frozen_*/failure.json"))
    else:
        delivery.freeze(directory, quality, suite, replay, target, "test-v1")
        assert delivery.verify(target)["status"] == "passed"
        assert not list(base.glob(".pending_frozen_*"))
