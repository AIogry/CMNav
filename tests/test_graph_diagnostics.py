"""Reference graph contracts: directed raw actions, zero identities, exact goals."""
import json

import numpy as np
import pytest

from cmnav.research_data import graph_diagnostics as diagnostics
from cmnav.research_data.common import _save, _sha
from cmnav.trajectories import TrajectoryWriter
from cmnav.research_data.graph_diagnostics import (
    adjacency, build_graph, dijkstra_distances, query_suite, reconstruct,
    seal_output, validate_witness, verify_output, zero_one_bfs,
)


def row(positions):
    return {"truth": [{"position": [x, 0, 0], "rotation_xyzw": [0, 0, 0, 1]}
                      for x in positions],
            "transitions": [{"action": "MOVE_FORWARD"} for _ in positions[1:]]}


@pytest.fixture
def graph():
    # b0 is certified equal to a1. b1 and a2 also coincide but are not certified:
    # neither spatial proximity nor matching pose may create another edge.
    return build_graph({"a": row([0, 1, 2]), "b": row([1, 2, 3]), "c": row([9])},
                       [{"source": ["a", 1], "destination": ["b", 0]}])


def node(graph, tid, index):
    return next(n["id"] for n in graph["nodes"] if n["raw_index"] == [tid, index])


def test_complete_nodes_real_direction_and_no_implicit_joins(graph):
    assert len(graph["nodes"]) == 7
    assert sum(n["terminal_observation"] for n in graph["nodes"]) == 3
    assert len(graph["edges"]) == 6  # four real actions, two identity directions
    terminal = node(graph, "a", 2)
    isolated = node(graph, "c", 0)
    for source in (terminal, isolated):
        distances, _ = zero_one_bfs(adjacency(graph), source)
        assert distances == {source: 0}
    assert all(e["cost"] == (e["kind"] == "actual_action") for e in graph["edges"])


def test_zero_cost_identity_cycle_and_terminal_goal(graph):
    start, goal = node(graph, "a", 0), node(graph, "b", 2)
    distances, previous = zero_one_bfs(adjacency(graph), start)
    assert distances == dijkstra_distances(graph, start)
    assert distances[goal] == 3
    path = reconstruct(previous, start, goal)
    assert len(path) == 4  # three actual actions plus identity
    validate_witness(graph, {"start": start, "goal": goal, "reachable": True,
                            "witness_edge_ids": path, "shortest_action_distance": 3})
    joint_start, joint_goal = node(graph, "a", 1), node(graph, "b", 0)
    distances, previous = zero_one_bfs(adjacency(graph), joint_start)
    assert distances[joint_goal] == 0
    assert len(reconstruct(previous, joint_start, joint_goal)) == 1
    assert reconstruct(previous, joint_start, joint_start) == []


def test_shortest_actual_actions_not_fewest_edges():
    graph = {"nodes": [{"id": i} for i in range(5)], "edges": [
        {"id": 0, "from": 0, "to": 1, "cost": 1},
        {"id": 1, "from": 1, "to": 4, "cost": 1},
        {"id": 2, "from": 0, "to": 2, "cost": 0},
        {"id": 3, "from": 2, "to": 3, "cost": 0},
        {"id": 4, "from": 3, "to": 2, "cost": 0},
        {"id": 5, "from": 3, "to": 4, "cost": 1},
    ]}
    distances, previous = zero_one_bfs(adjacency(graph), 0)
    assert distances == dijkstra_distances(graph, 0)
    assert distances[4] == 1
    assert reconstruct(previous, 0, 4) == [2, 3, 5]


def test_bad_joint_and_alignment_rejected():
    with pytest.raises(ValueError, match="Uncertified"):
        build_graph({"a": row([0, 1]), "b": row([1.1, 2])},
                    [{"source": ["a", 1], "destination": ["b", 0]}])
    broken = row([0, 1])
    broken["truth"].pop()
    with pytest.raises(ValueError, match="T\\+1"):
        build_graph({"a": broken}, [])


def test_queries_are_deterministic_and_missing_strata_explicit(graph):
    first = query_suite(graph, seed=11, per_stratum=2)
    assert first == query_suite(graph, seed=11, per_stratum=2)
    counts = first["stratum_counts"]
    assert counts["memory_graph_unreachable"] == 2
    assert counts["zero_action_identity"] == 2
    assert counts["long_at_least_80_actions"] == 0
    assert counts["cross_trajectory_multi_action_source"] > 0
    for query in first["queries"]:
        validate_witness(graph, query)
        assert query["physical_replay_status"] == "not_performed_graph_only"
        if not query["reachable"]:
            assert query["witness_edge_ids"] is None


def test_witness_tampering_and_wrong_unreachable_label_detected(graph, tmp_path):
    suite = query_suite(graph, seed=11, per_stratum=2)
    path_query = next(q for q in suite["queries"] if q["shortest_action_distance"] == 1)
    with pytest.raises(ValueError, match="cost mismatch"):
        validate_witness(graph, {**path_query, "shortest_action_distance": 9})
    with pytest.raises(ValueError, match="Illegal"):
        validate_witness(graph, {**path_query, "witness_edge_ids": [99999]})
    (tmp_path / "graph.json").write_text(json.dumps(graph))
    (tmp_path / "queries.json").write_text(json.dumps(suite))
    seal_output(tmp_path)
    assert verify_output(tmp_path)["queries"] == len(suite["queries"])
    path_query.update(reachable=False, shortest_action_distance=None, witness_edge_ids=None)
    (tmp_path / "queries.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="Sealed output changed"):
        verify_output(tmp_path)
    seal_output(tmp_path)
    with pytest.raises(ValueError, match="Incorrect graph reachability"):
        verify_output(tmp_path)


@pytest.fixture
def source_grounded_bundle(tmp_path, monkeypatch):
    """A real tiny on-disk RGB-D source, with no simulator or mocked load_run."""
    run = tmp_path / "data/run"
    plan = {"scene_id": "test_scene", "config": {"project_root": str(tmp_path), "seed": 11}}
    _save(run / "audit/plan.json", plan)
    trajectories = []
    observation = {"rgb": np.zeros((2, 2, 3), dtype=np.uint8), "depth": np.ones((2, 2), dtype=np.float32)}
    for tid, offset in (("a", 0), ("b", 1)):
        directory = run / "trajectories" / tid
        writer = TrajectoryWriter(directory, {"trajectory_id": tid, "scene_id": "test_scene"})
        writer.start(observation)
        writer.append("MOVE_FORWARD", observation, truncated=True, end_reason="test_budget")
        writer.finish()
        truth = [{"observation_index": i, "position": [offset + i, 0, 0], "rotation_xyzw": [0, 0, 0, 1]}
                 for i in range(2)]
        (run / "audit" / f"{tid}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in truth))
        event = {"kind": "action_attempt", "observation_index": 0, "action": "MOVE_FORWARD"}
        (run / "audit" / f"{tid}.events.jsonl").write_text(json.dumps(event) + "\n")
        attachment = {"source": ["a", 1], "destination": ["b", 0]} if tid == "b" else None
        _save(run / "audit" / f"{tid}.start.json", {"attachment": attachment})
        trajectories.append({"trajectory_id": tid, "path": f"trajectories/{tid}",
                             "manifest_sha256": _sha(directory / "manifest.json")})
    _save(run / "dataset.json", {"status": "complete", "trajectories": trajectories,
          "action_calls_attempted": 2, "reset_calls_attempted": 2,
          "plan_sha256": _sha(run / "audit/plan.json")})
    monkeypatch.setattr(diagnostics, "source_state", lambda root: {"test_fixture": True})
    output = tmp_path / "data/diagnostics"
    diagnostics.export_run(run, output, seed=11, per_stratum=2)
    return output


@pytest.mark.parametrize("mutation", ["reverse_edge", "zero_action_cost", "node_pose", "certificate"])
def test_resealed_graph_forgery_rejected_by_source_rebuild(source_grounded_bundle, mutation):
    output = source_grounded_bundle
    graph = json.loads((output / "graph.json").read_text())
    if mutation == "reverse_edge":
        graph["edges"].append({"id": len(graph["edges"]), "from": 1, "to": 0, "cost": 0,
                               "kind": "identity", "certificate_id": 0})
    elif mutation == "zero_action_cost":
        graph["edges"][0]["cost"] = 0
    elif mutation == "node_pose":
        graph["nodes"][0]["position"][0] = 99
    else:
        graph["identity_certificates"][0]["verified_error"]["position_m"] = 99
    # Recompute every query and the seal so serialized consistency alone passes.
    _save(output / "graph.json", graph)
    _save(output / "queries.json", query_suite(graph, seed=11, per_stratum=2))
    seal_output(output)
    assert verify_output(output)["verification_scope"] == "serialized_graph_internal_consistency_only"
    with pytest.raises(ValueError, match="differs from rebuilt source graph"):
        verify_output(output, verify_sources=True)


def test_source_inventory_cannot_silently_omit_files(source_grounded_bundle):
    output = source_grounded_bundle
    result = verify_output(output, verify_sources=True)
    assert result["source_graph_rebuilt_and_matched"]
    inventory = json.loads((output / "source_inventory.json").read_text())
    inventory["files"].pop("audit/a.jsonl")
    _save(output / "source_inventory.json", inventory)
    seal_output(output)
    with pytest.raises(ValueError, match="complete source run"):
        verify_output(output, verify_sources=True)
