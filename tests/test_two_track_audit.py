import json

from cmnav.analysis.two_track_audit import execution_prefix, independent_distances, route_check


def test_execution_prefix_handles_nested_high_plan_named_values():
    row = {"start": 0, "goal": 1, "queries": [{"high_plan": "nested"}], "success": True,
           "high_plan": {"large": [1, 2, 3]}, "other": "omitted"}
    parsed = execution_prefix(json.dumps(row))
    assert parsed["queries"] == [{"high_plan": "nested"}]
    assert parsed["success"] is True
    assert "high_plan" not in parsed


def test_audit_uses_directed_edges_and_actual_goal_arrival():
    edges = [(0, 1), (1, 2)]
    distances = independent_distances(3, edges)
    row = {"start": 0, "goal": 2, "nodes": [0, 1, 2], "actions": [0, 1], "graph_steps": 2,
           "success": True, "shortest_steps_audit_only": 2}
    route_check(row, edges, distances)
    assert 0 not in distances[2]


def test_execution_parser_reads_distance_appended_after_dense_plan():
    row = {"start": 0, "goal": 2, "high_plan": {"shortest_steps_audit_only": 99},
           "shortest_steps_audit_only": 2, "split": "test"}
    parsed = execution_prefix(json.dumps(row))
    assert parsed["shortest_steps_audit_only"] == 2
    assert parsed["split"] == "test"
