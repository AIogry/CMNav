import copy

import numpy as np
import pytest
import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph, build_benchmark
from cmnav.data.graph_partitions import partition_graph, build_portal_interface, audit_portal_interface, regional_replay
from cmnav.data.graph_walks import balanced_edge_walks
from cmnav.evaluation.partitioned_cml import evaluate_partitioned_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner


def exact_model(n_states, edges, seed):
    model = GenerativeCognitiveMapLearner(n_states, edges, dimension=n_states, seed=seed)
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n_states, n_states)))
    incidence = np.zeros((n_states, len(edges)))
    for a, (s, t) in enumerate(edges):
        incidence[s, a], incidence[t, a] = -1, 1
    model.Q = torch.tensor(q, dtype=torch.float32)
    model.V = torch.tensor(q @ incidence, dtype=torch.float32)
    model.W = torch.tensor(np.linalg.pinv(q @ incidence), dtype=torch.float32)
    model.G = model._availability @ model.Q.T
    return model


def test_directed_portals_remove_spurious_region_only_route():
    graph = BenchmarkGraph(4, ((0, 1), (2, 3)), "false_quotient")
    interface = build_portal_interface(graph, {"regions": [[0], [1, 2], [3]]})
    audit = audit_portal_interface(graph, interface)
    assert audit["region_only_spurious_pairs"] > 0
    assert audit["portal_spurious_pairs"] == audit["portal_lost_pairs"] == 0
    assert not audit["regions_internally_strongly_connected"][1]
    broken = copy.deepcopy(interface)
    broken["macros"][0]["witness_actions"] = [1]
    with pytest.raises(ValueError):
        audit_portal_interface(graph, broken)


def test_sparse_portal_segments_preserve_weighted_routes_through_intermediate_ports():
    from cmnav.planning.graph_routes import dijkstra_route
    graph = BenchmarkGraph(7, ((0, 1), (1, 2), (2, 3), (4, 0), (5, 1), (2, 6)), "directed_chain")
    partition = {"regions": [[0, 1, 2, 3], [4], [5], [6]]}
    full = build_portal_interface(graph, partition)
    sparse = build_portal_interface(graph, partition, macro_mode="shortest_segments")
    assert len(sparse["edges"]) < len(full["edges"])
    assert audit_portal_interface(graph, sparse)["portal_lost_pairs"] == 0
    for a in range(len(full["port_nodes"])):
        for b in range(len(full["port_nodes"])):
            routes = [dijkstra_route(len(i["port_nodes"]), i["edges"], [r["cost"] for r in i["macros"]], a, b)
                      for i in (full, sparse)]
            assert routes[0]["cost"] == routes[1]["cost"]


def test_frozen_inputs_validate_identity_replay_and_development_cohort(tmp_path):
    import json
    from cmnav.data.partitioned_inputs import graph_and_tasks, training_replay
    from cmnav.runtime.artifacts import sha256_file
    spec = {"family": "frozen_observed", "scene_id": "fixture"}
    payloads = {"graph_path": {"kind": "oracle_observed_graph", "positions": [[0,0,0],[1,0,0],[2,0,0]],
                               "edges": [[0,1],[1,2]]},
                "tasks_path": {"historical": [[0,2]], "new_stratified": [[1,2]]}}
    for key, value in payloads.items():
        path = tmp_path / (key+".json"); path.write_text(json.dumps(value))
        spec[key], spec[key+"_sha256"] = str(path), sha256_file(path)
    walks = {"source": {"graph_sha256": spec["graph_path_sha256"]},
             "trajectories": [{"transitions": [[0,0,1],[1,1,2]]}]}
    path = tmp_path/"walks.json"; path.write_text(json.dumps(walks))
    spec["walks_path"], spec["walks_path_sha256"] = str(path), sha256_file(path)
    hashes = {}; graph, distances, tasks, _ = graph_and_tasks(spec, {}, 0, hashes)
    assert tasks == [(0,2),(1,2)] and distances[0,2] == 2
    assert training_replay(spec, {"visits_per_edge": 1}, graph, 7, hashes) == walks
    # A hash-consistent but semantically incorrect transition must also fail.
    walks["trajectories"][0]["transitions"][1] = [0,1,2]
    path.write_text(json.dumps(walks)); spec["walks_path_sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="transition differs"):
        training_replay(spec, {"visits_per_edge": 1}, graph, 7, {})
    path.write_text("{}")
    with pytest.raises(ValueError, match="fingerprint"):
        training_replay(spec, {"visits_per_edge": 1}, graph, 7, {})


def test_reachable_attachment_avoids_a_nearby_one_way_dead_end():
    from cmnav.evaluation.partitioned_cml import choose_portal_attachments
    graph = BenchmarkGraph(6, ((0,1),(0,2),(1,3),(2,4),(4,5)), "attachment_trap")
    interface = build_portal_interface(graph, {"regions": [[0,1,2],[3],[4,5]]})
    model = exact_model(6, graph.edges, 3)
    local = [exact_model(len(r["nodes"]), r["edges"], 31+i) if r["edges"] else None
             for i,r in enumerate(interface["regions"])]
    assert choose_portal_attachments(interface,0,5)["entry"] == 1
    assert choose_portal_attachments(interface,0,5,"reachable_nearest")["entry"] == 2
    config = {"reference": "current", "max_graph_steps": 24, "max_model_decisions": 1024}
    common = dict(graph=graph,interface=interface,global_model=model,regional_models=local,high_model=None,
                  start=0,goal=5,controller="regional",high_method="dijkstra",seed=17)
    assert not evaluate_partitioned_task(**common,config=config)["success"]
    repaired = evaluate_partitioned_task(**common,config={**config,"attachment_mode":"reachable_nearest"})
    assert repaired["success"] and repaired["nodes"] == [0,2,4,5]
    assert repaired["counts"]["attachment_search_expansions"] > 0


def test_recursive_weighted_portals_preserve_fine_distance_and_scc_merge_direction():
    from cmnav.analysis.graph_abstraction import portal_distance_audit, quotient_audit, strongly_connected_groups
    graph = BenchmarkGraph(6, ((0,1),(1,0),(1,2),(0,2),(3,0),(2,4),(4,5)), "weighted")
    interface = build_portal_interface(graph,{"regions":[[0,1,2],[3],[4,5]]},
        macro_mode="shortest_segments",edge_costs=[1,1,1,20,1,1,1])
    audit = portal_distance_audit(graph,interface)
    assert audit["all_attachments_shortest_distance_mismatches"] == 0
    assert interface["local_distances"][0][2] == 2
    assert audit_portal_interface(graph,interface)["portal_lost_pairs"] == 0
    assert quotient_audit(graph,strongly_connected_groups(graph))["spurious_reachability_pairs"] == 0
    assert quotient_audit(graph,[[0,1,2],[3],[4,5]])["spurious_reachability_pairs"] > 0


def test_context_features_respect_resets_and_close_features_do_not_certify_merging():
    from cmnav.analysis.graph_abstraction import replay_context_features, connected_feature_groups, quotient_audit
    graph = BenchmarkGraph(4,((0,1),(1,2),(2,3)),"directed_chain")
    walks = {"trajectories":[{"transitions":[[0,0,1]]},{"transitions":[[2,2,3]]}]}
    features = replay_context_features(walks,4,4)
    assert features[0,2] == features[1,2] == 0  # Independent restarts are not transitions.
    merged = connected_feature_groups(graph,np.zeros((4,2)),2,max_nodes=2)
    assert sorted(n for g in merged["regions"] for n in g) == list(range(4))
    assert max(map(len,merged["regions"])) <= 2
    assert quotient_audit(graph,merged["regions"])["spurious_reachability_pairs"] > 0


@pytest.mark.parametrize("method", ["balanced_bfs", "spectral_connected", "room_reference"])
def test_partition_cover_directional_reachability_and_replay_quotas(method):
    graph = build_benchmark({"family": "four_rooms_directed", "room_side": 3, "graph_seed": 401})
    partition = partition_graph(graph, method, 9, 17)
    assert sorted(n for group in partition["regions"] for n in group) == list(range(graph.n_states))
    assert max(map(len, partition["regions"])) <= 9
    interface = build_portal_interface(graph, partition)
    audit = audit_portal_interface(graph, interface)
    assert audit["portal_spurious_pairs"] == audit["portal_lost_pairs"] == 0
    replay = balanced_edge_walks(graph.n_states, graph.edges, visits_per_edge=2, seed=3)
    local = regional_replay(replay, interface)
    assert sum(len(row) for group in local for row in group) == 2*interface["stats"]["internal_actions"]
    for r, group in zip(interface["regions"], local):
        counts = [0] * len(r["edges"])
        for row in group:
            previous = None
            for source, action, target in row:
                assert r["edges"][action] == [source, target]
                assert previous is None or previous == source
                previous = target
                counts[action] += 1
        assert counts == [2] * len(counts)


@pytest.mark.parametrize("high_method", ["dijkstra", "cml", "gcml_zero", "gcml_sample"])
def test_independent_local_coordinates_handoff_without_witness_execution(high_method):
    graph = build_benchmark({"family": "path", "n_states": 9})
    interface = build_portal_interface(graph, {"regions": [[0, 1, 2], [3, 4, 5], [6, 7, 8]]})
    global_model = exact_model(9, graph.edges, 1)
    local = [exact_model(len(r["nodes"]), r["edges"], 21+i) for i, r in enumerate(interface["regions"])]
    high = exact_model(len(interface["port_nodes"]), interface["edges"], 91)
    settings = {"reference": "initial", "max_graph_steps": 24, "max_model_decisions": 1024,
                "gcml_candidates": 8, "noise_scale": .05, "association_radius": .1}
    # Poison audit-only witness paths: execution must use the learned local CML.
    for macro in interface["macros"]:
        macro["witness_actions"] = [99999]
    result = evaluate_partitioned_task(graph, interface, global_model, local, high,
        start=0, goal=8, controller="regional", high_method=high_method, config=settings, seed=17)
    assert result["success"] and result["nodes"] == list(range(9))
    assert result["counts"]["bridge_steps"] == 2
    assert result["counts"]["local_steps"] == 6
    assert not result["information"]["witness_execution"]
    # Destroy the destination local controller. A true stored path cannot repair it.
    local[2].W.zero_()
    failed = evaluate_partitioned_task(graph, interface, global_model, local, high,
        start=0, goal=8, controller="regional", high_method=high_method, config=settings, seed=17)
    assert not failed["success"] and failed["status"] == "local_state_cycle"


def test_global_low_control_uses_same_interface_and_obeys_execution_budget():
    graph = build_benchmark({"family": "path", "n_states": 6})
    interface = build_portal_interface(graph, {"regions": [[0, 1, 2], [3, 4, 5]]})
    model = exact_model(6, graph.edges, 3)
    settings = {"reference": "initial", "max_graph_steps": 3, "max_model_decisions": 1024,
                "gcml_candidates": 1, "noise_scale": 0., "association_radius": .1}
    result = evaluate_partitioned_task(graph, interface, model, [None, None], None,
        start=0, goal=5, controller="global", high_method="dijkstra", config=settings, seed=17)
    assert not result["success"] and result["status"] == "execution_budget_exhausted"
    assert result["nodes"] == [0, 1, 2, 3]


def test_region_only_boundary_ambiguity_can_exist_in_a_strongly_connected_graph():
    from cmnav.reporting.partitioned_cml import boundary_compositions
    graph = build_benchmark({"family": "directed_cycle", "n_states": 4})
    interface = build_portal_interface(graph, {"regions": [[0], [1, 3], [2]]})
    assert audit_portal_interface(graph, interface)["region_only_spurious_pairs"] == 0
    assert boundary_compositions(graph, interface)["incompatible_entry_exit_pairs"] > 0


def test_regional_report_recomputes_scores_instead_of_trusting_a_valid_route():
    from cmnav.reporting.partitioned_cml import audit_partitioned_record
    graph = build_benchmark({"family": "path", "n_states": 9})
    interface = build_portal_interface(graph, {"regions": [[0, 1, 2], [3, 4, 5], [6, 7, 8]]})
    global_model = exact_model(9, graph.edges, 1)
    local = [exact_model(len(r["nodes"]), r["edges"], 21+i) for i, r in enumerate(interface["regions"])]
    high = exact_model(len(interface["port_nodes"]), interface["edges"], 91)
    settings = {"reference": "initial", "max_graph_steps": 36, "max_model_decisions": 1024,
                "gcml_candidates": 8, "noise_scale": .05, "association_radius": .1}
    result = evaluate_partitioned_task(graph, interface, global_model, local, high,
        start=0, goal=8, controller="regional", high_method="cml", config=settings, seed=17)
    arrays = lambda m: {k: getattr(m, k).numpy() for k in ("Q", "V", "W", "G")}
    models = {"global": arrays(global_model), "local": list(map(arrays, local)), "high": arrays(high)}
    condition, protocol = {"reference": "initial"}, {"dimension": 9, "high_dimension": len(interface["port_nodes"])}
    audit_partitioned_record(result, graph, interface, condition, protocol, models)
    result["queries"][0]["decision_log"][0]["scores"][0] += 1.
    with pytest.raises(ValueError, match="scores differ"):
        audit_partitioned_record(result, graph, interface, condition, protocol, models)


def test_exact_global_inverse_restriction_can_cycle_while_local_inverse_succeeds():
    from cmnav.data.graph_benchmarks import regional_shortcut_trap
    from cmnav.analysis.inverse_geometry import compare_restricted_inverse
    graph = regional_shortcut_trap(3)
    result = compare_restricted_inverse(graph, range(5), 0, 4)
    assert result["tasks"]["masked_global_initial"]["nodes"] == [0, 1, 2, 1]
    assert result["tasks"]["local_refit_initial"]["nodes"] == [0, 1, 2, 3, 4]
    assert result["tasks"]["masked_global_current"]["nodes"] == [0, 1, 0]
    assert all(row["success"] for row in result["unrestricted_global"].values())
    scores = dict(zip(map(tuple, result["restricted_edges"]), result["fixed_scores"]["masked_global"]))
    assert scores[1, 2] == pytest.approx(-1/34)
    assert scores[2, 1] == pytest.approx(1/34)

    interface = build_portal_interface(graph, {"regions": [list(range(5)), *[[n] for n in range(5, 11)]]})
    global_model = exact_model(11, graph.edges, 11)
    local = [exact_model(5, interface["regions"][0]["edges"], 29), *[None]*6]
    settings = {"reference": "initial", "max_graph_steps": 44, "max_model_decisions": 1024,
                "gcml_candidates": 1, "noise_scale": 0., "association_radius": .1}
    arguments = dict(graph=graph, interface=interface, global_model=global_model, regional_models=local,
                     high_model=None, start=0, goal=4, high_method="dijkstra", config=settings, seed=17)
    masked = evaluate_partitioned_task(**arguments, controller="global")
    regional = evaluate_partitioned_task(**arguments, controller="regional")
    assert not masked["success"] and masked["nodes"] == [0, 1, 2, 1]
    assert regional["success"] and regional["nodes"] == [0, 1, 2, 3, 4]
    arguments["config"] = {**settings, "reference": "current"}
    masked = evaluate_partitioned_task(**arguments, controller="global")
    regional = evaluate_partitioned_task(**arguments, controller="regional")
    assert not masked["success"] and masked["nodes"] == [0, 1, 0]
    assert regional["success"]


def test_handoff_rejects_a_local_action_vocabulary_with_the_wrong_order():
    graph = build_benchmark({"family": "path", "n_states": 6})
    interface = build_portal_interface(graph, {"regions": [[0, 1, 2], [3, 4, 5]]})
    global_model = exact_model(6, graph.edges, 1)
    local = [exact_model(len(r["nodes"]), r["edges"][::-1], 21+i) for i, r in enumerate(interface["regions"])]
    with pytest.raises(ValueError, match="Local model vocabulary"):
        evaluate_partitioned_task(graph, interface, global_model, local, None,
            start=0, goal=5, controller="regional", high_method="dijkstra",
            config={"reference": "initial"}, seed=1)
