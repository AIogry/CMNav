"""Analytic fixtures and limits that can disprove the proposed mechanism."""
import numpy as np
import pytest

from cmnav.analysis.inverse_geometry import inverse_geometry, parallel_route_prediction
from cmnav.data.graph_benchmarks import parallel_routes, permute_graph, random_connected
from cmnav.evaluation.goal_queries import evaluate_goal_queries
from cmnav.planning.goal_queries import rollout_goal_query


def test_exact_inverse_still_cycles_with_strict_analytic_margin():
    graph = parallel_routes(3, 2)
    q = np.eye(graph.n_states)
    inverse, geometry = inverse_geometry(graph, q)
    prediction = parallel_route_prediction(3, 2)
    result = rollout_goal_query(graph, q, inverse, 0, 2, trace=True)
    assert result["nodes"] == [0, 1, 0]
    scores = dict(result["trace"][0]["outgoing_scores"])
    assert scores[graph.edges.index((0, 1))] == pytest.approx(prediction["hub_bridge_score"])
    assert scores[graph.edges.index((0, 3))] == pytest.approx(prediction["hub_branch_score"])
    assert prediction["strict_choice_margin"] > 0
    assert geometry["minimum_norm_inverse_mse"] == pytest.approx(geometry["one_hot_inverse_mse_floor"])


def test_fixed_reference_reaches_every_pair_without_shortest_path_labels():
    graph = parallel_routes(3, 3)
    q = np.eye(graph.n_states)
    w, _ = inverse_geometry(graph, q)
    results = evaluate_goal_queries(graph, q, w, reference="initial")
    assert results["summary"]["successes"] == graph.n_states * (graph.n_states - 1)
    assert results["summary"]["score_queries"] == results["summary"]["successes"]
    assert all(record["steps"] < graph.n_states for record in results["tasks"])


def test_full_rank_reencoding_and_permutation_do_not_remove_strict_cycle():
    graph = permute_graph(parallel_routes(3, 2), 700)
    q = np.random.default_rng(902).normal(size=(40, graph.n_states))
    w, diagnostic = inverse_geometry(graph, q)
    source, goal = (graph.metadata["old_to_new"][i] for i in (0, 2))
    assert not rollout_goal_query(graph, q, w, source, goal)["success"]
    assert rollout_goal_query(graph, q, w, source, goal, reference="initial")["success"]
    assert diagnostic["electrical_query_max_error"] < 1e-10


def test_random_connected_fixed_reference_all_pairs_and_rank_floor():
    graph = random_connected(16, .2, 91)
    q = np.random.default_rng(19).normal(size=(32, 16))
    w, geometry = inverse_geometry(graph, q)
    assert geometry["difference_rank"] == 15
    assert geometry["projector_idempotence_max_error"] < 1e-10
    assert evaluate_goal_queries(graph, q, w, reference="initial")["summary"]["success_rate"] == 1


def test_rank_deficiency_is_visible_and_invalid_labels_are_rejected():
    graph = parallel_routes(3, 2)
    q = np.zeros((2, graph.n_states))
    w, geometry = inverse_geometry(graph, q)
    assert geometry["difference_rank"] == 0
    assert geometry["one_hot_inverse_mse_floor"] == pytest.approx(1 / len(graph.edges))
    assert geometry["electrical_query_max_error"] > 0
    assert not rollout_goal_query(graph, q, w, 0, 2, reference="initial")["success"]
    with pytest.raises(ValueError):
        inverse_geometry(graph, q[:, :-1])


def test_native_gcml_initial_reference_repairs_exact_counterexample_and_default_is_preserved():
    import torch
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.gcml_diagnostics import audit_graph_actions

    graph = parallel_routes(3, 2)
    q = np.eye(graph.n_states)
    inverse, _ = inverse_geometry(graph, q)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.W = torch.tensor(inverse, dtype=torch.float32)
    model.G = model._availability.clone()
    options = dict(candidates=1, horizon=graph.n_states, noise_scale=0,
                   association_radius=1e-4, noise_schedule="indexed_full")
    model.reset_planning_rng(23)
    original_edge, original = model.plan_with_diagnostics(0, 2, graph.outgoing()[0], [1.] * len(graph.edges), **options)
    model.reset_planning_rng(23)
    explicit_edge, explicit = model.plan_with_diagnostics(0, 2, graph.outgoing()[0], [1.] * len(graph.edges),
                                                        utility_reference="current", **options)
    assert original_edge is explicit_edge is None
    assert original["candidates"] == explicit["candidates"]
    assert original["candidates"][0]["actions"] == [graph.edges.index((0, 1)), graph.edges.index((1, 0))]
    model.reset_planning_rng(23)
    edge, initial = model.plan_with_diagnostics(0, 2, graph.outgoing()[0], [1.] * len(graph.edges),
                                              utility_reference="initial", **options)
    assert edge is not None
    route = initial["candidates"][initial["selected_candidate_id"]]["actions"]
    assert audit_graph_actions(route, 0, 2, graph.edges, [1.] * len(graph.edges))["graph_arrived"]


@pytest.mark.parametrize("method", ["hierarchical_gcml", "hierarchical_model_search", "hierarchical_dijkstra_model_search"])
def test_existing_hierarchy_propagates_reference_and_preserves_actual_execution(method):
    import hashlib
    import json
    import torch
    from cmnav.data.graph_benchmarks import build_benchmark, BenchmarkGraph
    from cmnav.data.graph_walks import balanced_edge_walks
    from cmnav.data.landmark_hierarchy import build_landmark_hierarchy
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.hierarchical_gcml import run_graph_task

    def exact_model(graph):
        model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
        model.Q = torch.eye(graph.n_states)
        model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
        model.W = torch.tensor(np.linalg.pinv(graph.incidence()), dtype=torch.float32)
        model.G = model._availability.clone()
        return model

    graph = build_benchmark({"family": "path", "n_states": 8})
    walks = balanced_edge_walks(graph.n_states, graph.edges, visits_per_edge=3, seed=11)
    hierarchy = build_landmark_hierarchy(walks, n_states=graph.n_states, edges=list(graph.edges),
                                         source_sha256=hashlib.sha256(json.dumps(walks).encode()).hexdigest(),
                                         h_select=2, formation_transitions=walks["emitted_transitions"],
                                         macro_max_steps=4, attach_max_steps=4)
    high_graph = BenchmarkGraph(len(hierarchy["landmark_nodes"]), tuple(map(tuple, hierarchy["edges"])), "high")
    result = run_graph_task(method=method, low_model=exact_model(graph), high_model=exact_model(high_graph),
                            hierarchy=hierarchy, start=0, goal=7, low_edges=list(graph.edges), seed=7,
                            config={"utility_reference": "initial", "noise_scale": 0, "candidates": 1,
                                    "local_horizon": 4, "high_horizon": 16, "max_model_transitions": 1000})
    assert result["success"]
    assert result["nodes"][0] == 0 and result["nodes"][-1] == 7
    assert result["graph_steps"] == len(result["nodes"]) - 1
    assert result["completed_macros"] > 0
    assert result["model_transitions"] <= 1000
    for query in result["queries"]:
        if "diagnostics" not in query:
            continue
        if query["kind"] == "learned_model_search":
            assert query["diagnostics"]["utility_reference"] == "initial"
            assert not query["diagnostics"]["information"]["observed_edge_targets_used"]
        else:
            assert query["diagnostics"]["planning"]["utility_reference"] == "initial"
    if method != "hierarchical_gcml":
        direct = run_graph_task(method=method, low_model=exact_model(graph), high_model=exact_model(high_graph),
                                 hierarchy=hierarchy, start=0, goal=1, low_edges=list(graph.edges), seed=7,
                                 config={"noise_scale": 0, "local_horizon": 4, "search_goal_test": "discovery",
                                         "model_search_direct_policy": "accept_if_found"})
        assert direct["success"] and len(direct["queries"]) == 1
        assert direct["endpoint_candidates"]["skipped_after_direct"]
        skip = run_graph_task(method=method, low_model=exact_model(graph), high_model=exact_model(high_graph),
                               hierarchy=hierarchy, start=0, goal=7, low_edges=list(graph.edges), seed=7,
                               config={"noise_scale": 0, "local_horizon": 4, "search_goal_test": "discovery",
                                       "model_search_direct_policy": "skip"})
        assert skip["success"]
        assert not any(q["phase"] == "direct_candidate" for q in skip["queries"])


def test_directed_graph_is_a_real_counterexample_to_an_unqualified_guarantee():
    from cmnav.data.graph_benchmarks import directed_connected
    graph = directed_connected(8, .15, 9802)
    assert not graph.bidirected
    q = np.eye(graph.n_states)
    inverse, _ = inverse_geometry(graph, q)
    current = evaluate_goal_queries(graph, q, inverse, reference="current")["summary"]
    fixed = evaluate_goal_queries(graph, q, inverse, reference="initial")["summary"]
    assert current["success_rate"] == 1
    assert fixed["success_rate"] < 1
    assert fixed["excluded_unreachable_pairs"] == 0


def test_explicit_task_cohort_is_not_silently_expanded_or_filtered():
    graph = parallel_routes(3, 2)
    q = np.eye(graph.n_states)
    w, _ = inverse_geometry(graph, q)
    result = evaluate_goal_queries(graph, q, w, reference="initial", tasks=[(0, 2), (1, 2)])
    assert [(t["start"], t["goal"]) for t in result["tasks"]] == [(0, 2), (1, 2)]
    assert result["summary"]["reachable_nonidentity_pairs"] == 2
    assert result["summary"]["pair_selection"] == "provided_reachable_subset"
    with pytest.raises(ValueError):
        evaluate_goal_queries(graph, q, w, reference="initial", tasks=[(0, 0)])
    with pytest.raises(ValueError):
        evaluate_goal_queries(graph, q, w, reference="initial", tasks=[(0, 2), (0, 2)])


def test_oracle_guard_is_explicit_and_reaches_directed_goals_even_with_bad_scores():
    from cmnav.data.graph_benchmarks import directed_connected
    graph = directed_connected(8, .15, 9802)
    q = np.eye(graph.n_states)
    w = np.random.default_rng(8).normal(size=(len(graph.edges), graph.n_states))
    result = evaluate_goal_queries(graph, q, w, reference="current", oracle_guard=True)
    assert result["summary"]["success_rate"] == 1
    assert result["summary"]["distance_labels_used_by_planner"]
    assert all(t["oracle_goal_distance_used"] and t["steps"] == t["shortest_steps"] for t in result["tasks"])


def test_systematic_learned_search_handles_directed_graph_without_true_targets_or_distances():
    import torch
    from cmnav.data.graph_benchmarks import directed_connected
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.planning.learned_graph_search import search_learned_graph
    from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
    graph = directed_connected(8, .15, 9802)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    # An arbitrary bad heuristic must not destroy completeness of correct-model search.
    model.W = torch.tensor(np.random.default_rng(77).normal(size=(model.n_edges, model.dimension)), dtype=torch.float32)
    for start in range(graph.n_states):
        for goal in range(graph.n_states):
            result = search_learned_graph(model, start, goal, transition_budget=len(graph.edges))
            assert result["predicted_arrived"]
            assert audit_graph_actions(result["actions"], start, goal, graph.edges, [1.] * len(graph.edges))["graph_arrived"]
            assert result["model_transitions"] <= len(graph.edges)
            assert not result["information"]["observed_edge_targets_used"]
            assert not result["information"]["goal_distances_used"]


def test_systematic_search_does_not_repair_a_missing_learned_model_with_hidden_graph_data():
    import torch
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.planning.learned_graph_search import search_learned_graph
    graph = parallel_routes(3, 2)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G.zero_()
    result = search_learned_graph(model, 0, 2, transition_budget=len(graph.edges), initial_outgoing=graph.outgoing()[0])
    assert result["actions"] is None
    assert result["status"] == "model_exhausted"
    model.G = model._availability.clone()
    limited = search_learned_graph(model, 0, 2, transition_budget=1, initial_outgoing=graph.outgoing()[0])
    assert limited["actions"] is None
    assert limited["status"] == "model_budget_exhausted"


def test_search_order_controls_do_not_invoke_cml_scoring():
    import torch
    from cmnav.data.graph_benchmarks import directed_connected
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.planning.learned_graph_search import search_learned_graph
    graph = directed_connected(8, .15, 9802)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    model.W.fill_(float("nan"))
    for ordering in ("action_id", "random"):
        result = search_learned_graph(model, 0, 7, transition_budget=len(graph.edges), ordering=ordering, ordering_seed=5)
        assert result["predicted_arrived"]
        assert result["score_queries"] == 0


def test_model_census_separates_missing_gates_from_incorrect_successors():
    import torch
    from cmnav.data.graph_benchmarks import directed_connected
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.learned_model_audit import audit_learned_model
    graph = directed_connected(8, .15, 9802)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    assert audit_learned_model(model, graph)["matches_observed_graph_under_tested_retrieval"]
    model.G.zero_()
    bad_gate = audit_learned_model(model, graph)
    assert bad_gate["counts"]["gate_false_negative"] == len(graph.edges)
    assert bad_gate["counts"]["runtime_correct_targets"] == len(graph.edges)
    model.G = model._availability.clone()
    model.V[:, 0].zero_()
    bad_transition = audit_learned_model(model, graph)
    assert bad_transition["counts"]["exact_gate_states"] == graph.n_states
    assert bad_transition["counts"]["runtime_wrong_targets"] == 1


def test_direct_float64_census_reference_handles_large_common_state_offset():
    import torch
    from cmnav.data.graph_benchmarks import build_benchmark
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.learned_model_audit import audit_learned_model
    graph = build_benchmark({"family": "directed_cycle", "n_states": 32})
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.ones((32, 32)) * 10000 + torch.eye(32)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    audit = audit_learned_model(model, graph)
    assert audit["counts"]["reference_correct_targets"] == len(graph.edges)
    assert audit["maximum_prediction_error_l2"] == 0
    assert audit["minimum_state_separation_float64"] == pytest.approx(2 ** .5)


def test_four_room_generators_preserve_door_direction_and_global_reachability():
    from cmnav.data.graph_benchmarks import four_rooms
    from cmnav.evaluation.goal_queries import shortest_step_distances
    for directed in (False, True):
        graph = four_rooms(4, 23001, directed_doors=directed)
        assert graph.n_states == 64
        assert np.all(shortest_step_distances(graph) >= 0)
        assert graph.bidirected != directed
        for source, target in graph.metadata["door_edges"]:
            assert (source, target) in graph.edges
            assert ((target, source) in graph.edges) != directed
    assert four_rooms(4, 23001).edges != four_rooms(4, 23002).edges


def test_stratified_query_sampling_is_frozen_distinct_and_honors_bins():
    from cmnav.data.graph_queries import stratified_queries
    from cmnav.data.graph_benchmarks import four_rooms
    from cmnav.evaluation.goal_queries import shortest_step_distances
    distances = shortest_step_distances(four_rooms(4, 23001))
    tasks, description = stratified_queries(distances, [[1, 4], [5, 8], [9, 64]], 5, 201)
    assert len(tasks) == len(set(tasks)) == 15
    assert tasks == stratified_queries(distances, [[1, 4], [5, 8], [9, 64]], 5, 201)[0]
    assert all(s != g and distances[s, g] > 0 for s, g in tasks)
    assert description["distance_labels_used_only_for_cohort_selection_and_audit"]
    with pytest.raises(ValueError):
        stratified_queries(distances, [[1, 4], [4, 8]], 5, 201)


def test_selective_gate_repairs_do_not_silently_fix_the_other_error_type():
    import torch
    from cmnav.methods.linear_readout import repair_availability_scores
    q = torch.eye(3)
    labels = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    g = torch.tensor([[.2, .8, .7], [.1, .9, .6]])
    precision, info = repair_availability_scores(q, g, labels, repair="false_positives")
    assert info["after"]["false_positive"] == 0 and info["after"]["false_negative"] == 1
    recall, info = repair_availability_scores(q, g, labels, repair="false_negatives")
    assert info["after"]["false_negative"] == 0 and info["after"]["false_positive"] == 3
    assert torch.equal(precision[:, 0], g[:, 0])
    assert torch.equal(recall[:, 1:], g[:, 1:])
    assert torch.equal(g, torch.tensor([[.2, .8, .7], [.1, .9, .6]]))


def test_breadth_first_learned_search_respects_depth_and_returns_shortest_hops():
    import torch
    from cmnav.data.graph_benchmarks import directed_connected
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.planning.learned_graph_search import search_learned_graph
    from cmnav.evaluation.goal_queries import shortest_step_distances
    graph = directed_connected(8, .15, 9802)
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    distances = shortest_step_distances(graph)
    for start in range(graph.n_states):
        for goal in range(graph.n_states):
            result = search_learned_graph(model, start, goal, transition_budget=len(graph.edges),
                                          strategy="breadth_first", max_depth=graph.n_states)
            assert len(result["actions"]) == distances[start, goal]
    start, goal = (int(v) for v in np.argwhere(distances > 1)[0])
    limited = search_learned_graph(model, start, goal, transition_budget=len(graph.edges),
                                   strategy="breadth_first", max_depth=1)
    assert limited["status"] == "horizon_exhausted"
    with pytest.raises(ValueError):
        search_learned_graph(model, start, goal, transition_budget=len(graph.edges), max_depth=1)


@pytest.mark.parametrize("strategy", ["depth_first", "breadth_first"])
def test_goal_discovery_stopping_keeps_route_and_removes_post_goal_work(strategy):
    import torch
    from cmnav.data.graph_benchmarks import bidirected_graph
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.planning.learned_graph_search import search_learned_graph
    graph = bidirected_graph(6, [(0, i) for i in range(1, 6)], family="star")
    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=graph.n_states)
    model.Q = torch.eye(graph.n_states)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    old = search_learned_graph(model, 0, 5, transition_budget=len(graph.edges), strategy=strategy, ordering="action_id")
    early = search_learned_graph(model, 0, 5, transition_budget=len(graph.edges), strategy=strategy, ordering="action_id", goal_test="discovery")
    assert old["actions"] == early["actions"] == [graph.edges.index((0, 5))]
    assert early["expanded_states"] == 1 < old["expanded_states"]
    assert early["model_transitions"] == 5 < old["model_transitions"]


def test_reused_artifact_reference_rejects_changed_input(tmp_path):
    import hashlib
    import json
    from cmnav.workflows.hierarchy_mechanisms import _reused_file
    original = tmp_path / "original.pt"
    original.write_bytes(b"frozen checkpoint")
    directory = tmp_path / "reuse"
    directory.mkdir()
    (directory / "reused_inputs.json").write_text(json.dumps({"high_model.pt": {
        "path": str(original), "sha256": hashlib.sha256(original.read_bytes()).hexdigest()}}))
    assert _reused_file(directory, "high_model.pt") == original
    original.write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError):
        _reused_file(directory, "high_model.pt")


def test_nonnegative_inverse_matches_analytic_diamond_and_directed_cycle_flows():
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse
    diamond = BenchmarkGraph(4, ((0, 1), (0, 2), (1, 3), (2, 3)), "diamond")
    solved = NonnegativeDisplacementInverse(diamond.incidence()).solve(np.array([-1., 0., 0., 1.]))
    assert solved["converged"]
    assert solved["flow"] == pytest.approx(np.full(4, .5), abs=1e-7)
    cycle = BenchmarkGraph(3, ((0, 1), (1, 2), (2, 0)), "directed_cycle")
    solved = NonnegativeDisplacementInverse(cycle.incidence()).solve(np.array([-1., 0., 1.]))
    assert solved["converged"]
    assert solved["flow"] == pytest.approx([1., 1., 0.], abs=1e-7)
    assert solved["constraint_error"] < 1e-7
    assert np.maximum(cycle.incidence().T @ solved["dual_state"], 0) == pytest.approx(solved["flow"], abs=1e-8)


def test_nonnegative_inverse_does_not_hide_projection_error_or_claim_infeasibility_from_timeout():
    from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse
    solver = NonnegativeDisplacementInverse(np.array([[1.], [0.]]))
    outside = solver.solve(np.array([0., 1.]))
    assert not outside["converged"] and outside["status"] == "target_outside_retained_forward_span"
    wrong_direction = solver.solve(np.array([-1., 0.]), max_iterations=50)
    assert not wrong_direction["converged"]
    assert wrong_direction["status"] == "iteration_budget_exhausted"


def test_native_gcml_external_fixed_scores_do_not_use_global_inverse_weights():
    import torch
    from cmnav.data.graph_benchmarks import build_benchmark
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    graph = build_benchmark({"family": "directed_cycle", "n_states": 3})
    model = GenerativeCognitiveMapLearner(3, graph.edges, dimension=3)
    model.Q = torch.eye(3)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    model.W.fill_(float("nan"))
    _, result = model.plan_with_diagnostics(0, 2, graph.outgoing()[0], [1.] * 3, candidates=1, horizon=4,
                                           noise_scale=0, utility_reference="initial", fixed_utilities=torch.tensor([1., 1., 0.]))
    assert result["selected_candidate_id"] == 0
    assert result["candidates"][0]["actions"] == [0, 1]
    assert result["planning"]["global_W_used"] is False
    with pytest.raises(ValueError):
        model.plan_with_diagnostics(0, 2, graph.outgoing()[0], [1.] * 3, fixed_utilities=torch.ones(3))


def test_noisy_sampling_on_positive_flow_support_preserves_two_distinct_goal_routes():
    import torch
    from cmnav.data.graph_benchmarks import bidirected_graph
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
    graph = bidirected_graph(4, [(0, 1), (0, 2), (1, 3), (2, 3)], family="diamond")
    model = GenerativeCognitiveMapLearner(4, graph.edges, dimension=4)
    model.Q = torch.eye(4)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    flow = torch.tensor([.5 if pair in [(0, 1), (0, 2), (1, 3), (2, 3)] else 0. for pair in graph.edges])
    model.reset_planning_rng(91)
    _, result = model.plan_with_diagnostics(0, 3, graph.outgoing()[0], [1.] * len(graph.edges),
                  candidates=64, horizon=4, noise_scale=1., utility_reference="initial", fixed_utilities=flow,
                  global_action_mask=flow > 0, noise_schedule="indexed_full")
    assert all(audit_graph_actions(c["actions"], 0, 3, graph.edges, [1.] * len(graph.edges))["graph_arrived"] for c in result["candidates"])
    assert len({tuple(c["actions"]) for c in result["candidates"]}) == 2
    model.G.zero_()
    _, missing_gate = model.plan_with_diagnostics(0, 3, graph.outgoing()[0], [1.] * len(graph.edges),
                  candidates=8, horizon=4, noise_scale=1., utility_reference="initial", fixed_utilities=flow,
                  global_action_mask=flow > 0, noise_schedule="indexed_full")
    assert missing_gate["selected_candidate_id"] is None


@pytest.mark.parametrize("method", ["hierarchical_model_search", "hierarchical_dijkstra_model_search"])
def test_hierarchy_fallback_repairs_missing_macro_without_resetting_budget(method):
    import torch
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.evaluation.hierarchical_gcml import run_graph_task
    graph = BenchmarkGraph(3, ((0, 1), (1, 2)), "directed_path")
    model = GenerativeCognitiveMapLearner(3, graph.edges, dimension=3)
    model.Q = torch.eye(3)
    model.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    model.G = model._availability.clone()
    hierarchy = {"n_states": 3, "landmark_nodes": [1, 2], "edges": [], "macro_edges": [],
                 "attachments": {"entry": [[{"landmark": 0, "landmark_node": 1, "median_steps": 1}], [], []],
                                 "exit": [[], [], []]}}
    settings = {"noise_scale": 0, "local_horizon": 1, "flat_horizon": 3, "search_goal_test": "discovery",
                "model_search_direct_policy": "fallback_if_needed", "max_model_transitions": 3}
    arguments = {"method": method, "low_model": model, "hierarchy": hierarchy,
                 "start": 0, "goal": 2, "low_edges": list(graph.edges), "seed": 7}
    repaired = run_graph_task(**arguments, config=settings)
    assert repaired["success"] and repaired["nodes"] == [0, 1, 2]
    assert repaired["recovery"]["reason_before"] == "no_high_plan"
    assert repaired["recovery"]["model_transitions_before"] == 1
    assert repaired["model_transitions"] == 3
    assert repaired["queries"][-1]["phase"] == "fallback_goal"
    limited = run_graph_task(**arguments, config={**settings, "max_model_transitions": 2})
    assert not limited["success"] and limited["reason"] == "model_budget_exhausted"
    assert limited["model_transitions"] == 2
    no_recovery = run_graph_task(**arguments, config={**settings, "model_search_direct_policy": "skip"})
    assert not no_recovery["success"] and no_recovery["recovery"] is None
