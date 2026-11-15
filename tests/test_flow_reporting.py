import copy
import hashlib

import numpy as np
import pytest
import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.reporting.flow_sampling import _audit_plan, support_properties


def test_support_certificate_distinguishes_reachable_cycles_and_dead_ends():
    graph = BenchmarkGraph(6, ((0, 1), (1, 2), (2, 1), (1, 3), (4, 5), (5, 4)), "probe")
    cycle = support_properties(graph, 0, 3, [1, 1, 1, 1, 0, 0])
    assert cycle["goal_reachable"] and not cycle["reachable_support_is_acyclic"]
    dead_end = support_properties(graph, 0, 3, [1, 1, 0, 1, 0, 0])
    assert dead_end["goal_reachable"] and dead_end["reachable_support_is_acyclic"]
    assert dead_end["non_goal_terminals"] == [2]
    valid = support_properties(graph, 0, 3, [1, 0, 0, 1, 1, 1])
    assert valid["goal_reachable"] and valid["reachable_support_is_acyclic"]
    assert valid["non_goal_terminals"] == []  # unreachable cycles cannot affect this query


@pytest.fixture
def sampled_diamond():
    graph = BenchmarkGraph(4, ((0, 1), (0, 2), (1, 3), (2, 3)), "diamond")
    learner = GenerativeCognitiveMapLearner(4, graph.edges, dimension=4)
    learner.Q = torch.eye(4)
    learner.V = torch.tensor(graph.incidence(), dtype=torch.float32)
    learner.G = learner._availability.clone()
    learner.reset_planning_rng(91)
    _, plan = learner.plan_with_diagnostics(0, 3, graph.outgoing()[0], [1.] * 4,
        candidates=4, horizon=8, noise_scale=.2, utility_reference="initial",
        fixed_utilities=torch.full((4,), .5), global_action_mask=torch.ones(4, dtype=torch.bool),
        noise_schedule="indexed_full")
    audits = [audit_graph_actions(c["actions"], 0, 3, graph.edges, [1.] * 4) for c in plan["candidates"]]
    distinct = len({tuple(c["actions"]) for c in plan["candidates"]})
    record = {"task": {"start": 0, "goal": 3, "success": True, "goal_candidates": 4,
                       "distinct_goal_routes": distinct, "model_transitions": 8},
              "planning": plan, "audits": audits}
    source = {"task": {"start": 0, "goal": 3}, "solver": {"converged": True, "flow": [.5] * 4}}
    condition = {"name": "noise02_support", "noise_scale": .2, "support_mask": True}
    protocol = {"candidates": 4, "positive_threshold": 1e-6}
    decision_seed = int.from_bytes(hashlib.sha256(b"cmnav.gcml.indexed_full.v1:91:1").digest()[:8], "big")
    noise = torch.randn((8, 4, 4), generator=torch.Generator().manual_seed(decision_seed))
    model = (learner.Q.numpy(), learner.V.numpy(), learner.G.numpy(),
             (learner.G @ learner.Q).double().numpy(), 1.)
    return record, source, condition, protocol, model, graph, noise, decision_seed


def test_sampling_audit_checks_every_requested_candidate(sampled_diamond):
    counts, length, error, steps = _audit_plan(*sampled_diamond)
    assert counts["goal_candidates"] == counts["requested_candidates"] == 4
    assert length == 2 and steps == counts["model_transitions"] == 8
    assert error == 0


@pytest.mark.parametrize("tamper", ["noise", "mask", "selection"])
def test_sampling_audit_rejects_plausible_but_altered_records(sampled_diamond, tamper):
    args = list(sampled_diamond)
    args[0] = copy.deepcopy(args[0])
    plan = args[0]["planning"]
    if tamper == "noise":
        plan["candidates"][0]["steps"][0]["eligible_noise"][0] += .1
    elif tamper == "mask":
        plan["planning"]["global_action_mask"][0] = False
    else:
        plan["selected_candidate_id"] = 3
    with pytest.raises(ValueError):
        _audit_plan(*args)
