import torch

from cmnav.evaluation.partitioned_cml import fixed_macro_flow
from cmnav.evaluation.interface_feedback import constrained_interface
from cmnav.methods.gcml import GenerativeCognitiveMapLearner


def test_macro_flow_respects_directions_and_reaches_target():
    edges = [(0, 1), (1, 2), (2, 0)]
    model = GenerativeCognitiveMapLearner(3, edges, dimension=3)
    model.Q = torch.eye(3)
    result = fixed_macro_flow(model, edges, 0, 2)
    assert result["actions"] == [0, 1]
    assert result["flow"][2] < 1e-6


def test_feedback_prunes_macro_rows_without_mutating_original_weights():
    edges = [(0, 1), (1, 2), (0, 2)]
    model = GenerativeCognitiveMapLearner(3, edges, dimension=4)
    weights = model.W.clone()
    interface = {"edges": edges, "macros": [{"action": index} for index in range(3)], "stats": {"macro_actions": 3}}
    pruned, reduced = constrained_interface(interface, model, {1})
    assert reduced.edges == ((0, 1), (0, 2))
    assert torch.equal(reduced.W, weights[[0, 2]])
    assert torch.equal(model.W, weights)
    assert pruned["stats"]["macro_actions"] == 2
    assert len(interface["edges"]) == 3
