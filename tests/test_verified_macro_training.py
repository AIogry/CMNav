import pytest
import torch

from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.workflows.verified_macro_training import project_macro_model, project_macro_replay


def test_projection_splits_at_removed_edge_and_reset_even_with_same_endpoint():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    source = {'trajectories': [{'transitions': [[0,0,1],[1,1,2],[2,2,3]]},
                               {'transitions': [[3,3,0],[0,0,1]]}]}
    result = project_macro_replay(source, edges, [2,0,3])
    assert result['edge_counts'] == [1,2,1]
    assert [r['transitions'] for r in result['trajectories']] == [[[0,1,1]],[[2,0,3]],[[3,2,0],[0,1,1]]]
    assert [(r['source_trajectory'],r['source_start_step']) for r in result['trajectories']] == [(0,0),(0,2),(1,0)]
    source['trajectories'][0]['transitions'][1] = [3,1,2]
    with pytest.raises(ValueError, match='disagree'):
        project_macro_replay(source, edges, [2,0,3])


def test_projected_scores_predictions_and_gate_match_retained_action_identities():
    model = GenerativeCognitiveMapLearner(4, [(0,1),(0,2),(1,3),(2,3)], dimension=8, seed=41)
    retained = [3,0,2]
    projected = project_macro_model(model, retained)
    assert projected.edges == tuple(model.edges[a] for a in retained)
    torch.testing.assert_close(projected.action_scores(0,3), model.action_scores(0,3)[retained])
    torch.testing.assert_close(projected.G @ projected.Q, (model.G @ model.Q)[retained])
    torch.testing.assert_close(projected.Q[:,2]+projected.V[:,0], model.Q[:,2]+model.V[:,3])
    projected.W.zero_()
    assert torch.count_nonzero(model.W) > 0
