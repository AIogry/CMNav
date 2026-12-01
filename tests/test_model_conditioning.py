import numpy as np
import torch

from cmnav.analysis.model_conditioning import checkpoint_conditioning
from cmnav.workflows.identity_closure import policy_reachability


def save_exact_model(path, edges):
    encoding = torch.eye(3)
    difference = torch.stack([encoding[:, target] - encoding[:, source] for source, target in edges], dim=1)
    inverse = torch.linalg.pinv(difference.double()).float()
    availability = torch.zeros((len(edges), 3))
    for action, (source, _) in enumerate(edges):
        availability[action, source] = 1.
    torch.save({"Q": encoding, "V": difference, "W": inverse, "G": availability,
                "n_states": 3, "dimension": 3, "edges": edges}, path)
    return inverse.numpy()


def test_conditioning_matches_analytic_chain_spectrum(tmp_path):
    path = tmp_path / "chain.pt"
    save_exact_model(path, [(0, 1), (1, 2)])
    result = checkpoint_conditioning(path)
    assert result["difference_rank"] == result["incidence_rank"] == 2
    assert np.isclose(result["difference_condition"], np.sqrt(3))
    assert result["relative_inverse_squared_error"] < 1e-12
    assert result["relative_forward_squared_error"] == 0
    assert result["prototype_G_false_positive"] == result["prototype_G_false_negative"] == 0


def test_rank_floor_is_not_itself_a_navigation_failure_certificate(tmp_path):
    path = tmp_path / "cycle.pt"
    edges = [(0, 1), (1, 2), (2, 0)]
    inverse = save_exact_model(path, edges)
    result = checkpoint_conditioning(path)
    assert np.isclose(result["relative_inverse_squared_error"], 1 / 3)
    assert np.isclose(result["numerical_rank_relative_error_floor"], 1 / 3)
    reachable, _, _ = policy_reachability(inverse, 3, edges)
    assert reachable.all()
