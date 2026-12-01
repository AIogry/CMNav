import numpy as np

from cmnav.workflows.identity_closure import policy_reachability, execute_scores


def test_policy_basin_matches_directed_chain_rollout():
    edges = [(0, 1), (1, 2)]
    incidence = np.asarray([[-1, 0], [1, -1], [0, 1]], dtype=float)
    inverse = np.linalg.pinv(incidence)
    successful, _, _ = policy_reachability(inverse, 3, edges)
    for source in range(3):
        for goal in range(3):
            result = execute_scores(3, edges, [1, 1], inverse, source, goal, "current")
            assert successful[source, goal] == result["success"]


def test_physical_goal_alias_is_absorbing_even_if_observation_goal_is_unreachable():
    edges = [(0, 1), (1, 2), (2, 1)]
    inverse = np.zeros((3, 4))
    exact, _, _ = policy_reachability(inverse, 4, edges)
    aliases = np.eye(4, dtype=bool)
    aliases[1, 3] = aliases[3, 1] = True
    physical, _, _ = policy_reachability(inverse, 4, edges, goal_sets=aliases)
    assert not exact[0, 3]
    assert physical[0, 3]
    assert np.all(physical | ~exact)
