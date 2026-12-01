import numpy as np

from cmnav.data.visual_trajectories import causal_history, cross_trajectory_candidates
from cmnav.methods.contextual_transition import ContextualTransitionLearner
from cmnav.evaluation.visual_stitching import select_precision_threshold, evaluate_composition


def test_history_is_causal_and_does_not_cross_reset():
    features = np.eye(6, dtype=np.float32)
    trajectories = [{"offset": 0, "observations": 3}, {"offset": 3, "observations": 3}]
    transitions = np.asarray([[0, 0, 1], [1, 1, 2], [3, 2, 4], [4, 0, 5]])
    history, actions = causal_history(features, trajectories, transitions)
    assert np.array_equal(history[3], features[3])
    assert history[4, :3].sum() == 0
    assert history[1, 2:].sum() == 0
    assert actions[3].sum() == 0


def test_candidates_never_connect_frames_within_same_trajectory():
    features = np.asarray([[1, 0], [1, 0], [0, 1], [1, 0]], dtype=np.float32)
    identities = np.asarray([0, 0, 1, 1])
    pairs = cross_trajectory_candidates(features, identities, neighbors=3)
    assert all(identities[source] != identities[target] for source, target in pairs)
    assert len({tuple(pair) for pair in pairs}) == len(pairs)


def test_conditioned_increment_can_learn_shared_primitive_effect():
    generator = np.random.default_rng(3)
    initial = generator.normal(size=(60, 4)).astype(np.float32)
    effect = np.asarray([.3, -.2, .1, .4], dtype=np.float32)
    states = np.concatenate([initial, initial + effect])
    history = np.zeros_like(states)
    transitions = np.asarray([[index, 0, index + 60] for index in range(60)])
    model = ContextualTransitionLearner(4, seed=7)
    result = model.fit(states, history, transitions, epochs=100)
    assert result["history"][-1]["forward_mse"] < .01 * result["history"][-1]["zero_increment_mse"]


def test_threshold_selection_keeps_all_tied_scores_together():
    result = select_precision_threshold([.99, .99, .5], [True, False, True], precision=.9, minimum_links=1)
    assert not result["feasible"]
    assert result["threshold"] > .99


def test_false_identity_can_create_a_route_but_is_not_certified():
    session = {"frames": [None] * 4, "transitions": np.asarray([[0, 0, 1], [2, 0, 3]])}
    exact = np.eye(4, dtype=bool)
    queries = [{"start": 0, "goal": 3, "id": "cross"}]
    absent = evaluate_composition(session, np.empty((0, 2), dtype=int), [], {"exact_identity": exact}, queries)
    invented = evaluate_composition(session, np.asarray([[1, 2]]), [True], {"exact_identity": exact}, queries)
    assert absent["routes_found"] == 0
    assert invented["routes_found"] == 1
    assert invented["routes_with_only_exact_pose_links"] == 0
    assert invented["queries"][0]["action_cost"] == 2
