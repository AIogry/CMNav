import numpy as np
import pytest

from cmnav.reporting.verified_macro_training import audit_high_imagination, paired_outcomes


def test_same_success_total_can_hide_changed_pairs_and_unmatched_path_lengths():
    def task(success, steps):
        return {"success": success, "graph_steps": steps, "model_decisions": steps + 1}
    left = {(0,1):task(True,5), (1,2):task(False,200), (1,3):task(True,7)}
    right = {(1,2):task(True,60), (0,1):task(False,10), (1,3):task(True,6)}
    delta = paired_outcomes(left, right)
    assert delta["wins"] == delta["losses"] == 1
    assert delta["left_steps_on_joint"] == 7 and delta["right_steps_on_joint"] == 6
    assert delta["left_model_decisions_on_joint"] == 8


def test_graph_valid_candidate_can_still_have_an_impossible_learned_readout():
    q = np.eye(2, dtype=np.float32)
    diff = (q[:,1]-q[:,0])[:,None]
    model = {"Q":q, "V":diff, "W":diff.T / 2, "G":np.array([[1.,0.]], np.float32)}
    step = {"index":0, "action":0, "eligible_edges":[0], "eligible_noise":[0.],
            "eligible_normalized_utilities":[1.], "eligible_raw_utilities":[1.],
            "eligible_affordances":[1.], "decoded_state_after":1, "nearest_distance":0.}
    plan = {"planning":{"first_step_mask":"true_current_outgoing", "candidates":1},
            "candidate_edges":[0], "candidates":[{"id":0, "actions":[0], "steps":[step]}]}
    record = {"attachments":{"entry":11, "exit":12}, "high_plan":{"planning":plan}}
    interface = {"port_nodes":[11,12], "edges":[[0,1]]}
    assert audit_high_imagination(record, model, interface)["gcml_first_candidate_model_steps"] == 1
    step["eligible_raw_utilities"] = [2.]
    with pytest.raises(ValueError, match="frozen model"):
        audit_high_imagination(record, model, interface)
