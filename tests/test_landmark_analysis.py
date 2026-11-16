"""Changed plans must re-map fixed tasks by state, not reuse trajectory IDs."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cmnav.research_data import tasks

spec = importlib.util.spec_from_file_location('landmark_analysis', Path(__file__).parents[1] /
                                            'scripts/analyze_landmark_experiment.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def pose(x):
    return {'position': [x, 0, 0], 'rotation_xyzw': [0, 0, 0, 1]}


def rows(mapping):
    return {tid: {'truth': [pose(x) for x in xs], 'transitions': [{'action': 'MOVE_FORWARD'}
            for _ in range(len(xs) - 1)]} for tid, xs in mapping.items()}


def episode():
    return {'start_position': [0, 0, 0], 'start_rotation': [0, 0, 0, 1],
            'goals': [{'position': [2, 0, 0], 'radius': .2}]}


@pytest.fixture(autouse=True)
def euclidean_distances(monkeypatch):
    monkeypatch.setattr(tasks, 'distance', lambda pf, a, b: float(np.linalg.norm(np.asarray(a) - b)))


def test_changed_ids_require_new_witness_and_preserve_direction():
    memory = rows({'old_id': [5, 6], 'new_x': [0, 1], 'new_y': [1, 2]})
    joints = [{'source': ['new_x', 1], 'destination': ['new_y', 0]}]
    result = analysis.query_support(memory, joints, None, episode())
    assert result['status'] == 'graph_supported_pending_replay'
    assert result['start'] == ('new_x', 0)
    assert result['source_runs'] == 2 and result['actions'] == 2
    assert all(e['source'] != 'old_id' for e in result['path'])
    result = analysis.query_support(memory, [], None, episode())
    assert result['status'] == 'not_supported_no_registered_graph_route'


def test_nearby_pose_does_not_create_free_alignment_edge():
    memory = rows({'a': [.1, 1], 'b': [1, 2]})
    result = analysis.query_support(memory, [{'source': ['a', 1], 'destination': ['b', 0]}], None, episode())
    assert result['status'] == 'not_supported_no_certified_exact_start'


def test_whole_raw_experience_retires_mechanism_label():
    result = analysis.query_support(rows({'a': [0, 1, 2]}), [], None, episode())
    assert result['status'] == 'retired_ordered_raw_experience_exists'


def test_unobserved_goal_is_not_called_physically_unreachable():
    result = analysis.query_support(rows({'a': [0, 1]}), [], None, episode())
    assert result['status'] == 'not_supported_goal_region_unobserved'


def test_one_factor_gate_rejects_simultaneous_segment_change():
    base = {'scene_id': 'x', 'geometry_sha256': 'g', 'fingerprints': {'a': 'h'}, 'scope': {},
        'candidates': [[0, 0, 0]], 'root_pose': pose(0),
        'config': {'planning': {'max_landmarks': 16}, 'execution': {'segment_actions': 96},
                   'collection': {'trajectories': 24, 'actions_per_trajectory': 160},
                   'environment_config': {'environment': {'gpu_device_id': 0}}}}
    updated = deepcopy(base)
    updated['config']['planning']['max_landmarks'] = 32
    assert all(analysis.check_plans(base, updated).values())
    updated['config']['execution']['segment_actions'] = 192
    with pytest.raises(ValueError, match='Invalid landmark comparison'):
        analysis.check_plans(base, updated)
