"""Budget comparisons must expose divergent prefixes and retire leaked tasks."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from cmnav.research_data import tasks


spec = importlib.util.spec_from_file_location('budget_analysis', Path(__file__).parents[1] /
                                            'scripts/analyze_budget_experiment.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def pose(x):
    return {'position': [x, 0, 0], 'rotation_xyzw': [0, 0, 0, 1]}


def run(traces):
    rows, content = {}, {}
    for tid, xs in traces.items():
        truth = [pose(x) for x in xs]
        actions = ['MOVE_FORWARD'] * (len(xs) - 1)
        rows[tid] = {'truth': truth, 'transitions': [{'action': a} for a in actions]}
        content[tid] = {'actions': actions, 'poses': truth,
                        'frames': [{'rgb': f'rgb_{x}', 'depth': f'depth_{x}'} for x in xs]}
    return {'run': '/synthetic', 'rows': rows, 'content': content,
            'attachments': [{'source': ['a', 1], 'destination': ['b', 0]}]}


@pytest.fixture
def baseline():
    return run({'a': [0, 1], 'b': [1, 2]})


@pytest.fixture
def suite():
    return {'status': 'present', 'path': '/original/tasks/suite.json',
            'episodes': [{'episode_id': 'original', 'start_position': [0, 0, 0],
                          'start_rotation': [0, 0, 0, 1], 'goals': [{'position': [2, 0, 0], 'radius': .2}]}],
            'evidence': {'original': {'start': ['a', 0], 'source_runs': 2, 'actions': 2}},
            'replay_path': '/original/replay/replay.json',
            'replay': {'status': 'passed', 'tasks': [{'task_id': 'original', 'passed': True}]}}


@pytest.fixture(autouse=True)
def euclidean_geodesics(monkeypatch):
    monkeypatch.setattr(tasks, 'distance', lambda pf, a, b: float(np.linalg.norm(np.asarray(a) - b)))


def test_prefix_checks_all_actions_poses_and_each_sensor(baseline):
    larger = deepcopy(baseline)
    larger['content']['c'] = deepcopy(larger['content']['b'])
    clean = analysis.compare_prefix(baseline, larger)
    assert clean['identical_shared_prefix']
    assert clean['checked'] == {'actions': 2, 'poses': 4, 'rgbd_files': 8}
    larger['content']['a']['actions'][0] = 'TURN_LEFT'
    larger['content']['b']['poses'][1]['position'][0] += .01
    larger['content']['a']['frames'][0]['depth'] = 'different-depth'
    result = analysis.compare_prefix(baseline, larger)
    assert not result['identical_shared_prefix']
    assert result['difference_counts'] == {'actions': 1, 'poses': 1, 'rgbd': 1, 'identity_joints': 0}
    assert result['repeated_prefix_actions'] is None
    assert result['max_paired_position_error_m'] == pytest.approx(.01)
    assert result['differences']['rgbd'][0]['sensor'] == 'depth'


def test_missing_trajectory_and_identity_joint_cannot_pass(baseline):
    larger = deepcopy(baseline)
    del larger['content']['b']
    larger['attachments'] = []
    result = analysis.compare_prefix(baseline, larger)
    assert not result['identical_shared_prefix']
    assert not result['same_trajectory_order']
    assert result['difference_counts']['identity_joints'] == 1
    assert result['difference_counts']['rgbd'] == 5  # missing length + four files


def test_new_full_raw_route_retires_original_task(baseline, suite):
    updated = run({'a': [0, 1], 'b': [1, 2], 'c': [0, 1, 2]})
    prefix = analysis.compare_prefix(baseline, updated)
    result = analysis.check_retention(baseline, updated, suite, prefix,
                                     {'identical_required_fields': True}, None)
    item = result['tasks'][0]
    assert item['status'] == 'retired_ordered_raw_experience_exists'
    assert item['raw_solution'] == {'trajectory_id': 'c', 'start_index': 0, 'goal_index': 2}
    assert item['new_physical_replay_performed'] is False


def test_retained_task_cites_only_original_replay(baseline, suite):
    updated = run({'a': [0, 1], 'b': [1, 2], 'c': [3, 4]})
    result = analysis.check_retention(baseline, updated, suite,
        analysis.compare_prefix(baseline, updated), {'identical_required_fields': True}, None)
    item = result['tasks'][0]
    assert item['status'] == 'retained_with_original_replay_reference'
    assert item['updated_registered_graph_min_source_runs'] == 2
    assert item['new_physical_replay_performed'] is False
    assert item['original_reference']['replay'] == '/original/replay/replay.json'


def test_changed_prefix_never_inherits_original_replay(baseline, suite):
    updated = deepcopy(baseline)
    updated['content']['a']['frames'][0]['rgb'] = 'different-view'
    result = analysis.check_retention(baseline, updated, suite,
        analysis.compare_prefix(baseline, updated), {'identical_required_fields': True}, None)
    assert result['tasks'][0]['status'] == 'unknown_prefix_changed'
    assert 'original_reference' not in result['tasks'][0]


def test_missing_original_replay_does_not_become_passed(baseline, suite):
    suite['replay'] = None
    result = analysis.check_retention(baseline, baseline, suite,
        analysis.compare_prefix(baseline, baseline), {'identical_required_fields': True}, None)
    assert result['tasks'][0]['status'] == 'unknown_missing_passed_original_replay'
    assert result['tasks'][0]['original_reference']['replay'] is None


def test_geometry_mismatch_blocks_reuse_of_old_pathfinder(baseline, suite):
    updated = run({'a': [0, 1], 'b': [1, 2], 'c': [0, 2]})
    result = analysis.check_retention(baseline, updated, suite,
        analysis.compare_prefix(baseline, updated), {'identical_required_fields': False}, None)
    assert result['tasks'][0]['status'] == 'unknown_plan_mismatch'
    assert result['tasks'][0]['raw_solution'] is None


def test_plan_budget_change_allowed_candidate_change_exposed():
    plan = {'scene_id': 'scene', 'geometry_sha256': 'g', 'fingerprints': {'mesh': 'sha'},
            'scope': {'island': 1}, 'candidates': [[0, 0, 0]], 'landmarks': [pose(0)],
            'root_pose': pose(0), 'config': {'seed': 1, 'collection': {'trajectories': 6},
            'environment_config': {'environment': {'gpu_device_id': 0}}}}
    second = deepcopy(plan)
    second['config']['collection']['trajectories'] = 24
    second['config']['environment_config']['environment']['gpu_device_id'] = 1
    assert analysis.compare_plans(plan, second)['identical_required_fields']
    second['candidates'] = [[1, 0, 0]]
    result = analysis.compare_plans(plan, second)
    assert not result['identical_required_fields']
    assert not result['checks']['candidates']


def test_existing_output_refused_before_reading_inputs(tmp_path):
    with pytest.raises(FileExistsError):
        analysis.analyze(tmp_path / 'missing.json', tmp_path, tmp_path)
