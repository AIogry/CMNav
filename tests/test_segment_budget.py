"""Control boundaries, real interaction cost and mismatches must stay visible."""
from copy import deepcopy
import io
import json

import numpy as np
import pytest

from cmnav.research_data.segment_budget import compare_prefix, execute_arm, observation_hashes


class Env:
    episode_over = False

    def __init__(self, fail=False):
        self.x = 0
        self.fail = fail

    def observation(self):
        return {'rgb': np.full((2, 2, 3), self.x, dtype=np.uint8),
                'depth': np.full((2, 2), self.x, dtype=np.float32)}

    def reset(self):
        self.x = 0
        return self.observation()

    def step(self, action):
        if self.fail:
            raise RuntimeError('injected physical step failure')
        if action == 'MOVE_FORWARD':
            self.x += 1
        return self.observation()

    def audit(self):
        return {'position': [self.x, 0, 0], 'rotation_xyzw': [0, 0, 0, 1],
                'collisions': {'is_collision': False}}


class Follower:
    def __init__(self, action=1):
        self.action = action

    def get_next_action(self, target):
        return self.action


def case(target=10):
    return {'start_position': [0, 0, 0], 'start_rotation_xyzw': [0, 0, 0, 1],
            'target_position': [target, 0, 0], 'arrival_radius_m': .2,
            'progress_epsilon_m': .05, 'no_progress_actions': 24}


def run(cap, target=10, follower=None, env=None):
    stream = io.StringIO()
    result = execute_arm(env or Env(), lambda e: follower or Follower(),
        lambda a, b: abs(a[0] - b[0]), case(target), cap, stream)
    return result, [json.loads(line) for line in stream.getvalue().splitlines()]


def test_cap_changes_only_tail_and_arrival_precedes_cap():
    short, _ = run(4)
    long, _ = run(10)
    longer, _ = run(12)
    assert short['status'] == 'segment_budget'
    assert long['status'] == longer['status'] == 'arrived'
    assert long['completed_actions'] == longer['completed_actions'] == 10
    assert compare_prefix(short, long)['matched']
    assert compare_prefix(long, longer)['matched']
    assert len(long['observations']) == 11
    assert 'STOP' not in long['actions']


def test_follower_turns_consume_cap_and_no_progress_budget():
    capped, _ = run(12, follower=Follower(2))
    stalled, _ = run(288, follower=Follower(2))
    assert capped['status'] == 'segment_budget' and capped['completed_actions'] == 12
    assert stalled['status'] == 'no_progress' and stalled['completed_actions'] == 24
    assert stalled['forward_actions'] == 0


def test_failed_physical_step_is_journaled_and_costed():
    result, journal = run(96, env=Env(fail=True))
    assert result['status'] == 'execution_error'
    assert result['action_calls_attempted'] == 1 and result['completed_actions'] == 0
    assert result['reset_calls_attempted'] == 1
    assert [x['operation'] for x in journal] == ['reset_attempt', 'observation', 'action_attempt', 'arm_finished']


def test_outside_radius_stop_is_failure_not_arrival_or_fake_action():
    result, _ = run(96, follower=Follower(0))
    assert result['status'] == 'follower_stop_outside_radius'
    assert result['action_calls_attempted'] == 0


def test_shortened_or_changed_source_never_passes_prefix_check():
    long, _ = run(6)
    short, _ = run(4)
    comparison = compare_prefix(long, short)
    assert not comparison['matched']
    assert comparison['difference_counts'] == {'actions': 2, 'poses': 2, 'rgbd': 4}
    changed = deepcopy(long)
    changed['actions'][3] = 'TURN_RIGHT'
    changed['observations'][2]['position'][0] += .01
    changed['observations'][1]['rgbd_sha256']['depth'] = 'different'
    comparison = compare_prefix(long, changed)
    assert comparison['difference_counts'] == {'actions': 1, 'poses': 1, 'rgbd': 1}


def test_start_pose_mismatch_costs_reset_without_fabricated_transition():
    registered = case()
    registered['start_position'] = [1, 0, 0]
    result = execute_arm(Env(), lambda e: Follower(), lambda a, b: abs(a[0]-b[0]),
                         registered, 96, io.StringIO())
    assert result['status'] == 'execution_error'
    assert result['reset_calls_attempted'] == 1
    assert result['action_calls_attempted'] == 0
    assert result['observations'] == []


def test_t_plus_one_contract_is_required_for_comparison():
    result, _ = run(4)
    malformed = deepcopy(result)
    malformed['observations'].pop()
    with pytest.raises(ValueError, match='T\\+1'):
        compare_prefix(result, malformed)


def test_habitat_singleton_depth_and_stored_depth_are_pixel_equivalent():
    observation = Env().observation()
    runtime = {**observation, 'depth': observation['depth'][:, :, None]}
    assert observation_hashes(observation) == observation_hashes(runtime)
    runtime['depth'] = runtime['depth'].copy()
    runtime['depth'][0, 0, 0] = 1.0
    assert observation_hashes(observation)['depth'] != observation_hashes(runtime)['depth']
