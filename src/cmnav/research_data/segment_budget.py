"""Registered, privileged fixed-start waypoint-cap experiments.

No learning records or identity edges are created. Every reset/action attempt
is journaled before calling Habitat; non-arrival and prefix differences are
results, not reasons to resample. All arms use the same environment safety
budget; only the coordinator's navigation-action cap changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np

from cmnav.runner import _versions
from cmnav.trajectories import TrajectoryReader, _arrays
from .audit import load_run
from .collector import OracleEnvironment, make_start
from .common import (_now, _save, _sha, certified, distance,
                     geometry_digest, pose_error, source_state)


def observation_hashes(observation):
    # The writer accepts Habitat HxWx1 depth and stores HxW. Compare the same
    # canonical contract, not the incidental in-memory channel dimension.
    rgb, depth = _arrays(observation)
    result = {}
    for name, value in {'rgb': rgb, 'depth': depth}.items():
        array = np.ascontiguousarray(value)
        h = hashlib.sha256()
        h.update(json.dumps([array.dtype.str, list(array.shape)]).encode())
        h.update(array.tobytes())
        result[name] = h.hexdigest()
    return result


def verify_completed_experiment(output, verification_output):
    """CPU proof for frozen journals, including the legacy singleton-depth hash.

    A legacy runtime hash is checked against the original pixels with exactly
    the HxWx1 shape allowed by TrajectoryWriter. No pixels or seals are changed,
    and no new physical interactions are performed by this verification.
    """
    import habitat_sim
    output, verification_output = Path(output).resolve(), Path(verification_output).resolve()
    if verification_output.exists():
        raise FileExistsError(verification_output)
    seal = json.loads((output / 'seal.json').read_text())
    for name, expected in seal['files'].items():
        path = (output / name).resolve()
        if not path.is_relative_to(output) or _sha(path) != expected:
            raise ValueError('Diagnostic sealed output changed')
    inventory = json.loads((output / 'source_inventory.json').read_text())
    for name, expected in inventory['files_sha256'].items():
        if _sha(Path(name)) != expected:
            raise ValueError('Diagnostic input changed')
    summary = json.loads((output / 'summary.json').read_text())
    checks, total_actions, total_resets, legacy_matches = [], 0, 0, 0
    for item in summary['cases']:
        case = item['case']
        source_run = Path(case['source_run'])
        reader = TrajectoryReader(source_run / 'trajectories' / case['trajectory_id'])
        original_truth = [json.loads(line) for line in (source_run / 'audit' / (case['trajectory_id'] + '.jsonl')).read_text().splitlines()]
        original_actions = [json.loads(line)['action'] for line in (source_run / 'trajectories' / case['trajectory_id'] / 'transitions.jsonl').read_text().splitlines()]
        plan = json.loads((source_run / 'audit/plan.json').read_text())
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(plan['navmesh']) or geometry_digest(pf) != plan['geometry_sha256']:
            raise ValueError('Cannot independently verify geometry')
        arm_traces = []
        variants = []
        for i in range(case['start_index'], case['failure_index'] + 1):
            observation = reader.observation(i)
            canonical = observation_hashes(observation)
            depth = np.ascontiguousarray(observation['depth'][:, :, None])
            h = hashlib.sha256()
            h.update(json.dumps([depth.dtype.str, list(depth.shape)]).encode())
            h.update(depth.tobytes())
            variants.append((canonical, h.hexdigest()))
        for arm in item['arms']:
            folder = output / case['case_id']
            trace = json.loads((folder / f"cap_{arm['cap']}.json").read_text())
            arm_traces.append(trace)
            journal = [json.loads(line) for line in (folder / f"cap_{arm['cap']}.jsonl").read_text().splitlines()]
            n = len(trace['actions'])
            operations = ['reset_attempt', 'observation'] + [op for _ in range(n) for op in ('action_attempt', 'observation')] + ['arm_finished']
            if [j['operation'] for j in journal] != operations:
                raise ValueError('Unexpected action journal order/accounting')
            recorded_actions = [j['action'] for j in journal if j['operation'] == 'action_attempt']
            recorded_observations = [{k: v for k, v in j.items() if k != 'operation'} for j in journal if j['operation'] == 'observation']
            if (recorded_actions != trace['actions'] or recorded_observations != trace['observations']
                    or n != trace['action_calls_attempted'] or trace['reset_calls_attempted'] != 1
                    or n > arm['cap'] or n < 96):
                raise ValueError('Journal and arm result differ')
            if trace['status'] == 'arrived':
                if trace['final_distance_m'] > case['arrival_radius_m']:
                    raise ValueError('False arrival')
            elif trace['status'] != 'segment_budget' or n != arm['cap']:
                raise ValueError('Unverified termination')
            if any(o['geodesic_distance_m'] <= case['arrival_radius_m'] for o in trace['observations'][:-1]):
                raise ValueError('Continued after arrival')
            if trace['actions'][:96] != original_actions[case['start_index']:case['failure_index']]:
                raise ValueError('Source action/pose prefix differs')
            if not all(certified(a, b) for a, b in zip(original_truth[case['start_index']:case['failure_index'] + 1], trace['observations'])):
                raise ValueError('Source pose prefix differs')
            for obs in trace['observations']:
                if abs(distance(pf, obs['position'], case['target_position']) - obs['geodesic_distance_m']) > 1e-5:
                    raise ValueError('Recorded distance differs from independent PathFinder')
            used_legacy = 0
            for (canonical, legacy_depth), actual in zip(variants, trace['observations']):
                if actual['rgbd_sha256']['rgb'] != canonical['rgb']:
                    raise ValueError('RGB pixels differ from original')
                value = actual['rgbd_sha256']['depth']
                if value == canonical['depth']:
                    continue
                if value != legacy_depth:
                    raise ValueError('Depth pixels differ under both supported layouts')
                used_legacy += 1
            legacy_matches += used_legacy
            total_actions += n
            total_resets += 1
            checks.append({'case_id': case['case_id'], 'cap': arm['cap'], 'source_pixel_equivalence': True,
                           'legacy_singleton_depth_hashes': used_legacy, 'journal_verified': True,
                           'geodesic_distances_independently_verified': True})
        if len(arm_traces) != 3 or not all(compare_prefix(a, b)['matched'] for a, b in itertools.combinations(arm_traces, 2)):
            raise ValueError('Cross-cap action/pose/raw RGB-D prefixes differ')
    if len(checks) != 57:
        raise ValueError('Not all registered arms are present')
    verification_output.mkdir(parents=True)
    report = {'status': 'passed', 'created_at': _now(), 'source_output': str(output),
        'source_seal_sha256': _sha(output / 'seal.json'), 'arms': checks,
        'physical_actions_verified': total_actions, 'physical_resets_verified': total_resets,
        'legacy_depth_hashes_verified': legacy_matches, 'additional_physical_interactions': 0,
        'meaning': 'All source pixels agree exactly after the existing writer HxWx1-to-HxW representation rule; original false raw-layout flags remain preserved.',
        'verifier_source_sha256': _sha(Path(__file__))}
    _save(verification_output / 'verification.json', report)
    _save(verification_output / 'seal.json', {'files': {'verification.json': _sha(verification_output / 'verification.json')}})
    return verification_output / 'verification.json'


def compare_prefix(reference, actual):
    """Require all reference actions and observations, never only zip's overlap."""
    actions, observations = reference['actions'], reference['observations']
    if len(observations) != len(actions) + 1:
        raise ValueError('Reference is not T+1 aligned')
    if len(actual['observations']) != len(actual['actions']) + 1:
        raise ValueError('Actual is not T+1 aligned')
    differences = {'actions': 0, 'poses': 0, 'rgbd': 0}
    max_position = max_angle = 0.0
    for i, action in enumerate(actions):
        if i >= len(actual['actions']) or actual['actions'][i] != action:
            differences['actions'] += 1
    for i, obs in enumerate(observations):
        if i >= len(actual['observations']):
            differences['poses'] += 1
            differences['rgbd'] += 2
            continue
        observed = actual['observations'][i]
        error = pose_error(obs, observed)
        max_position = max(max_position, error['position_m'])
        max_angle = max(max_angle, error['angle_degrees'])
        differences['poses'] += int(not certified(obs, observed))
        differences['rgbd'] += sum(obs['rgbd_sha256'][k] != observed['rgbd_sha256'][k]
                                   for k in ('rgb', 'depth'))
    return {'matched': not any(differences.values()), 'difference_counts': differences,
            'checked_actions': len(actions), 'checked_observations': len(observations),
            'max_position_error_m': max_position, 'max_angle_error_degrees': max_angle,
            'pose_tolerance': {'position_m': 1e-5, 'angle_degrees': .001}}


def execute_arm(env, follower_factory, distance_fn, case, cap, journal,
                validate_runtime=lambda env: None):
    """Injectable execution boundary used by real Habitat and focused tests."""
    started = time.monotonic()
    result = {'cap': cap, 'status': 'running', 'action_calls_attempted': 0,
              'reset_calls_attempted': 0, 'actions': [], 'observations': []}

    def emit(value):
        journal.write(json.dumps(value, allow_nan=False) + '\n')
        journal.flush()

    def record(observation, truth, d):
        row = {'index': len(result['observations']),
               'position': truth['position'], 'rotation_xyzw': truth['rotation_xyzw'],
               'collisions': truth.get('collisions', {}), 'geodesic_distance_m': d,
               'rgbd_sha256': observation_hashes(observation)}
        result['observations'].append(row)
        emit({'operation': 'observation', **row})

    try:
        result['reset_calls_attempted'] += 1
        emit({'operation': 'reset_attempt'})
        observation = env.reset()
        truth = env.audit()
        validate_runtime(env)
        start = {'position': case['start_position'], 'rotation_xyzw': case['start_rotation_xyzw']}
        result['reset_error'] = pose_error(start, truth)
        if not certified(start, truth):
            raise ValueError('Diagnostic reset does not reproduce registered start pose')
        follower = follower_factory(env)
        best = d = distance_fn(truth['position'], case['target_position'])
        if not math.isfinite(d):
            raise ValueError('Registered target is unreachable at runtime')
        stale = 0
        record(observation, truth, d)
        while True:
            # Match collector priority: arrival, progress, no-progress, segment cap.
            if d <= case['arrival_radius_m']:
                result['status'] = 'arrived'
                break
            if d < best - case['progress_epsilon_m']:
                best, stale = d, 0
            if stale >= case['no_progress_actions']:
                result['status'] = 'no_progress'
                break
            if len(result['actions']) >= cap:
                result['status'] = 'segment_budget'
                break
            try:
                raw_action = follower.get_next_action(case['target_position'])
            except Exception as exc:
                result.update(status='follower_error', error=f'{type(exc).__name__}: {exc}')
                break
            action = {1: 'MOVE_FORWARD', 2: 'TURN_LEFT', 3: 'TURN_RIGHT'}.get(raw_action)
            if action is None:
                result['status'] = 'follower_stop_outside_radius' if raw_action == 0 else 'invalid_follower_action'
                break
            stale += 1
            result['action_calls_attempted'] += 1
            emit({'operation': 'action_attempt', 'index': len(result['actions']), 'action': action})
            observation = env.step(action)
            truth = env.audit()
            d = distance_fn(truth['position'], case['target_position'])
            result['actions'].append(action)
            record(observation, truth, d)
            if env.episode_over:
                raise RuntimeError('Environment ended before diagnostic coordinator boundary')
    except Exception as exc:
        result.update(status='execution_error', error=f'{type(exc).__name__}: {exc}')
    finally:
        result['wall_seconds'] = time.monotonic() - started
        result['completed_actions'] = len(result['actions'])
        result['final_distance_m'] = result['observations'][-1]['geodesic_distance_m'] if result['observations'] else None
        result['forward_actions'] = result['forward_collisions'] = result['stalled_forward'] = 0
        for action, a, b in zip(result['actions'], result['observations'], result['observations'][1:]):
            if action == 'MOVE_FORWARD':
                result['forward_actions'] += 1
                result['forward_collisions'] += int(b['collisions'].get('is_collision', False))
                result['stalled_forward'] += int(np.linalg.norm(np.asarray(b['position']) - a['position']) <= .001)
        emit({'operation': 'arm_finished', **{k: v for k, v in result.items() if k not in ('actions', 'observations')}})
    return result


def run_experiment(goal_path, output, gpu):
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    import habitat_sim
    goal_path, output = Path(goal_path).resolve(), Path(output).resolve()
    goal = json.loads(goal_path.read_text())
    root = Path(goal['project_root'])
    if not output.is_relative_to(root / 'data'):
        raise ValueError('Output must be in this worktree data directory')
    if output.exists():
        raise FileExistsError(output)
    goal_seal = json.loads((goal_path.parent / 'seal.json').read_text())
    if goal_seal['files']['plan.json'] != _sha(goal_path):
        raise ValueError('Registered goal plan changed')
    experiment = goal['segment_cap_experiment']
    if _sha(Path(experiment['source_diagnostic'])) != experiment['source_diagnostic_sha256']:
        raise ValueError('Original diagnostic changed')
    caps = experiment['caps']
    cases = experiment['cases']
    if caps != [96, 192, 288] or len(cases) != 19 or len({c['case_id'] for c in cases}) != 19:
        raise ValueError('Expected the registered 19 cases and three caps')
    inputs = {str(goal_path): _sha(goal_path), experiment['source_diagnostic']: experiment['source_diagnostic_sha256']}
    runs = {}
    for case in cases:
        rp = Path(case['source_run'])
        if str(rp) not in runs:
            run, manifest, plan, rows, attachments = load_run(rp)
            if _sha(run / 'audit/plan.json') != manifest['plan_sha256']:
                raise ValueError('Source collection plan changed')
            for path, expected in plan['fingerprints'].items():
                if path not in inputs:
                    inputs[path] = _sha(Path(path))
                if inputs[path] != expected:
                    raise ValueError(f'Asset changed: {path}')
            inputs[str(run / 'dataset.json')] = _sha(run / 'dataset.json')
            inputs[str(run / 'audit/plan.json')] = _sha(run / 'audit/plan.json')
            runs[str(rp)] = (plan, rows)
        plan, rows = runs[str(rp)]
        if _sha(rp / 'audit/plan.json') != case['source_plan_sha256']:
            raise ValueError('Case source plan differs from registration')
        for name, expected in case['source_files_sha256'].items():
            path = (rp / name).resolve()
            if not path.is_relative_to(rp) or _sha(path) != expected:
                raise ValueError('Registered case source changed')
            inputs[str(path)] = expected
        pose = rows[case['trajectory_id']]['truth'][case['start_index']]
        if not certified(pose, {'position': case['start_position'], 'rotation_xyzw': case['start_rotation_xyzw']}):
            raise ValueError('Case start differs from source')
        if plan['landmarks'][case['target_waypoint_id']]['position'] != case['target_position']:
            raise ValueError('Case goal differs from registered source waypoint')
    output.mkdir(parents=True)
    _save(output / 'source.json', source_state(root))
    _save(output / 'runtime.json', _versions())
    summary = {'schema_version': 1, 'status': 'running', 'created_at': _now(),
               'goal': str(goal_path), 'goal_sha256': _sha(goal_path), 'gpu': gpu,
               'caps': caps, 'cases': [], 'permissions': 'Privileged fixed-start diagnostics only; no learning data or motion/identity graph edges.',
               'same_environment_safety_budget_for_all_arms': max(caps),
               'follower_reinitialization': 'Fresh ShortestPathFollower for each fixed-start arm; source-prefix equality is tested, not assumed.'}
    _save(output / 'summary.json', summary)
    started = time.monotonic()
    for case in cases:
        plan, rows = runs[case['source_run']]
        row = rows[case['trajectory_id']]
        reader = TrajectoryReader(row['path'])
        first, last = case['start_index'], case['failure_index']
        reference = {'actions': [t['action'] for t in row['transitions'][first:last]],
            'observations': [{**row['truth'][i], 'rgbd_sha256': observation_hashes(reader.observation(i))}
                             for i in range(first, last + 1)]}
        if len(reference['actions']) != 96:
            raise ValueError('Source window is not the registered 96 actions')
        inputs[str(row['path'] / 'manifest.json')] = _sha(row['path'] / 'manifest.json')
        for i in range(first, last + 1):
            for suffix in ('rgb.png', 'depth.npy'):
                path = row['path'] / 'frames' / f'{i:06d}.{suffix}'
                inputs[str(path)] = _sha(path)
        folder = output / case['case_id']
        folder.mkdir()
        cfg = deepcopy(plan['config']['environment_config'])
        cfg['environment']['gpu_device_id'] = gpu
        cfg['environment']['max_episode_steps'] = max(caps)
        pose = {'position': case['start_position'], 'rotation_xyzw': case['start_rotation_xyzw']}
        starts = [make_start(plan, pose, f"{case['case_id']}_{cap}") for cap in caps]
        env = None
        results = []
        try:
            env = OracleEnvironment(cfg, starts)
            _save(folder / 'habitat_config.json', env.resolved_config())
            pf = habitat_sim.PathFinder()
            if not pf.load_nav_mesh(plan['navmesh']):
                raise ValueError('Cannot load source NavMesh')
            def validate_runtime(current_env):
                if geometry_digest(current_env.simulator.pathfinder) != plan['geometry_sha256']:
                    raise ValueError('Runtime geometry differs from source')
            for cap in caps:
                with (folder / f'cap_{cap}.jsonl').open('x') as journal:
                    arm = execute_arm(env,
                        lambda e: ShortestPathFollower(e.simulator, case['arrival_radius_m'], return_one_hot=False, stop_on_error=False),
                        lambda a, b: distance(pf, a, b), case, cap, journal, validate_runtime)
                results.append(arm)
                _save(folder / f'cap_{cap}.json', arm)
        finally:
            if env is not None:
                env.close()
        comparisons = [{'caps': [a['cap'], b['cap']], **compare_prefix(a, b)}
                       for a, b in itertools.combinations(results, 2)
                       if a['observations'] and b['observations']
                       and a['status'] != 'execution_error' and b['status'] != 'execution_error']
        source_checks = [{'cap': a['cap'], **compare_prefix(reference, a)} for a in results
                         if a['observations'] and a['status'] != 'execution_error']
        remaining = plan['config']['collection']['actions_per_trajectory'] - first
        outcome = {'case': case, 'original_remaining_trajectory_actions': remaining,
                   'source_prefix_checks': source_checks, 'cross_cap_prefix_checks': comparisons,
                   'source_and_arm_prefixes_all_match': len(source_checks) == 3 and len(comparisons) == 3
                       and all(c['matched'] for c in source_checks + comparisons),
                   'arms': [{**{k: v for k, v in a.items() if k not in ('actions', 'observations')},
                             'within_original_remaining_trajectory_budget': a['status'] == 'arrived' and a['completed_actions'] <= remaining,
                             'trace': str(folder / f"cap_{a['cap']}.jsonl")} for a in results]}
        _save(folder / 'result.json', outcome)
        summary['cases'].append(outcome)
        _save(output / 'summary.json', summary)
        print(json.dumps({'case': case['case_id'][:12], 'scene': case['scene_id'],
                          'statuses': [a['status'] for a in results],
                          'prefixes_match': outcome['source_and_arm_prefixes_all_match']}), flush=True)
    summary['totals_by_cap'] = {}
    for cap in caps:
        arms = [a for c in summary['cases'] for a in c['arms'] if a['cap'] == cap]
        summary['totals_by_cap'][cap] = {'statuses': dict(Counter(a['status'] for a in arms)),
            'action_calls_attempted': sum(a['action_calls_attempted'] for a in arms),
            'reset_calls_attempted': sum(a['reset_calls_attempted'] for a in arms),
            'arrived_within_original_remaining_budget': sum(a['within_original_remaining_trajectory_budget'] for a in arms)}
    summary['status'] = 'completed_with_execution_errors' if any(a['status'] == 'execution_error' for c in summary['cases'] for a in c['arms']) else 'complete'
    summary['wall_seconds'] = time.monotonic() - started
    summary['all_case_prefixes_match'] = all(c['source_and_arm_prefixes_all_match'] for c in summary['cases'])
    summary['limitations'] = ['Samples were selected for prior segment-budget failure; no population success claim.',
        'Caps here differ from the unchanged 160-action full-trajectory budget.',
        'Fresh follower initialization may differ from original history; source prefix checks expose this.',
        'No additional recovery turns or STOP are executed after the diagnostic endpoint.']
    _save(output / 'summary.json', summary)
    _save(output / 'source_inventory.json', {'files_sha256': inputs})
    _save(output / 'seal.json', {'algorithm': 'sha256', 'files': {
        str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob('*')) if p.is_file()}})
    return output / 'summary.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    print(run_experiment(args.goal, args.output, args.gpu))
