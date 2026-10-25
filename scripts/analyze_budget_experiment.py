"""Compare paired collection budgets without pooling memory or inventing replay.

CPU only: PathFinder is used for the existing whole-trace exclusion rule.
Output is a new directory containing summary.json, source_inventory.json and
seal.json. Every accessed input (including each RGB-D frame) is SHA-256 recorded.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

from cmnav.research_data.audit import load_run
from cmnav.research_data.common import quaternion_angle
from cmnav.research_data.tasks import experience_graph, least_source_route, near, raw_solution


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


class Inputs:
    def __init__(self):
        self.files = {}

    def fingerprint(self, path):
        path = Path(path).resolve()
        if str(path) not in self.files:
            self.files[str(path)] = sha(path)
        return self.files[str(path)]

    def read(self, path, expected=None):
        actual = self.fingerprint(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Changed source: {path}')
        return json.loads(Path(path).read_text())

    def jsonl(self, path):
        self.fingerprint(path)
        return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def collection_settings(plan):
    """Only budget, path locations and GPU placement may differ."""
    cfg = deepcopy(plan['config'])
    for key in ('base_config', 'project_root'):
        cfg.pop(key, None)
    for key in ('trajectories', 'output_dir', 'plan_dir'):
        cfg['collection'].pop(key, None)
    cfg['environment_config'].pop('project_root', None)
    cfg['environment_config']['environment'].pop('gpu_device_id', None)
    cfg['environment_config'].get('run', {}).pop('output_dir', None)
    return cfg


def compare_plans(first, second):
    keys = ('scene_id', 'geometry_sha256', 'fingerprints', 'scope',
            'candidates', 'landmarks', 'root_pose')
    checks = {key: first.get(key) == second.get(key) and key in first and key in second
              for key in keys}
    checks['collection_settings_except_budget_gpu_paths'] = collection_settings(first) == collection_settings(second)
    return {'identical_required_fields': all(checks.values()), 'checks': checks,
            'field_sha256': {key: [digest(p.get(key)) for p in (first, second)] for key in keys}}


def read_run(run, inputs):
    run = Path(run).resolve()
    manifest = inputs.read(run / 'dataset.json')
    plan = inputs.read(run / 'audit/plan.json', manifest['plan_sha256'])
    for filename, expected in plan['fingerprints'].items():
        if inputs.fingerprint(filename) != expected:
            raise ValueError(f'Changed collection asset: {filename}')
    _, _, _, rows, attachments = load_run(run)
    data = {}
    for tid, row in rows.items():
        folder = row['path']
        for name in ('manifest.json', 'metadata.json', 'transitions.jsonl', 'observations.jsonl'):
            inputs.fingerprint(folder / name)
        for suffix in ('.jsonl', '.events.jsonl', '.start.json'):
            inputs.fingerprint(run / 'audit' / (tid + suffix))
        observations = inputs.jsonl(folder / 'observations.jsonl')
        if len(observations) != len(row['truth']):
            raise ValueError('Observation/truth length mismatch')
        frames = []
        for index, observation in enumerate(observations):
            if observation['index'] != index:
                raise ValueError('Observation order mismatch')
            pair = {}
            for sensor in ('rgb', 'depth'):
                path = (folder / observation[sensor]).resolve()
                if not path.is_relative_to(folder / 'frames'):
                    raise ValueError('RGB-D frame escapes trajectory')
                pair[sensor] = inputs.fingerprint(path)
            frames.append(pair)
        data[tid] = {
            'actions': [t['action'] for t in row['transitions']],
            'poses': [{k: pose[k] for k in ('position', 'rotation_xyzw')} for pose in row['truth']],
            'frames': frames,
        }
    return {'run': str(run), 'manifest': manifest, 'plan': plan, 'rows': rows,
            'attachments': attachments, 'content': data}


def compare_prefix(first, second):
    """Compare EVERY smaller-run item, including absent items, with explicit diffs."""
    a, b = first['content'], second['content']
    order_a, order_b = list(a), list(b)
    differences = {'actions': [], 'poses': [], 'rgbd': [], 'identity_joints': []}
    counts = {'actions': 0, 'poses': 0, 'rgbd_files': 0}
    max_position = max_angle = 0.0
    for tid, row in a.items():
        other = b.get(tid, {})
        for key, label in (('actions', 'actions'), ('poses', 'poses'), ('frames', 'rgbd')):
            x, y = row[key], other.get(key, [])
            if len(x) != len(y):
                differences[label].append({'trajectory_id': tid, 'kind': 'length',
                                           'expected': len(x), 'observed': len(y)})
            for index, expected in enumerate(x):
                actual = y[index] if index < len(y) else None
                if key == 'frames':
                    counts['rgbd_files'] += 2
                    for sensor in ('rgb', 'depth'):
                        value = actual.get(sensor) if actual is not None else None
                        if expected[sensor] != value:
                            differences[label].append({'trajectory_id': tid, 'index': index,
                                'sensor': sensor, 'expected_sha256': expected[sensor], 'actual_sha256': value})
                else:
                    counts[key] += 1
                    if expected != actual:
                        differences[label].append({'trajectory_id': tid, 'index': index,
                                                    'expected': expected, 'actual': actual})
                    if key == 'poses' and actual is not None:
                        error = sum((x - y) ** 2 for x, y in zip(expected['position'], actual['position'])) ** .5
                        max_position = max(max_position, error)
                        if expected['rotation_xyzw'] != actual['rotation_xyzw']:
                            max_angle = max(max_angle, quaternion_angle(expected['rotation_xyzw'], actual['rotation_xyzw']))
    original_joints = {(tuple(j['source']), tuple(j['destination'])) for j in first['attachments']}
    updated_joints = {(tuple(j['source']), tuple(j['destination'])) for j in second['attachments']
                      if j['destination'][0] in a}
    for joint in sorted(original_joints ^ updated_joints):
        differences['identity_joints'].append({'source': joint[0], 'destination': joint[1],
            'kind': 'missing' if joint in original_joints else 'added'})
    same_order = order_a == order_b[:len(order_a)]
    identical = same_order and not any(differences.values())
    return {'smaller_run': first['run'], 'larger_run': second['run'],
            'identical_shared_prefix': identical, 'same_trajectory_order': same_order,
            'expected_trajectory_ids': order_a, 'checked': counts,
            'difference_counts': {k: len(v) for k, v in differences.items()}, 'differences': differences,
            'max_paired_position_error_m': max_position, 'max_paired_angle_error_degrees': max_angle,
            'repeated_prefix_actions': counts['actions'] if identical else None,
            'meaning': 'Exact action, pose and RGB-D identity plus certified joint preservation; timestamps excluded.'}


def distribution(values):
    values = list(values)
    return {'count': len(values), 'min': min(values) if values else None,
            'max': max(values) if values else None,
            'mean': sum(values) / len(values) if values else None,
            'counts': dict(sorted(Counter(values).items()))}


def load_suite(suite_path, run, inputs):
    suite_path = Path(suite_path).resolve()
    if not suite_path.exists():
        return {'status': 'missing_suite', 'path': str(suite_path)}
    suite = inputs.read(suite_path)
    if (Path(suite['run']).resolve() != Path(run['run']) or
            suite['input_run_sha256'] != inputs.fingerprint(Path(run['run']) / 'dataset.json')):
        raise ValueError('Task suite is not bound to this run')
    for relative, expected in suite['files'].items():
        path = (suite_path.parent / relative).resolve()
        if not path.is_relative_to(suite_path.parent) or inputs.fingerprint(path) != expected:
            raise ValueError('Task suite source changed or escapes suite')
    episodes = inputs.read(suite_path.parent / 'mechanism_development.json')['episodes']
    evidence = inputs.read(suite_path.parent / 'audit/mechanism_evidence.json')
    screening = inputs.read(suite_path.parent / 'audit/screening.json')
    n = len(run['rows'])
    reasons = dict(Counter(x['reason'] for x in screening))
    if (suite['mechanism']['candidates'] != len(screening) or len(screening) != n * (n - 1) or
            suite['mechanism']['accepted'] != len(episodes) or
            set(evidence) != {e['episode_id'] for e in episodes} or
            suite['mechanism']['rejection_counts'] != reasons):
        raise ValueError('Task enumeration/accounting mismatch')
    replay_path = suite_path.parent.parent / 'replay/replay.json'
    replay = inputs.read(replay_path) if replay_path.exists() else None
    if replay is not None:
        if (Path(replay['suite']).resolve() != suite_path or
                replay['suite_sha256'] != inputs.fingerprint(suite_path)):
            raise ValueError('Replay provenance mismatch')
        replay_ids = [x['task_id'] for x in replay['tasks']]
        if len(replay_ids) != len(set(replay_ids)) or not set(replay_ids) <= set(evidence):
            raise ValueError('Replay task IDs mismatch')
        if replay['status'] == 'passed' and (set(replay_ids) != set(evidence) or
                                          not all(x['passed'] for x in replay['tasks'])):
            raise ValueError('Passed replay missing task certificates')
        # Capture physical replay journals, not only their summary.
        for task in replay['tasks']:
            inputs.fingerprint(replay_path.parent / (task['task_id'] + '.jsonl'))
    summary = {
        'status': 'present', 'suite': str(suite_path), 'candidates': len(screening),
        'accepted': len(episodes), 'acceptance_fraction': len(episodes) / len(screening) if screening else None,
        'reason_counts': reasons,
        'reference_actions_excluding_stop': distribution(e['actions'] for e in evidence.values()),
        'reference_actions_including_stop': distribution(e['actions'] + 1 for e in evidence.values()),
        'source_runs_in_reference': distribution(e['source_runs'] for e in evidence.values()),
        'distinct_trajectories_in_reference': distribution(len(e['distinct_sources_in_witness']) for e in evidence.values()),
        'geodesic_distance_m': distribution(e['geodesic_distance_m'] for e in evidence.values()),
        'accepted_per_1000_collection_actions': 1000 * len(episodes) / run['manifest']['action_calls_attempted'],
        'replay_status': replay['status'] if replay else 'missing',
        'replay_passed': sum(t['passed'] for t in replay['tasks']) if replay else None,
        'replay_failed': sum(not t['passed'] for t in replay['tasks']) if replay else None,
    }
    return {'status': 'present', 'path': str(suite_path), 'episodes': episodes,
            'evidence': evidence, 'replay_path': str(replay_path), 'replay': replay, 'summary': summary}


def check_retention(baseline, updated, baseline_suite, prefix, plans, pf):
    """Recheck fixed original tasks against ALL updated raw traces and graph."""
    if baseline_suite['status'] != 'present':
        return {'status': 'unknown_missing_baseline_suite', 'tasks': []}
    graph = experience_graph(updated['rows'], updated['attachments'])
    replay = baseline_suite['replay']
    replay_tasks = {x['task_id']: x for x in replay['tasks']} if replay else {}
    results = []
    for episode in baseline_suite['episodes']:
        task_id = episode['episode_id']
        original = baseline_suite['evidence'][task_id]
        start_pose = {'position': episode['start_position'], 'rotation_xyzw': episode['start_rotation']}
        goal = episode['goals'][0]['position']
        radius = episode['goals'][0].get('radius', .2)
        witness = (raw_solution(updated['rows'], pf, start_pose, goal, success_radius=radius)
                   if plans['identical_required_fields'] else None)
        row = {'task_id': task_id, 'baseline_suite': baseline_suite['path'],
               'updated_memory_run': updated['run'], 'new_physical_replay_performed': False,
               'raw_solution': witness}
        if witness:
            row['status'] = 'retired_ordered_raw_experience_exists'
        elif not plans['identical_required_fields']:
            row['status'] = 'unknown_plan_mismatch'
        elif not prefix['identical_shared_prefix']:
            row['status'] = 'unknown_prefix_changed'
        else:
            goals = {(tid, i) for tid, trace in updated['rows'].items()
                     for i, state in enumerate(trace['truth']) if near(pf, state['position'], goal, radius)}
            route = least_source_route(graph, original['start'], goals)
            row['updated_registered_graph_min_source_runs'] = route['source_runs'] if route else None
            row['updated_min_source_route_actions_excluding_stop'] = route['actions'] if route else None
            if not route:
                row['status'] = 'unknown_reference_route_missing'
            elif route['source_runs'] < 2:
                row['status'] = 'retired_no_longer_requires_multiple_sources'
            else:
                passed = bool(replay and replay['status'] == 'passed' and replay_tasks.get(task_id, {}).get('passed'))
                row['status'] = 'retained_with_original_replay_reference' if passed else 'unknown_missing_passed_original_replay'
                row['original_reference'] = {
                    'evidence': str(Path(baseline_suite['path']).parent / 'audit/mechanism_evidence.json'),
                    'task_id': task_id, 'actions_excluding_stop': original['actions'],
                    'source_runs': original['source_runs'], 'replay': baseline_suite['replay_path'] if passed else None,
                    'meaning': 'Original physical replay and unchanged original witness only; no new replay claim.'}
        results.append(row)
    return {'status': 'checked', 'baseline_tasks': len(results),
            'status_counts': dict(Counter(x['status'] for x in results)), 'tasks': results,
            'scope': 'Necessity relative to registered graph; full ordered raw traces excluded under original task matching.'}


def cost(run, suite, result):
    manifest, replay = run['manifest'], suite.get('replay')
    collection_actions = manifest['action_calls_attempted']
    collection_resets = manifest['reset_calls_attempted']
    replay_actions = replay['action_calls_attempted'] if replay else None
    replay_resets = replay['reset_calls_attempted'] if replay else None
    return {'collection_actions': collection_actions, 'collection_resets': collection_resets,
            'collector_seconds': manifest.get('wall_seconds'),
            'requested_collection_actions': manifest['requested_actions'],
            'replay_actions': replay_actions, 'replay_resets': replay_resets,
            'replay_seconds': replay.get('wall_seconds') if replay else None,
            'total_simulator_actions': collection_actions + replay_actions if replay else None,
            'total_resets': collection_resets + replay_resets if replay else None,
            'stages': {stage: value['wall_seconds'] for stage, value in result.get('stages', {}).items()}}


def analyze(workplan, batch, output):
    workplan, batch, output = [Path(p).resolve() for p in (workplan, batch, output)]
    if output.exists():
        raise FileExistsError(output)
    inputs = Inputs()
    plan = inputs.read(workplan)
    experiment = plan['budget_experiment']
    root = Path(plan['project_root']).resolve()
    if not output.is_relative_to(root / 'data'):
        raise ValueError('Output must be under this worktree data directory')
    groups = {}
    sessions = []
    for entry in experiment['existing_baselines']:
        identity = (entry['scene_id'], entry['seed'])
        groups[identity] = {entry['trajectories']: {
            **entry, 'id': f"baseline_{entry['scene_id']}_{entry['seed']}", 'is_new': False}}
    for job in experiment['prepared_new_jobs']:
        identity = (job['scene_id'], job['seed'])
        if identity not in groups or job['trajectories'] in groups[identity]:
            raise ValueError('Missing baseline or duplicate budget condition')
        groups[identity][job['trajectories']] = {**job, 'is_new': True,
            'task_suite': str(batch / job['id'] / 'tasks/suite.json')}
    paired = []
    for (scene, seed), conditions in sorted(groups.items()):
        loaded = {}
        pf = None
        for budget, entry in sorted(conditions.items()):
            result_path = batch / entry['id'] / 'result.json' if entry['is_new'] else Path(entry['task_suite']).parent.parent / 'result.json'
            result = inputs.read(result_path) if result_path.exists() else {}
            run_path = result.get('run') if entry['is_new'] else entry['run']
            record = {'id': entry['id'], 'scene_id': scene, 'seed': seed, 'trajectories_budget': budget,
                      'is_new': entry['is_new'], 'status': result.get('status', 'missing_result'),
                      'error': result.get('error'), 'run': run_path}
            sessions.append(record)
            if run_path is None or not (Path(run_path) / 'dataset.json').exists():
                record['analysis_status'] = 'missing_run'
                continue
            manifest = inputs.read(Path(run_path) / 'dataset.json')
            if manifest['status'] != 'complete':
                record['analysis_status'] = 'incomplete_run'
                record['collection_actions_attempted'] = manifest.get('action_calls_attempted')
                continue
            run = read_run(run_path, inputs)
            if (run['plan']['scene_id'] != scene or run['plan']['config']['seed'] != seed or
                    run['plan']['config']['collection']['trajectories'] != budget):
                raise ValueError('Actual scene/seed/budget differs from workplan')
            if not entry['is_new'] and inputs.fingerprint(Path(run_path) / 'audit/plan.json') != entry['plan_sha256']:
                raise ValueError('Original baseline plan differs from workplan')
            suite = load_suite(entry['task_suite'], run, inputs)
            record.update(analysis_status='loaded', actual_trajectories=len(run['rows']),
                          tasks=suite.get('summary', {'status': suite['status']}), cost=cost(run, suite, result))
            loaded[budget] = (run, suite)
        comparison = {'scene_id': scene, 'seed': seed, 'pairwise': [], 'fixed_baseline_task_retention': []}
        for a, b in itertools.combinations(sorted(loaded), 2):
            first, second = loaded[a][0], loaded[b][0]
            checks = compare_plans(first['plan'], second['plan'])
            prefix = compare_prefix(first, second)
            comparison['pairwise'].append({'budgets': [a, b], 'plans': checks, 'prefix': prefix})
        baseline_budget = min(conditions)
        if baseline_budget in loaded:
            baseline, original_suite = loaded[baseline_budget]
            import habitat_sim
            pf = habitat_sim.PathFinder()
            if not pf.load_nav_mesh(baseline['plan']['navmesh']):
                raise ValueError('Cannot load baseline NavMesh')
            for budget, (updated, _) in sorted(loaded.items()):
                prefix = compare_prefix(baseline, updated)
                checks = compare_plans(baseline['plan'], updated['plan'])
                retention = check_retention(baseline, updated, original_suite, prefix, checks, pf)
                comparison['fixed_baseline_task_retention'].append({'trajectories_budget': budget, **retention})
        missing = sorted(set(conditions) - set(loaded))
        expected_pairs = len(conditions) * (len(conditions) - 1) // 2
        nested = not missing and len(comparison['pairwise']) == expected_pairs and all(
            p['plans']['identical_required_fields'] and p['prefix']['identical_shared_prefix'] for p in comparison['pairwise'])
        comparison['missing_budget_conditions'] = missing
        comparison['all_budget_conditions_form_exact_nested_prefixes'] = nested
        comparison['nonrepeated_by_budget_prefix_actions'] = loaded[max(loaded)][0]['manifest']['action_calls_attempted'] if nested else None
        comparison['physical_collection_actions_all_budget_runs'] = sum(x[0]['manifest']['action_calls_attempted'] for x in loaded.values())
        paired.append(comparison)
    totals = {}
    for label, selected in (('new_runs', [s for s in sessions if s['is_new']]),
                            ('baseline_runs', [s for s in sessions if not s['is_new']])):
        totals[label] = {'sessions': len(selected), 'costed_sessions': sum('cost' in s for s in selected)}
        for key in ('collection_actions', 'collection_resets', 'replay_actions', 'replay_resets', 'total_simulator_actions', 'total_resets'):
            values = [s.get('cost', {}).get(key) for s in selected]
            totals[label][key] = sum(values) if all(v is not None for v in values) else None
            totals[label]['known_' + key] = sum(v for v in values if v is not None)
    summary = {
        'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'workplan': str(workplan), 'batch': str(batch),
        'status': 'complete' if all(s.get('analysis_status') == 'loaded' and s.get('tasks', {}).get('replay_status') in ('passed', 'no_accepted_tasks') for s in sessions) else 'partial',
        'sessions': sessions, 'paired_conditions': paired, 'physical_costs': totals,
        'nonrepeated_by_budget_prefix_actions_all_pairs': sum(p['nonrepeated_by_budget_prefix_actions'] for p in paired) if all(p['nonrepeated_by_budget_prefix_actions'] is not None for p in paired) else None,
        'permissions': 'Privileged analysis only; no additional learning observations, no physical replay performed by this script.',
        'limitations': [
            'Budget conditions within each scene/seed are paired, not independent repeated samples.',
            'Repeated prefixes consume physical collection cost but are not additional independent experience.',
            'Task candidate denominators grow with n*(n-1); compare acceptance rates and fixed-task retention, not accepted counts alone.',
            'Registered-graph source necessity is not necessity under all possible visual associations.',
            'Retained baseline witnesses cite original replay only; newly generated suite replays have separate costs.',
            'Coverage must be joined from the separately frozen independent audit; collection candidate coverage is not used here.',
            'No pooling across scene/seed sessions and no claim of GCML success or training sufficiency.'],
        'analyzer_sha256': sha(Path(__file__)),
    }
    for module in ('audit.py', 'tasks.py', 'common.py'):
        inputs.fingerprint(root / 'src/cmnav/research_data' / module)
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (('summary.json', summary), ('source_inventory.json', {'algorithm': 'sha256', 'files': inputs.files})):
        with (output / name).open('x') as stream:
            stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    with (output / 'seal.json').open('x') as stream:
        stream.write(json.dumps({'algorithm': 'sha256', 'files': {name: sha(output / name) for name in
                     ('summary.json', 'source_inventory.json')}}, sort_keys=True, indent=2) + '\n')
    return output / 'summary.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workplan', type=Path, required=True)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(analyze(args.workplan, args.batch, args.output))


if __name__ == '__main__':
    main()
