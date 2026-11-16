"""Audit a changed landmark planner without assuming shared trajectory nodes.

prepare creates fixed-task diagnostic suites, then replay_tasks executes their
witnesses. finalize binds all results to the new memory and seals the report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np

from cmnav.research_data.common import certified, distance, _save, _sha, _now
from cmnav.research_data.fixed_audit import audit_run as fixed_audit
from cmnav.research_data.tasks import experience_graph, least_source_route, near, raw_solution

_spec = importlib.util.spec_from_file_location('budget_helpers', Path(__file__).with_name('analyze_budget_experiment.py'))
helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(helpers)


def check_plans(original, updated):
    checks = {k: original[k] == updated[k] for k in
              ('scene_id', 'geometry_sha256', 'fingerprints', 'scope', 'candidates', 'root_pose')}
    a, b = helpers.collection_settings(original), helpers.collection_settings(updated)
    checks['max_landmarks_16_to_32'] = a['planning']['max_landmarks'] == 16 and b['planning']['max_landmarks'] == 32
    a['planning']['max_landmarks'] = 32
    checks['only_registered_parameter_changed'] = a == b
    checks['equal_24x160_budget'] = all(p['config']['collection']['trajectories'] == 24 and
        p['config']['collection']['actions_per_trajectory'] == 160 for p in (original, updated))
    if not all(checks.values()):
        raise ValueError(f'Invalid landmark comparison: {checks}')
    return checks


def query_support(rows, attachments, pf, episode):
    """Re-localize the fixed physical task in new observations, never by old ID."""
    start = {'position': episode['start_position'], 'rotation_xyzw': episode['start_rotation']}
    goal = episode['goals'][0]['position']
    radius = episode['goals'][0].get('radius', .2)
    existing = raw_solution(rows, pf, start, goal, success_radius=radius)
    if existing:
        return {'status': 'retired_ordered_raw_experience_exists', 'raw_solution': existing}
    starts, goals = [], set()
    for tid, row in rows.items():
        positions = np.asarray([x['position'] for x in row['truth']])
        for i in np.flatnonzero(np.linalg.norm(positions - start['position'], axis=1) <= 1e-5):
            if certified(start, row['truth'][i]):
                starts.append((tid, int(i)))
        for i in np.flatnonzero(np.linalg.norm(positions - goal, axis=1) <= radius + 1e-6):
            if near(pf, positions[i], goal, radius):
                goals.add((tid, int(i)))
    result = {'strict_start_pose_matches': len(starts), 'goal_region_observations': len(goals)}
    if not starts:
        return {**result, 'status': 'not_supported_no_certified_exact_start'}
    if not goals:
        return {**result, 'status': 'not_supported_goal_region_unobserved'}
    graph = experience_graph(rows, attachments)
    routes = [(s, least_source_route(graph, s, goals)) for s in starts]
    routes = [(s, route) for s, route in routes if route is not None]
    if not routes:
        return {**result, 'status': 'not_supported_no_registered_graph_route'}
    selected, solution = min(routes, key=lambda item: (item[1]['source_runs'], item[1]['actions'], item[0]))
    result.update(start=selected, source_runs=solution['source_runs'], actions=solution['actions'])
    if solution['source_runs'] < 2:
        return {**result, 'status': 'retired_no_longer_requires_multiple_sources'}
    if solution['actions'] + 1 > 500:
        return {**result, 'status': 'not_supported_witness_exceeds_500'}
    return {**result, **solution, 'status': 'graph_supported_pending_replay'}


def verify_release(folder, inputs):
    folder = Path(folder).resolve()
    seal = inputs.read(folder / 'seal.json')
    for name, expected in seal['files'].items():
        if inputs.fingerprint(folder / name) != expected:
            raise ValueError('Release metadata changed')
    inventory = inputs.read(folder / 'inventory.json')
    for item in inventory['files']:
        root = Path(inventory['roots'][item['root']]).resolve()
        path = (root / item['path']).resolve()
        if not path.is_relative_to(root) or inputs.fingerprint(path) != item['sha256']:
            raise ValueError('Release source changed')


def prepare(goal_path, batch, baseline_catalog, output):
    import habitat_sim
    goal_path, batch, baseline_catalog, output = map(lambda p: Path(p).resolve(), (goal_path, batch, baseline_catalog, output))
    if output.exists():
        raise FileExistsError(output)
    inputs = helpers.Inputs()
    goal = inputs.read(goal_path)
    if inputs.read(goal_path.parent / 'seal.json')['files']['plan.json'] != inputs.fingerprint(goal_path):
        raise ValueError('Goal registration changed')
    prepared = inputs.read(goal['landmark_experiment']['source_plan'], goal['landmark_experiment']['source_plan_sha256'])
    if inputs.fingerprint(prepared['fixed_points']) != prepared['fixed_points_sha256']:
        raise ValueError('Frozen independent point set changed')
    root = Path(goal['project_root'])
    if not output.is_relative_to(root / 'data'):
        raise ValueError('Analysis must stay under this worktree data')
    catalog = inputs.read(baseline_catalog)
    if inputs.read(baseline_catalog.parent / 'seal.json')['files'][baseline_catalog.name] != inputs.fingerprint(baseline_catalog):
        raise ValueError('Baseline catalog changed')
    finished = inputs.read(batch / 'finish_batch.json')
    if finished['status'] != 'passed':
        raise ValueError('Collect/audit/task/replay/freeze must finish first')
    if ({j['id'] for group in finished['groups'] for j in group['jobs']} !=
            {j['id'] for j in goal['landmark_experiment']['jobs']}):
        raise ValueError('Finished sessions differ from registered cases')
    output.mkdir(parents=True)
    report = {'schema_version': 1, 'created_at': _now(), 'status': 'prepared',
              'goal': str(goal_path), 'batch': str(batch), 'sessions': [],
              'retention_mapping': 'All new observations with pose error <=1e-5m and <=0.001deg from the old physical task start; no old trajectory IDs reused and no proximity motion edges added.',
              'retention_scope': 'A missing strict start or graph route is no proof of world unreachability; online alignment/visual localization is not tested.',
              'permissions': 'Privileged analysis only; observations remain RGB-D/actions.'}
    for registered in goal['landmark_experiment']['jobs']:
        job = registered['id']
        result = inputs.read(batch / job / 'result.json')
        if result['status'] != 'frozen_development':
            raise ValueError('Expected a frozen new session')
        old = helpers.read_run(registered['baseline_run'], inputs)
        new = helpers.read_run(result['run'], inputs)
        checks = check_plans(old['plan'], new['plan'])
        expected_plan = inputs.read(registered['prepared_plan'], registered['prepared_plan_sha256'])
        checks['matches_prepared_landmarks'] = new['plan']['landmarks'] == expected_plan['landmarks']
        checks['retains_first_16_dispersed_landmarks'] = old['plan']['landmarks'][:16] == new['plan']['landmarks'][:16]
        if not all(checks.values()):
            raise ValueError('Actual landmark set differs from registered single-factor plan')
        if new['plan']['config']['seed'] != registered['seed']:
            raise ValueError('Seed mismatch')
        row = {'id': job, 'scene_id': new['plan']['scene_id'], 'seed': registered['seed'],
               'run': new['run'], 'baseline_run': old['run'], 'checks': checks,
               'learning_manifest': str(batch / job / 'delivery/learning.json'),
               'task_suite': str(batch / job / 'tasks/suite.json')}
        new_fixed_folder = batch / job / 'fixed_quality'
        if new_fixed_folder.exists():
            fixed_path = new_fixed_folder / 'quality.json'
            seal = inputs.read(new_fixed_folder / 'seal.json')
            if inputs.fingerprint(fixed_path) != seal['files_sha256']['quality.json']:
                raise ValueError('Existing independent audit changed')
        else:
            fixed_path = fixed_audit(Path(new['run']), Path(prepared['fixed_points']), new_fixed_folder)
        # Bind explicitly to the prepared plan's frozen audit points.
        old_fixed = inputs.read(registered['fixed_audit'], registered['fixed_audit_sha256'])
        new_fixed = inputs.read(fixed_path)
        if (old_fixed['points_file_sha256'] != new_fixed['points_file_sha256']
                or new_fixed['run_sha256'] != inputs.fingerprint(Path(new['run']) / 'dataset.json')
                or new_fixed['run'] != new['run']):
            raise ValueError('Different independent audit points')
        row['fixed_audit'] = str(fixed_path)
        row['coverage'] = {name: {k: d['coverage'][k] for k in ('numerator', 'denominator', 'fraction',
            'point_heading_bins_observed', 'point_heading_bins_possible', 'point_heading_bins_fraction', 'height_bins')}
            for name, d in [('landmark16', old_fixed), ('landmark32', new_fixed)]}
        row['per_trajectory'] = {name: [{k: t[k] for k in ('new_points', 'previously_visited_points',
            'cumulative_covered_points', 'new_point_heading_bins', 'cumulative_point_heading_bins', 'actual_path_m')}
            for t in d['trajectories']] for name, d in [('landmark16', old_fixed), ('landmark32', new_fixed)]}
        row['actual_connections'] = {name: {'experienced_connections': len(d['relations']['observed_directed_landmark_connections']),
            'unique_directed_landmark_pairs': d['relations']['unique_directed_landmark_pairs']}
            for name, d in [('landmark16', old_fixed), ('landmark32', new_fixed)]}
        old_entry = next(s for s in catalog['sessions'] if s['run'] == old['run'])
        verify_release(Path(old_entry['learning_manifest']).parent, inputs)
        verify_release(batch / job / 'delivery', inputs)
        old_quality = inputs.read(Path(old_entry['quality']))
        new_quality = inputs.read(batch / job / 'quality/quality.json')
        row['motion'] = {'landmark16': old_quality['motion'], 'landmark32': new_quality['motion']}
        row['budget'] = {'landmark16': old_quality['budget'], 'landmark32': new_quality['budget']}
        row['tasks'] = {}
        for label, run, suite_path in [('landmark16', old, old_entry['task_suite']),
                                       ('landmark32', new, row['task_suite'])]:
            suite = helpers.load_suite(suite_path, run, inputs)
            row['tasks'][label] = suite['summary']
            if label == 'landmark32':
                row['cost'] = helpers.cost(new, suite, result)
        small = next(s for s in catalog['sessions'] if s['scene_id'] == row['scene_id'] and
                     s['seed'] == row['seed'] and s['trajectories_budget'] == 6)
        verify_release(Path(small['learning_manifest']).parent, inputs)
        baseline_suites = [('baseline_24', old_entry['task_suite'], old),
                          ('baseline_6', small['task_suite'], helpers.read_run(small['run'], inputs))]
        pf = habitat_sim.PathFinder()
        if not pf.load_nav_mesh(new['plan']['navmesh']):
            raise ValueError('Missing NavMesh')
        queries = {}
        for label, path, baseline in baseline_suites:
            if baseline['plan']['geometry_sha256'] != new['plan']['geometry_sha256']:
                raise ValueError('Old task geometry mismatch')
            suite = helpers.load_suite(path, baseline, inputs)
            for episode in suite['episodes']:
                definition = {k: episode[k] for k in ('scene_id', 'start_position', 'start_rotation', 'goals')}
                key = helpers.digest(definition)
                if key not in queries:
                    queries[key] = {'query_id': 'fixed-' + key[:24], 'episode': definition, 'sources': []}
                queries[key]['sources'].append({'label': label, 'suite': str(path), 'task_id': episode['episode_id']})
        episodes, evidence, outcomes = [], {}, []
        for query in queries.values():
            support = query_support(new['rows'], new['attachments'], pf, query['episode'])
            record = {**query, **{k: v for k, v in support.items() if k != 'path'}}
            outcomes.append(record)
            if support['status'] == 'graph_supported_pending_replay':
                tid = query['query_id']
                episodes.append({'episode_id': tid, **query['episode']})
                evidence[tid] = {**support, 'label': 'registered_graph_multi_source_and_raw_trace_excluded',
                    'physical_replay_status': 'pending', 'goal_reference': 'fixed physical goal from source suite',
                    'distinct_sources_in_witness': sorted({e['source'] for e in support['path'] if e['source']}),
                    'identity_joints_in_witness': sum(e['source'] is None for e in support['path']),
                    'geodesic_distance_m': distance(pf, query['episode']['start_position'], query['episode']['goals'][0]['position'])}
        folder = output / f"fixed_seed_{row['seed']}" / 'tasks'
        folder.mkdir(parents=True)
        _save(folder / 'mechanism_development.json', {'episodes': episodes})
        _save(folder / 'audit/mechanism_evidence.json', evidence)
        _save(folder / 'audit/screening.json', outcomes)
        suite = {'schema_version': 1, 'purpose': 'fixed_task_retention_diagnostic', 'created_at': _now(),
            'run': new['run'], 'input_run_sha256': inputs.fingerprint(Path(new['run']) / 'dataset.json'),
            'mechanism': {'candidates': len(queries), 'accepted': len(episodes), 'action_budget_including_stop': 500},
            'files': {str(p.relative_to(folder)): _sha(p) for p in folder.rglob('*.json')},
            'permissions': 'Privileged fixed-task reassessment; no old path is inherited or counted as new replay.'}
        _save(folder / 'suite.json', suite)
        row.update(fixed_queries=outcomes, fixed_task_suite=str(folder / 'suite.json'))
        report['sessions'].append(row)
        print(json.dumps({'seed': row['seed'], 'coverage': {k: v['fraction'] for k, v in row['coverage'].items()},
                          'fixed_queries': len(queries), 'fixed_witnesses_pending_replay': len(episodes)}), flush=True)
    _save(output / 'preparation.json', report)
    _save(output / 'source_inventory.json', {'files_sha256': inputs.files})
    _save(output / 'preparation_seal.json', {'files': {str(p.relative_to(output)): _sha(p)
        for p in output.rglob('*.json')}})
    return output / 'preparation.json'


def finalize(output):
    output = Path(output).resolve()
    if (output / 'summary.json').exists():
        raise FileExistsError(output / 'summary.json')
    seal = json.loads((output / 'preparation_seal.json').read_text())
    for relative, expected in seal['files'].items():
        if _sha(output / relative) != expected:
            raise ValueError('Prepared inputs changed')
    report = json.loads((output / 'preparation.json').read_text())
    for row in report['sessions']:
        suite = Path(row['fixed_task_suite'])
        replay_path = suite.parent.parent / 'replay/replay.json'
        replay = json.loads(replay_path.read_text())
        if replay['suite_sha256'] != _sha(suite) or replay['status'] not in ('passed', 'no_accepted_tasks'):
            raise ValueError('Fixed task replay did not pass')
        results = {x['task_id']: x for x in replay['tasks']}
        expected = {q['query_id'] for q in row['fixed_queries'] if q['status'] == 'graph_supported_pending_replay'}
        if set(results) != expected or not all(t['passed'] for t in results.values()):
            raise ValueError('Fixed replay is incomplete')
        for query in row['fixed_queries']:
            if query['query_id'] in results:
                query.update(status='retained_with_new_physical_replay', replay_result=results[query['query_id']], replay=str(replay_path))
        row['fixed_task_retention'] = {label: dict(Counter(q['status'] for q in row['fixed_queries']
            for source in q['sources'] if source['label'] == label)) for label in ('baseline_6', 'baseline_24')}
        row['fixed_task_replay_cost'] = {k: replay[k] for k in ('action_calls_attempted', 'reset_calls_attempted')}
        row['fixed_task_replay'] = str(replay_path)
    report['status'] = 'complete'
    report['finished_at'] = _now()
    report['totals'] = {'new_collection_actions': sum(r['cost']['collection_actions'] for r in report['sessions']),
        'new_collection_resets': sum(r['cost']['collection_resets'] for r in report['sessions']),
        'new_suite_replay_actions': sum(r['cost']['replay_actions'] for r in report['sessions']),
        'new_suite_replay_resets': sum(r['cost']['replay_resets'] for r in report['sessions']),
        'fixed_task_replay_actions': sum(r['fixed_task_replay_cost']['action_calls_attempted'] for r in report['sessions']),
        'fixed_task_replay_resets': sum(r['fixed_task_replay_cost']['reset_calls_attempted'] for r in report['sessions'])}
    _save(output / 'summary.json', report)
    _save(output / 'seal.json', {'files': {str(p.relative_to(output)): _sha(p) for p in output.rglob('*') if p.is_file()}})
    return output / 'summary.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'finalize'])
    parser.add_argument('--goal', type=Path)
    parser.add_argument('--batch', type=Path)
    parser.add_argument('--baseline-catalog', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(prepare(args.goal, args.batch, args.baseline_catalog, args.output) if args.phase == 'prepare' else finalize(args.output))
