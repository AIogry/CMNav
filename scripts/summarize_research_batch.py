"""Seal a batch summary while keeping each session's memory and tasks bound.

Usage: .env/bin/python scripts/summarize_research_batch.py --batch PATH
The default output is PATH/summary; existing output directories are refused.
This reads actual RGB-D files for repeatability checks and verifies every
frozen delivery. It does not merge memories or re-certify pooled tasks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def semantic_config(plan):
    """Exclude output locations and GPU assignment, never collection settings."""
    cfg = deepcopy(plan['config'])
    for key in ('base_config', 'project_root'):
        cfg.pop(key, None)
    for key in ('output_dir', 'plan_dir'):
        cfg['collection'].pop(key, None)
    cfg['environment_config'].pop('project_root', None)
    cfg['environment_config']['environment'].pop('gpu_device_id', None)
    cfg['environment_config'].get('run', {}).pop('output_dir', None)
    return cfg


def content(run):
    """Read all recorded actions, truth poses and RGB-D bytes, excluding metadata."""
    dataset = read(run / 'dataset.json')
    actions, poses, frames = {}, {}, {}
    for item in dataset['trajectories']:
        tid = item['trajectory_id']
        path = (run / item['path']).resolve()
        if not path.is_relative_to(run / 'trajectories'):
            raise ValueError('Trajectory escapes run')
        actions[tid] = [row['action'] for row in jsonl(path / 'transitions.jsonl')]
        poses[tid] = [{key: row[key] for key in ('position', 'rotation_xyzw')}
                      for row in jsonl(run / 'audit' / (tid + '.jsonl'))]
        expected = set()
        for row in jsonl(path / 'observations.jsonl'):
            for sensor in ('rgb', 'depth'):
                frame = (path / row[sensor]).resolve()
                if not frame.is_relative_to(path / 'frames'):
                    raise ValueError('Frame escapes trajectory')
                relative = str(frame.relative_to(path))
                expected.add(relative)
                frames[tid + '/' + relative] = sha(frame)
        actual = {str(p.relative_to(path)) for p in (path / 'frames').iterdir() if p.is_file()}
        if actual != expected or len(poses[tid]) != len(actions[tid]) + 1:
            raise ValueError('Frame inventory or pose/action alignment mismatch')
    return {'actions': actions, 'poses': poses, 'frames': frames}


def compare(first, second, cache):
    runs = [Path(item['run']) for item in (first, second)]
    for run in runs:
        if run not in cache:
            cache[run] = content(run)
    a, b = [cache[run] for run in runs]
    plans = [read(run / 'audit/plan.json') for run in runs]
    differing_actions = []
    for tid in sorted(set(a['actions']) | set(b['actions'])):
        x, y = a['actions'].get(tid, []), b['actions'].get(tid, [])
        differing_actions.extend([tid, i] for i in range(max(len(x), len(y)))
                                 if i >= len(x) or i >= len(y) or x[i] != y[i])
    max_position = max_angle = 0.0
    compared_poses = different_poses = 0
    for tid in sorted(set(a['poses']) & set(b['poses'])):
        for x, y in zip(a['poses'][tid], b['poses'][tid]):
            compared_poses += 1
            different_poses += x != y
            max_position = max(max_position, math.sqrt(sum(
                (u - v) ** 2 for u, v in zip(x['position'], y['position']))))
            q, r = x['rotation_xyzw'], y['rotation_xyzw']
            if q != r:
                cosine = abs(sum(u * v for u, v in zip(q, r))) / math.sqrt(
                    sum(u * u for u in q) * sum(v * v for v in r))
                max_angle = max(max_angle, math.degrees(2 * math.acos(min(1.0, cosine))))
    mismatched_frames = [key for key in sorted(set(a['frames']) | set(b['frames']))
                         if a['frames'].get(key) != b['frames'].get(key)]
    pose_lengths_equal = ({k: len(v) for k, v in a['poses'].items()} ==
                          {k: len(v) for k, v in b['poses'].items()})
    return {
        'sessions': [first['id'], second['id']],
        'gpus': [first['gpu'], second['gpu']],
        'cross_gpu': first['gpu'] != second['gpu'],
        'seed': [p['config']['seed'] for p in plans],
        'same_collection_settings_except_gpu_and_paths': semantic_config(plans[0]) == semantic_config(plans[1]),
        'same_geometry': plans[0]['geometry_sha256'] == plans[1]['geometry_sha256'],
        'same_asset_fingerprints': plans[0]['fingerprints'] == plans[1]['fingerprints'],
        'actions': {'identical': a['actions'] == b['actions'],
                    'counts': [sum(len(v) for v in x['actions'].values()) for x in (a, b)],
                    'mismatches': len(differing_actions), 'first_mismatches': differing_actions[:10],
                    'sha256': [digest(x['actions']) for x in (a, b)]},
        'poses': {'exactly_identical': a['poses'] == b['poses'],
                  'lengths_equal': pose_lengths_equal, 'paired_observations': compared_poses,
                  'different_paired_observations': different_poses,
                  'max_paired_position_error_m': max_position,
                  'max_paired_angle_error_degrees': max_angle,
                  'sha256': [digest(x['poses']) for x in (a, b)]},
        'rgbd_files': {'all_identical': a['frames'] == b['frames'],
                       'files_hashed': [len(x['frames']) for x in (a, b)],
                       'mismatches': len(mismatched_frames),
                       'first_mismatches': mismatched_frames[:10],
                       'file_hash_inventory_sha256': [digest(x['frames']) for x in (a, b)]},
        'scope': 'Observed repeatability of these runs only; no guarantee for other GPUs, scenes or software.',
    }


def session(batch, job, inputs):
    from cmnav.research_data.delivery import verify
    folder = batch / job['id']
    def load(path):
        inputs[str(path)] = sha(path)
        return read(path)
    result_path = folder / 'result.json'
    result = load(result_path) if result_path.exists() else {'status': 'missing_result'}
    record = {key: job.get(key) for key in ('id', 'role', 'seed', 'gpu')}
    record.update(status=result['status'], error=result.get('error'))
    if not result.get('run'):
        return record, None
    run = Path(result['run']).resolve()
    dataset = load(run / 'dataset.json')
    plan = load(run / 'audit/plan.json')
    record.update(run=str(run), scene_id=plan['scene_id'], collection_id=dataset['run_id'],
                  collection_status=dataset['status'], seed=plan['config']['seed'])
    actual_gpu = plan['config']['environment_config']['environment']['gpu_device_id']
    if actual_gpu != job['gpu'] or (job.get('seed') is not None and record['seed'] != job['seed']):
        raise ValueError('Recorded seed/GPU differs from batch specification: ' + job['id'])
    quality_path, suite_path, replay_path = [folder / p for p in (
        'quality/quality.json', 'tasks/suite.json', 'replay/replay.json')]
    quality = load(quality_path) if quality_path.exists() else None
    suite = load(suite_path) if suite_path.exists() else None
    replay = load(replay_path) if replay_path.exists() else None
    for artifact, key in ((quality, 'run_sha256'), (suite, 'input_run_sha256')):
        if artifact and artifact[key] != inputs[str(run / 'dataset.json')]:
            raise ValueError('Audit/task provenance mismatch: ' + job['id'])
    if replay and (not suite or replay['suite_sha256'] != inputs[str(suite_path)]):
        raise ValueError('Replay provenance mismatch: ' + job['id'])
    budget = quality['budget'] if quality else {}
    actions = dataset.get('action_calls_attempted', 0)
    replay_actions = replay.get('action_calls_attempted', 0) if replay else 0
    resets = dataset.get('reset_calls_attempted', 0)
    replay_resets = replay.get('reset_calls_attempted', 0) if replay else 0
    record['cost'] = {
        'collection_actions': actions, 'collection_resets': resets,
        'requested_collection_actions': dataset['requested_actions'],
        'collector_seconds': dataset.get('wall_seconds'),
        'collect_subprocess_seconds': result.get('stages', {}).get('collect', {}).get('wall_seconds'),
        'replay_actions': replay_actions, 'replay_resets': replay_resets,
        'replay_seconds': replay.get('wall_seconds', 0.0) if replay else None,
        'total_simulator_actions': actions + replay_actions, 'total_resets': resets + replay_resets,
    }
    record['quality'] = {
        'integrity': quality['integrity']['status'] if quality else 'not_audited',
        'trajectories': len(dataset['trajectories']),
        'observations': quality['integrity']['observations'] if quality else None,
        'motion': quality['motion'] if quality else None,
        'coverage': quality['coverage'] if quality else None,
        'action_counts': budget.get('action_counts'), 'phase_counts': budget.get('phase_counts'),
        'scan_fraction': ratio(budget.get('phase_counts', {}).get('scan', 0), actions) if quality else None,
        'waypoint_failures': budget.get('waypoint_failures'), 'end_reasons': budget.get('end_reasons'),
        'raw_bytes': budget.get('raw_bytes'),
        'certified_cross_trajectory_joints': quality['relations']['certified_cross_trajectory_joints'] if quality else None,
    }
    record['tasks'] = {
        'ordinary': suite['ordinary']['selected'] if suite else None,
        'mechanism': suite['mechanism'] if suite else None,
        'replay_status': replay['status'] if replay else 'not_replayed',
        'replay_passed': sum(bool(t['passed']) for t in replay['tasks']) if replay else None,
        'replay_failed': sum(not t['passed'] for t in replay['tasks']) if replay else None,
        'max_position_error_m': max((t['max_position_error_m'] for t in replay['tasks']), default=0.0) if replay else None,
        'max_angle_error_degrees': max((t['max_angle_error_degrees'] for t in replay['tasks']), default=0.0) if replay else None,
    }
    entry = None
    if result['status'] == 'frozen_development':
        delivery = Path(result['delivery']).resolve()
        record['seal_verification'] = verify(delivery)
        release = load(delivery / 'release.json')
        load(delivery / 'seal.json')
        if (Path(release['roots']['raw']).resolve() != run or
                Path(release['task_suite']).resolve() != suite_path.resolve() or
                release['status'] != 'frozen_development'):
            raise ValueError('Delivery is not bound to this session: ' + job['id'])
        entry = {key: record[key] for key in ('id', 'role', 'seed', 'gpu', 'scene_id', 'collection_id')}
        entry.update(delivery=str(delivery), release=str(delivery / 'release.json'),
                     delivery_seal_sha256=inputs[str(delivery / 'seal.json')],
                     learning_manifest=release['learning_manifest'], task_suite=release['task_suite'],
                     memory_scope='Only this learning_manifest may be paired with this task_suite; no cross-session memory pooling.')
    return record, entry


def summarize(batch, output):
    if output.exists():
        raise FileExistsError(output)
    inputs = {str(batch / 'spec.json'): sha(batch / 'spec.json')}
    spec = read(batch / 'spec.json')
    jobs = [job for group in spec['groups'] for job in group['jobs']]
    ids = [job['id'] for job in jobs]
    if len(set(ids)) != len(ids) or any(Path(x).name != x or x in ('.', '..') for x in ids):
        raise ValueError('Job IDs must be unique directory names')
    records, canonical, references, excluded = [], [], [], []
    for job in jobs:
        record, entry = session(batch, job, inputs)
        records.append(record)
        if entry and job.get('role') == 'canonical':
            canonical.append(entry)
        elif job.get('role') == 'timing_reference':
            references.append(entry or {key: record.get(key) for key in ('id', 'role', 'status', 'run')})
        else:
            excluded.append({key: record.get(key) for key in ('id', 'role', 'status', 'error', 'run')})
    by_id = {record['id']: record for record in records}
    phases = {}
    for phase in ('collect', 'finish'):
        path = batch / (phase + '_batch.json')
        if not path.exists():
            continue
        inputs[str(path)] = sha(path)
        report = read(path)
        groups = []
        for group in report['groups']:
            members = [by_id[job['id']] for job in group['jobs']]
            actions = sum(item.get('cost', {}).get('collection_actions', 0) for item in members)
            groups.append({'name': group['name'], 'jobs': [m['id'] for m in members],
                           'wall_seconds': group['wall_seconds'], 'collection_actions': actions,
                           'collection_actions_per_group_second': ratio(actions, group['wall_seconds']) if phase == 'collect' else None,
                           'summed_collector_seconds': sum(m.get('cost', {}).get('collector_seconds') or 0 for m in members)})
        phases[phase] = {'status': report['status'], 'groups': groups}
    pairs = spec.get('determinism_pairs')
    if pairs is None:
        pairs = [pair for pair in (['serial_a', 'parallel_a'], ['serial_b', 'parallel_b'])
                 if all(key in by_id for key in pair)]
    comparisons, cache = [], {}
    for pair in pairs:
        a, b = [by_id[key] for key in pair]
        if all(item.get('collection_status') == 'complete' for item in (a, b)):
            comparisons.append(compare(a, b, cache))
        else:
            comparisons.append({'sessions': pair, 'status': 'not_comparable_incomplete_collection'})
    groups = {g['name']: g for g in phases.get('collect', {}).get('groups', [])}
    speed = None
    if {'serial_two_gpu1', 'parallel_two_gpu01'} <= groups.keys():
        serial, parallel = [groups[k] for k in ('serial_two_gpu1', 'parallel_two_gpu01')]
        signatures = [Counter((by_id[i].get('scene_id'), by_id[i].get('seed'),
                               by_id[i].get('cost', {}).get('collection_actions')) for i in g['jobs'])
                      for g in (serial, parallel)]
        if signatures[0] == signatures[1]:
            speed = {'serial_group': serial['name'], 'parallel_group': parallel['name'],
                     'serial_seconds_divided_by_parallel_seconds': ratio(serial['wall_seconds'], parallel['wall_seconds'])}
    totals = {}
    for label, selected in (('all_physical_runs_including_timing_references', records),
                            ('canonical_role_all_outcomes', [r for r in records if r['role'] == 'canonical'])):
        totals[label] = {key: sum(r.get('cost', {}).get(key, 0) for r in selected) for key in
                         ('collection_actions', 'collection_resets', 'replay_actions', 'replay_resets',
                          'total_simulator_actions', 'total_resets')}
        totals[label]['sessions'] = len(selected)
        totals[label]['status_counts'] = dict(Counter(r['status'] for r in selected))
    summary = {
        'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(), 'batch': str(batch),
        'status': 'complete' if all(r['status'] in ('frozen_development', 'audited_no_mechanism') for r in records) else 'partial',
        'purpose': spec.get('purpose', 'development'), 'sessions': records, 'totals': totals,
        'timing': {'phases': phases, 'paired_group_speed_ratio': speed,
                   'interpretation': 'Exploratory timings. Group collection wall includes planning and subprocess startup. Collector seconds exclude these costs. Serial-before-parallel fixed order without randomized repetitions does not estimate a general speedup or confidence interval. Finish timings include audit, tasks, replay and sealing; no end-to-end speedup inferred.'},
        'determinism': comparisons,
        'limitations': ['Coverage fractions use each session\'s sampled candidates, not floor area; denominators differ by seed.',
                       'Tasks and memory remain session-specific; summing task counts does not count unique task definitions.',
                       'Composition necessity was not audited against a pooled multi-session memory.',
                       'Zero accepted mechanism tasks is a measured outcome, not an automatic reason to discard or replace a seed.',
                       'Repeatability checks read every RGB-D file and compare action sequences and truth poses, excluding timestamps and run metadata.'],
        'source_inputs_sha256': inputs,
        'summarizer_sha256': sha(Path(__file__)),
    }
    index = {'schema_version': 1, 'purpose': 'development', 'batch': str(batch),
             'memory_contract': 'Each sessions entry binds one independent scene-memory collection to its own task suite. Do not union memories or tasks without re-running task exclusion and necessity audits.',
             'sessions': canonical, 'timing_references_excluded_from_default': references,
             'other_sessions_excluded_from_default': excluded}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (('summary.json', summary), ('index.json', index)):
        with (output / name).open('x') as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    seal = {'algorithm': 'sha256', 'files': {name: sha(output / name) for name in ('summary.json', 'index.json')}}
    with (output / 'seal.json').open('x') as stream:
        stream.write(json.dumps(seal, indent=2, sort_keys=True) + '\n')
    return output / 'index.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    batch = args.batch.resolve()
    output = args.output.resolve() if args.output else batch / 'summary'
    print(summarize(batch, output))


if __name__ == '__main__':
    main()
