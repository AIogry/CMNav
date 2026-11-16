"""Run under the consumer environment; verify frozen batch reader/task contracts.

No Simulator is constructed. All trajectory manifests and files are checked
by the actual reader; first/last frames and an eight-action window are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np

try:
    reader_module = importlib.import_module('cmnav.data.trajectories')
except ModuleNotFoundError as exc:
    if exc.name not in ('cmnav.data', 'cmnav.data.trajectories'):
        raise
    reader_module = importlib.import_module('cmnav.trajectories')
from habitat.datasets.pointnav.pointnav_dataset import PointNavDatasetV1


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify(batch, output):
    batch, output = Path(batch).resolve(), Path(output).resolve()
    if not output.is_relative_to(Path(__file__).resolve().parents[1] / 'data'):
        raise ValueError('Verification output must stay in data worktree')
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    spec = json.loads((batch / 'spec.json').read_text())
    reader_path = Path(reader_module.__file__).resolve()
    task_module = importlib.import_module(PointNavDatasetV1.__module__)
    task_path = Path(task_module.__file__).resolve()
    report = {'schema_version': 1, 'status': 'running', 'python': sys.executable,
              'reader_module': reader_module.__name__, 'reader_path': str(reader_path), 'reader_sha256': sha(reader_path),
              'task_loader_path': str(task_path), 'task_loader_sha256': sha(task_path),
              'verification_script_sha256': sha(Path(__file__)), 'batch': str(batch), 'sessions': [],
              'scope': 'All trajectory integrity/T+1, first and last arrays, first 8-step window; all task definitions loaded by official loader. No simulator/model execution.'}
    official_ids = set()
    for group in spec['groups']:
        for job in group['jobs']:
            row = {'id': job['id'], 'status': 'checking'}
            try:
                folder = batch / job['id']
                result = json.loads((folder / 'result.json').read_text())
                if result['status'] != 'frozen_development':
                    raise ValueError('Session is not frozen')
                run = Path(result['run'])
                plan = json.loads((run / 'audit/plan.json').read_text())
                manifest = json.loads((run / 'dataset.json').read_text())
                if manifest['plan_sha256'] != sha(run / 'audit/plan.json'):
                    raise ValueError('Collection plan changed')
                learning_path = folder / 'delivery/learning.json'
                release_seal = json.loads((folder / 'delivery/seal.json').read_text())
                if release_seal['files']['learning.json'] != sha(learning_path):
                    raise ValueError('Learning manifest differs from release seal')
                learning = json.loads(learning_path.read_text())
                if learning['trajectory_schema_version'] != 1 or learning['observation_fields'] != ['rgb', 'depth']:
                    raise ValueError('Unexpected learning contract')
                checks = []
                for trajectory in learning['trajectories']:
                    directory = Path(trajectory['path']).resolve()
                    if not directory.is_relative_to(run / 'trajectories') or sha(directory / 'manifest.json') != trajectory['manifest_sha256']:
                        raise ValueError('Learning trajectory binding changed')
                    reader = reader_module.TrajectoryReader(directory)
                    if reader.summary['observation_count'] != len(reader) + 1:
                        raise ValueError('T+1 violated')
                    for index in (0, len(reader)):
                        obs = reader.observation(index)
                        if set(obs) != {'rgb', 'depth'} or obs['rgb'].dtype != np.uint8 or obs['depth'].dtype != np.float32:
                            raise ValueError('Unexpected sensor contract')
                        if obs['rgb'].shape != (256, 256, 3) or obs['depth'].shape != (256, 256):
                            raise ValueError('Unexpected sensor shape')
                    window = next(reader.windows(length=8, stride=8))
                    if [x['index'] for x in window] != list(range(8)):
                        raise ValueError('Window does not preserve reset-local indices')
                    checks.append({'trajectory_id': trajectory['trajectory_id'], 'actions': len(reader),
                                   'observation_count': reader.summary['observation_count']})
                expected_ids = {t['trajectory_id'] for t in manifest['trajectories']}
                if {t['trajectory_id'] for t in checks} != expected_ids or len(checks) != len(expected_ids):
                    raise ValueError('Learning manifest does not match full session')
                suite_path = folder / 'tasks/suite.json'
                suite = json.loads(suite_path.read_text())
                if suite['run'] != str(run) or suite['input_run_sha256'] != sha(run / 'dataset.json'):
                    raise ValueError('Task suite not bound to session')
                task_counts = {}
                for label, expected in [('ordinary', suite['ordinary']['selected']), ('mechanism', suite['mechanism']['accepted'])]:
                    path = folder / 'tasks' / (label + '_development.json')
                    if sha(path) != suite['files'][path.name]:
                        raise ValueError('Task file changed')
                    dataset = PointNavDatasetV1()
                    dataset.from_json(path.read_text(), scenes_dir=plan['config']['environment_config']['dataset']['scenes_dir'])
                    if len(dataset.episodes) != expected or len({e.episode_id for e in dataset.episodes}) != expected:
                        raise ValueError('Task count/IDs invalid')
                    if not all(Path(e.scene_id).is_file() for e in dataset.episodes):
                        raise ValueError('Task scene asset unavailable')
                    if label == 'ordinary':
                        official_ids.update((e.scene_id, e.episode_id) for e in dataset.episodes)
                    task_counts[label] = expected
                row.update(status='passed', run=str(run), learning_manifest=str(learning_path),
                    learning_manifest_sha256=sha(learning_path), task_suite_sha256=sha(suite_path),
                    trajectories=checks, task_counts=task_counts)
            except Exception as exc:
                row.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            report['sessions'].append(row)
    report['status'] = 'passed' if all(s['status'] == 'passed' for s in report['sessions']) else 'failed'
    if sha(reader_path) != report['reader_sha256'] or sha(task_path) != report['task_loader_sha256']:
        report['status'] = 'failed'
        report['error'] = 'Consumer implementation changed during verification'
    report['totals'] = {'trajectories_checked': sum(len(s.get('trajectories', [])) for s in report['sessions']),
        'observations_counted': sum(t['observation_count'] for s in report['sessions'] for t in s.get('trajectories', [])),
        'ordinary_instances': sum(s.get('task_counts', {}).get('ordinary', 0) for s in report['sessions']),
        'ordinary_unique_scene_episode_ids': len(official_ids),
        'mechanism_instances': sum(s.get('task_counts', {}).get('mechanism', 0) for s in report['sessions'])}
    report['wall_seconds'] = time.monotonic() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    output.with_suffix('.seal.json').write_text(json.dumps({'files': {output.name: sha(output)}}, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.batch, args.output)
    print(json.dumps({'status': result['status'], 'totals': result['totals']}))
    raise SystemExit(0 if result['status'] == 'passed' else 1)
