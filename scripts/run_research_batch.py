"""Run independent research sessions with one worker per assigned GPU.

The JSON specification contains ordered groups, each with a list of jobs.
Groups run sequentially; jobs assigned different GPUs run concurrently.
Each job specifies id, config, gpu, and optionally role. No trajectories
within a session are parallelized. Logs, failures and timings are retained.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def command(root, folder, stage, args):
    started = time.monotonic()
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', MAGNUM_LOG='quiet', HABITAT_SIM_LOG='quiet')
    cmd = [sys.executable, '-B', '-u', '-m', 'cmnav.research_data', *args]
    with (folder / (stage + '.log')).open('x') as log:
        result = subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    record = {'command': cmd, 'wall_seconds': time.monotonic() - started,
              'returncode': result.returncode}
    if result.returncode:
        raise RuntimeError(f'{stage} failed; see {folder / (stage + ".log")}')
    return record


def job_run(root, output, job, phase):
    from cmnav.research_data.common import load_config_file
    folder = output / job['id']
    if phase == 'collect':
        folder.mkdir(parents=True, exist_ok=False)
        result = {**job, 'status': 'running', 'stages': {}}
    else:
        result = json.loads((folder / 'result.json').read_text())
        if result['status'] != 'collected':
            raise ValueError('Finish requires a successfully collected session')
    try:
        cfg = load_config_file(Path(job['config']))
        if cfg['environment_config']['environment']['gpu_device_id'] != job['gpu']:
            raise ValueError('GPU assignment differs from configuration')
        def run(stage, args):
            result['stages'][stage] = command(root, folder, stage, args)
            save(folder / 'result.json', result)
        if phase == 'collect':
            run('plan', ['plan', '--config', job['config']])
            plan = Path((folder / 'plan.log').read_text().strip().splitlines()[-1])
            result['plan'] = str(plan)
            run('collect', ['collect', '--config', job['config'], '--plan', str(plan)])
            matches = [line.removeprefix('RUN_DIRECTORY=') for line in
                       (folder / 'collect.log').read_text().splitlines()
                       if line.startswith('RUN_DIRECTORY=')]
            if len(matches) != 1:
                raise RuntimeError('Expected exactly one recorded run directory')
            result['run'] = matches[0]
            result['status'] = 'collected'
        else:
            run_path = result['run']
            quality, tasks, replay, delivery = [folder / x for x in ('quality', 'tasks', 'replay', 'delivery')]
            run('audit', ['audit', '--run', run_path, '--output', str(quality)])
            run('tasks', ['tasks', '--run', run_path, '--output', str(tasks)])
            run('replay', ['replay', '--suite', str(tasks / 'suite.json'), '--output', str(replay)])
            replay_status = json.loads((replay / 'replay.json').read_text())['status']
            if replay_status == 'no_accepted_tasks':
                # Zero yield is a research result, not an execution failure.
                # Retain the complete run and audit, without claiming a
                # mechanism-certified release or silently retrying the seed.
                result['status'] = 'audited_no_mechanism'
            else:
                run('freeze', ['freeze', '--run', run_path, '--quality', str(quality / 'quality.json'),
                               '--suite', str(tasks / 'suite.json'), '--replay', str(replay / 'replay.json'),
                               '--output', str(delivery), '--version', output.name + '_' + job['id']])
                result['delivery'] = str(delivery)
                result['status'] = 'frozen_development'
    except Exception as exc:
        result['status'] = 'failed'
        result['error'] = f'{type(exc).__name__}: {exc}'
    save(folder / 'result.json', result)
    print(json.dumps({'job': job['id'], 'status': result['status']}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--phase', choices=['collect', 'finish'], required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    root, output = Path(spec['project_root']).resolve(), Path(spec['output']).resolve()
    if not output.is_relative_to(root / 'data'):
        raise ValueError('Batch output must be under the worktree data directory')
    ids = [job['id'] for group in spec['groups'] for job in group['jobs']]
    if len(set(ids)) != len(ids) or any(Path(x).name != x or x in ('.', '..') for x in ids):
        raise ValueError('Job IDs must be unique directory names')
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / (args.phase + '_batch.json')
    if report_path.exists():
        raise FileExistsError(report_path)
    report = {'spec': spec, 'phase': args.phase, 'groups': [], 'status': 'running'}
    save(report_path, report)
    for group in spec['groups']:
        started = time.monotonic()
        lanes = {}
        for job in group['jobs']:
            lanes.setdefault(job['gpu'], []).append(job)
        def lane(jobs):
            return [job_run(root, output, job, args.phase) for job in jobs]
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            results = list(pool.map(lane, lanes.values()))
        flat = [item for items in results for item in items]
        report['groups'].append({'name': group['name'], 'wall_seconds': time.monotonic() - started,
                                 'jobs': flat})
        save(report_path, report)
        if any(x['status'] == 'failed' for x in flat):
            report['status'] = 'failed'
            save(report_path, report)
            raise SystemExit('Batch stopped after failed group; logs and partial data retained')
    report['status'] = 'passed'
    save(report_path, report)


if __name__ == '__main__':
    main()
