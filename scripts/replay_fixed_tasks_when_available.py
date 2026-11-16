"""Bounded resource-aware dispatch for the goal's remaining physical replays.

Never controls another process. It waits for measured GPU headroom, runs one
session at a time, and records timeout without relabeling graph-only evidence.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from cmnav.research_data.common import _save, _sha, _now
from cmnav.research_data.tasks import replay_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--max-wait-seconds', type=int, default=600)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = args.analysis.resolve()
    if not folder.is_relative_to(root / 'data'):
        raise ValueError('Analysis must be in this worktree')
    report = json.loads((folder / 'preparation.json').read_text())
    seal = json.loads((folder / 'preparation_seal.json').read_text())
    if seal['files']['preparation.json'] != _sha(folder / 'preparation.json'):
        raise ValueError('Prepared comparison changed')
    state = {'status': 'started', 'started_at': _now(), 'gpu': args.gpu,
             'max_wait_seconds': args.max_wait_seconds, 'readiness_rule': 'two checks at least 10s apart with GPU utilization <=40% and >=4096MiB free',
             'completed_sessions': [], 'polls': 0, 'wait_seconds': 0}
    waited = 0.0
    for row in report['sessions']:
        suite = Path(row['fixed_task_suite'])
        output = suite.parent.parent / 'replay'
        plan = json.loads((Path(row['run']) / 'audit/plan.json').read_text())
        if plan['config']['environment_config']['environment']['gpu_device_id'] != args.gpu:
            raise ValueError('Replay placement must match its recorded environment')
        if output.exists():
            existing = json.loads((output / 'replay.json').read_text())
            if existing['suite_sha256'] != _sha(suite) or existing['status'] not in ('passed', 'no_accepted_tasks'):
                raise ValueError('Existing replay is incomplete or failed; preserve and inspect it')
            state['completed_sessions'].append({'seed': row['seed'], 'replay': str(output / 'replay.json'), 'reused_verified_output': True})
            continue
        consecutive = 0
        state.update(status='waiting_for_gpu_headroom', next_seed=row['seed'])
        print(json.dumps({'status': state['status'], 'seed': row['seed']}), flush=True)
        while consecutive < 2:
            started = time.monotonic()
            query = subprocess.check_output(['nvidia-smi', '--id=' + str(args.gpu),
                '--query-gpu=utilization.gpu,memory.total,memory.used', '--format=csv,noheader,nounits'], text=True)
            utilization, total, used = map(int, query.strip().split(','))
            state['polls'] += 1
            state['last_resource_check_at'] = _now()
            state['last_resource_snapshot'] = {'utilization_percent': utilization, 'free_memory_mib': total-used}
            consecutive = consecutive + 1 if utilization <= 40 and total-used >= 4096 else 0
            state['wait_seconds'] = waited
            _save(folder / 'fixed_replay_dispatch.json', state)
            if consecutive < 2:
                if waited >= args.max_wait_seconds:
                    state['status'] = 'waiting_resource_timeout_no_new_replay_started'
                    _save(folder / 'fixed_replay_dispatch.json', state)
                    print(json.dumps(state), flush=True)
                    raise SystemExit(75)
                time.sleep(min(10, args.max_wait_seconds-waited))
                waited += time.monotonic() - started
        state.update(status='replaying', next_seed=row['seed'])
        _save(folder / 'fixed_replay_dispatch.json', state)
        print(json.dumps({'status': 'replaying', 'seed': row['seed']}), flush=True)
        replay = replay_tasks(suite, output)
        result = json.loads(Path(replay).read_text())
        state['completed_sessions'].append({'seed': row['seed'], 'replay': str(replay), 'status': result['status']})
        _save(folder / 'fixed_replay_dispatch.json', state)
        if result['status'] not in ('passed', 'no_accepted_tasks'):
            raise RuntimeError('Physical replay failed; preserve all journals')
    state.update(status='complete', finished_at=_now(), wait_seconds=waited)
    _save(folder / 'fixed_replay_dispatch.json', state)
    print(json.dumps({'status': 'complete', 'sessions': len(state['completed_sessions'])}), flush=True)


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('MAGNUM_LOG', 'quiet')
    os.environ.setdefault('HABITAT_SIM_LOG', 'quiet')
    main()
