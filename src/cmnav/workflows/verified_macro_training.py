"""Train and evaluate paired high-level CMLs on full and executable portal graphs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.graph_partitions import audit_portal_interface
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.evaluation.partitioned_cml import HIGH_METHODS, evaluate_partitioned_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, load_json, parameter_hash, tensor_state
from cmnav.runtime.source_snapshot import archive_package_sources


def _timestamp():
    return datetime.now(timezone.utc).isoformat()


def _progress(**fields):
    print(json.dumps({'time': _timestamp(), **fields}, ensure_ascii=False), flush=True)


def project_macro_replay(full_walks, full_edges, retained):
    """Split runs of retained transitions, preserving source trajectory provenance."""
    positions = {action: i for i, action in enumerate(retained)}
    if len(positions) != len(retained) or any(not 0 <= a < len(full_edges) for a in retained):
        raise ValueError('Invalid retained action vocabulary')
    segments = []
    counts = Counter()
    for trajectory_id, trajectory in enumerate(full_walks['trajectories']):
        segment = None
        previous = None
        for step, (source, action, target) in enumerate(trajectory['transitions']):
            if not 0 <= action < len(full_edges) or tuple(full_edges[action]) != (source, target):
                raise ValueError('Macro replay and full interface disagree')
            if previous is not None and source != previous:
                raise ValueError('Discontinuous source macro replay')
            previous = target
            if action not in positions:
                segment = None
                continue
            if segment is None:
                segment = {'source_trajectory': trajectory_id, 'source_start_step': step,
                           'start_node': source, 'transitions': []}
                segments.append(segment)
            local_action = positions[action]
            segment['transitions'].append([source, local_action, target])
            counts[local_action] += 1
    return {'schema': 'cmnav.projected_macro_replay.v1', 'retained_full_actions': list(retained),
            'trajectories': segments, 'edge_counts': [counts[a] for a in range(len(retained))],
            'emitted_transitions': sum(counts.values())}


def project_macro_model(model, retained):
    """Keep all portal prototypes and slice the learned action matrices by edge identity."""
    edges = [model.edges[a] for a in retained]
    projected = GenerativeCognitiveMapLearner(model.n_states, edges, dimension=model.dimension,
        seed=model.seed, device=model.device, learning_rate=model.learning_rate,
        state_learning_rate=model.state_learning_rate, inverse_learning_rate=model.inverse_learning_rate,
        affordance_learning_rate=model.affordance_learning_rate, readout_step_safety=model.readout_step_safety,
        reference_metadata=model.reference_metadata)
    projected.Q = model.Q.clone()
    projected.V = model.V[:, retained].clone()
    projected.W = model.W[retained].clone()
    projected.G = model.G[retained].clone()
    return projected


def retained_action_ids(full, pruned, probe_file):
    """Match costs and witnesses to full actions and verify inclusion against saved probes."""
    for key in ('owner', 'regions', 'port_nodes', 'local_distances'):
        if pruned[key] != full[key]:
            raise ValueError(f'Pruning changed the fixed portal interface field {key}')
    succeeded = set()
    seen = set()
    with gzip.open(probe_file, 'rt', encoding='utf-8') as stream:
        for line in stream:
            item = json.loads(line)
            action, record = item['macro_action'], item['record']
            if action in seen or not 0 <= action < len(full['macros']):
                raise ValueError('Invalid macro probe identity')
            macro = full['macros'][action]
            if (macro['kind'] != 'local' or (macro['source_node'], macro['target_node']) !=
                    (record['start'], record['goal']) or record['controller'] != 'regional'):
                raise ValueError('Probe tested a different local goal')
            if not record['audit']['continuous_valid'] or record['success'] != record['audit']['graph_arrived']:
                raise ValueError('Source macro probe did not pass its route audit')
            if record['success']:
                succeeded.add(action)
            seen.add(action)
    if seen != {row['action'] for row in full['macros'] if row['kind'] == 'local'}:
        raise ValueError('Missing local macro probes')
    keep = sorted(succeeded | {row['action'] for row in full['macros'] if row['kind'] == 'bridge'})
    expected = [{**full['macros'][a], 'action': i} for i, a in enumerate(keep)]
    if expected != pruned['macros'] or [full['edges'][a] for a in keep] != pruned['edges']:
        raise ValueError('Frozen pruned interface differs from certified edges or costs')
    return keep


def evaluate_macro_methods(directory, graph, interface, global_model, local_models, high_model,
                           cohorts, distances, methods, planning, planning_seed):
    """Evaluate goal-independent trained weights on fixed ordered cohorts, logging actual routes."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    identities_before = [parameter_hash(m) for m in (global_model, high_model, *local_models) if m is not None]
    results = []
    for method in methods:
        path = directory / (method + '.jsonl.gz')
        counts, statuses, failure_stages = Counter(), Counter(), Counter()
        elapsed = 0.
        index = 0
        with gzip.open(path, 'xt', compresslevel=3, encoding='utf-8') as stream:
            for cohort, pairs in cohorts.items():
                for start, goal in pairs:
                    record = evaluate_partitioned_task(graph, interface, global_model, local_models, high_model,
                        start=start, goal=goal, controller='regional', high_method=method,
                        config=planning, seed=planning_seed + index)
                    index += 1
                    shortest = int(distances[start, goal])
                    record.update(cohort=cohort, shortest_steps_audit_only=shortest,
                                  path_stretch=record['graph_steps'] / shortest if record['success'] else None)
                    stream.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
                    counts.update(record['counts'])
                    counts['tasks'] += 1
                    counts['successes'] += int(record['success'])
                    if record['success']:
                        counts['successful_graph_steps'] += record['graph_steps']
                    else:
                        failure_stages[record['failure_stage']] += 1
                    statuses[record['status']] += 1
                    elapsed += record['elapsed_seconds']
        results.append({'high_method': method, 'controller': 'regional', 'file': str(path),
                        'sha256': sha256_file(path), 'counts': dict(counts), 'statuses': dict(statuses),
                        'failure_stages': dict(failure_stages), 'elapsed_seconds': elapsed})
    if identities_before != [parameter_hash(m) for m in (global_model, high_model, *local_models) if m is not None]:
        raise RuntimeError('Evaluation mutated frozen model parameters')
    return results


class _RunFiles:
    def __init__(self, output):
        self.output = output
        self.inputs = {}
        self.outputs = {}

    def check(self, path, expected=None):
        path = Path(path).resolve()
        digest = sha256_file(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Unexpected source hash for {path}')
        if self.inputs.setdefault(str(path), digest) != digest:
            raise ValueError(f'Source changed during run: {path}')
        return path

    def read(self, path, expected=None):
        return load_json(self.check(path, expected))

    def checkpoint(self, path, model):
        torch.save(tensor_state(model), path)
        self.outputs[str(path)] = sha256_file(path)

    def save(self, path, value):
        atomic_write_json(path, value)
        self.outputs[str(path)] = sha256_file(path)


def _validate_protocol(protocol):
    if protocol.get('schema') != 'cmnav.verified_macro_training.v1':
        raise ValueError('Unsupported macro training schema')
    epochs = protocol['checkpoints']
    if not epochs or epochs[0] != 0 or epochs != sorted(set(epochs)) or any(type(i) != int for i in epochs):
        raise ValueError('Epoch checkpoints must start at zero and increase strictly')
    if len(set(protocol['seeds'])) != len(protocol['seeds']) or not protocol['seeds']:
        raise ValueError('Require distinct model seeds')
    for methods in (protocol['task_methods'], protocol.get('early_task_methods', ['dijkstra','cml'])):
        if not methods or len(set(methods)) != len(methods) or set(methods) - set(HIGH_METHODS):
            raise ValueError('Invalid high-level evaluation methods')


def _read_sources(files, protocol, manifest):
    source = Path(protocol['source_run']).resolve()
    empirical = Path(protocol['empirical_run']).resolve()
    parent = files.read(source / 'manifest.json', protocol.get('source_manifest_sha256'))
    probes = files.read(empirical / 'manifest.json', protocol.get('empirical_manifest_sha256'))
    if parent['status'] != 'completed' or probes['status'] != 'completed' or Path(probes['source_run']).resolve() != source:
        raise ValueError('Require matching completed source runs')
    if files.read(empirical / 'verification.json')['status'] != 'passed':
        raise ValueError('Empirical interface must have a passing audit')
    if len(parent['graphs']) != 1:
        raise ValueError('This experiment requires one frozen graph')
    old_protocol = files.read(source / 'protocol.json', probes['input_hashes'][str(source / 'protocol.json')])
    graph_entry = parent['graphs'][0]
    directory = Path(graph_entry['directory']).resolve()
    graph_path = directory / 'graph.json'
    data = files.read(graph_path, graph_entry['graph_sha256'])
    graph = BenchmarkGraph(data['n_states'], tuple(map(tuple, data['edges'])), data['family'], data['metadata'])
    tasks = files.read(directory / 'tasks.json', graph_entry['tasks_sha256'])['tasks']
    cohorts = {'development': tasks}
    if protocol.get('fresh_tasks_path'):
        fresh = files.read(protocol['fresh_tasks_path'], protocol['fresh_tasks_sha256'])
        summary = files.read(empirical / 'summary.json')
        previous = {tuple(pair) for row in summary['attachment_repair_probes'] for pair in row['adaptive_diagnostic_pairs']}
        if previous.intersection(map(tuple, fresh)):
            raise ValueError('Additional cohort contains attachment repair development pairs')
        cohorts['heldout'] = fresh
    distances = shortest_step_distances(graph)
    tasks = [p for batch in cohorts.values() for p in batch]
    if len(set(map(tuple, tasks))) != len(tasks) or any(not (0 <= s < graph.n_states and 0 <= g < graph.n_states and distances[s,g] > 0) for s,g in tasks):
        raise ValueError('Task cohorts must contain unique, reachable, nonidentity pairs')
    task_path = files.output / 'tasks.json'
    files.save(task_path, {'tasks': tasks, 'cohorts': cohorts})
    manifest.update(source_run=str(source), empirical_run=str(empirical), graph_path=str(graph_path),
                    tasks_path=str(task_path), source_protocol_path=str(source / 'protocol.json'))
    reference = files.read(parent['reference_path'], parent['reference_sha256'])
    return parent, empirical, directory, old_protocol, graph, cohorts, distances, reference


def _seed_models(files, manifest, protocol, seed, sources, device):
    parent, empirical, graph_dir, old_protocol, graph, _, _, reference = sources
    name = protocol['partition']
    block, = [b for b in parent['blocks'] if b['seed'] == seed and b['partition'] == name
              and b['condition']['name'] == 'trained_current']
    bank = Path(block['directory']).resolve()
    full_path = bank.parent / 'interface.json'
    full = files.read(full_path, block['interface_sha256'])
    prefix = f'{name}_{seed}_trained_current'
    pruned_path = empirical / (prefix + '_pruned_symbolic_interface.json')
    pruned = files.read(pruned_path)
    for interface in (full, pruned):
        if audit_portal_interface(graph, interface)['portal_spurious_pairs']:
            raise ValueError('Interface invented a reachable fine-state pair')
    probe_file = files.check(empirical / (prefix + '_macro_probes.jsonl.gz'))
    keep = retained_action_ids(full, pruned, probe_file)
    full_replay_path = bank / 'high_replay.json'
    full_replay = files.read(full_replay_path)
    projected_replay = project_macro_replay(full_replay, full['edges'], keep)
    quota = old_protocol['high_visits_per_edge']
    complete_counts = Counter(a for row in full_replay['trajectories'] for _,a,_ in row['transitions'])
    if (complete_counts != Counter({a: quota for a in range(len(full['edges']))})
            or projected_replay['edge_counts'] != [quota] * len(keep)):
        raise ValueError('Replay visits differ from source edge quotas')
    seed_dir = files.output / f'seed_{seed}'
    seed_dir.mkdir()
    projected_path = seed_dir / 'pruned_replay.json'
    files.save(projected_path, projected_replay)
    global_path = graph_dir / f'seed_{seed}' / 'global_model.pt'
    local_paths = [bank / f'region_{i:03d}.pt' if r['edges'] else None for i,r in enumerate(full['regions'])]
    def load(path):
        files.check(path, block['model_file_hashes'][str(path)])
        return GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(path), device=device)
    global_model = load(global_path)
    local_models = [load(path) if path else None for path in local_paths]
    full_model = GenerativeCognitiveMapLearner(len(full['port_nodes']), full['edges'], dimension=protocol['high_dimension'],
        seed=seed+50003, reference_metadata=reference, device=device)
    pruned_model = project_macro_model(full_model, keep)
    manifest['seeds'][str(seed)] = {'global_path': str(global_path), 'local_paths': [str(p) if p else None for p in local_paths],
        'full_interface_path': str(full_path), 'pruned_interface_path': str(pruned_path), 'full_replay_path': str(full_replay_path),
        'pruned_replay_path': str(projected_path), 'probe_path': str(probe_file), 'retained_full_actions': keep,
        'full_transitions_per_epoch': sum(complete_counts.values()), 'pruned_transitions_per_epoch': projected_replay['emitted_transitions'],
        'full_batches_per_epoch': len(full_replay['trajectories']), 'pruned_batches_per_epoch': len(projected_replay['trajectories']),
        'historical_high_checkpoint_path': str(files.check(bank / 'high_model.pt', block['model_file_hashes'][str(bank / 'high_model.pt')]))}
    return (seed_dir, global_model, local_models, full, pruned, full_model, pruned_model,
            [row['transitions'] for row in full_replay['trajectories']], [row['transitions'] for row in projected_replay['trajectories']], keep)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    protocol = load_json(args.protocol)
    _validate_protocol(protocol)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    output = (args.output or Path('outputs/verified_macro_training') / run_id).resolve()
    output.mkdir(parents=True, exist_ok=False)
    files = _RunFiles(output)
    manifest = {'schema': 'cmnav.verified_macro_training_run.v1', 'status': 'running', 'started_at': _timestamp(),
                'seeds': {}, 'blocks': [], 'input_hashes': files.inputs, 'output_hashes': files.outputs,
                'torch': torch.__version__, 'numpy': np.__version__, 'device': protocol['device']}
    _progress(stage='start', run=str(output))
    started = perf_counter()
    try:
        files.save(output / 'protocol.json', protocol)
        archive_package_sources(output / 'source')
        device = torch.device(protocol['device'])
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('Requested CUDA device unavailable')
            torch.cuda.set_device(device)
            torch.cuda.set_per_process_memory_fraction(protocol.get('gpu_memory_fraction', .15), device)
            manifest.update(gpu_name=torch.cuda.get_device_name(device), cuda_runtime=torch.version.cuda)
        sources = _read_sources(files, protocol, manifest)
        _, _, _, parent_protocol, graph, cohorts, distances, _ = sources
        planning = {**parent_protocol['planning'], 'reference': 'current',
                    'max_graph_steps': parent_protocol['execution_steps_per_state'] * graph.n_states,
                    'max_model_decisions': parent_protocol['decisions_per_state'] * graph.n_states}
        manifest['planning'] = planning
        atomic_write_json(output / 'manifest.json', manifest)
        for seed in protocol['seeds']:
            (seed_dir, global_model, locals_, full, pruned, full_model, pruned_model,
             full_replay, pruned_replay, keep) = _seed_models(files, manifest, protocol, seed, sources, device)
            info = manifest['seeds'][str(seed)]
            _progress(stage='replay_ready', seed=seed, full=info['full_transitions_per_epoch'],
                      pruned=info['pruned_transitions_per_epoch'])
            for epoch in protocol['checkpoints']:
                for model, replay, name in ((full_model, full_replay, 'full'), (pruned_model, pruned_replay, 'pruned_retrained')):
                    if epoch > model.epochs_completed:
                        _progress(stage='training', seed=seed, condition=name, begin=model.epochs_completed, end=epoch)
                        training = model.fit(replay, epochs=epoch-model.epochs_completed)
                        files.save(seed_dir / f'{name}_training_to_{epoch}.json', training)
                projected_model = project_macro_model(full_model, keep)
                if epoch == 0 and parameter_hash(projected_model) != parameter_hash(pruned_model):
                    raise RuntimeError('Empirical-interface arms differ before training')
                methods = (protocol.get('early_task_methods', ['dijkstra', 'cml'])
                           if epoch < protocol.get('full_methods_from_epoch', 100) else protocol['task_methods'])
                for name, model, interface in (('full', full_model, full), ('full_projected', projected_model, pruned),
                                               ('pruned_retrained', pruned_model, pruned)):
                    _progress(stage='evaluation', seed=seed, epoch=epoch, condition=name)
                    block_dir = seed_dir / f'epoch_{epoch:03d}' / name
                    block_dir.mkdir(parents=True)
                    checkpoint_path = block_dir / 'high_model.pt'
                    files.checkpoint(checkpoint_path, model)
                    block = {'seed': seed, 'epoch': epoch, 'condition': name, 'checkpoint_path': str(checkpoint_path),
                             'high_parameter_hash': parameter_hash(model),
                             'interface_path': info['full_interface_path' if name == 'full' else 'pruned_interface_path'],
                             'diagnostics': model.training_diagnostics(), 'methods': []}
                    if name == 'full' and epoch == parent_protocol['epochs']:
                        old = load_checkpoint(Path(info['historical_high_checkpoint_path']))
                        block['old_checkpoint_max_abs_delta'] = {key: (getattr(model,key).cpu() - torch.as_tensor(old[key])).abs().max().item()
                                                                 for key in ('Q','V','W','G')}
                    block['methods'] = evaluate_macro_methods(block_dir, graph, interface, global_model, locals_, model,
                            cohorts, distances, methods, planning, protocol['planning_seed'])
                    for result in block['methods']:
                        files.outputs[result['file']] = result['sha256']
                    manifest['blocks'].append(block)
                    atomic_write_json(output / 'manifest.json', manifest)
                    _progress(stage='block_complete', seed=seed, epoch=epoch, condition=name,
                              successes={m['high_method']: m['counts']['successes'] for m in block['methods']})
        if any(sha256_file(Path(p)) != digest for p,digest in files.inputs.items()):
            raise RuntimeError('A frozen input changed during training')
        manifest.update(status='completed', finished_at=_timestamp(), elapsed_seconds=perf_counter()-started,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)
    except BaseException as exc:
        manifest.update(status='failed', finished_at=_timestamp(), error=f'{type(exc).__name__}: {exc}', elapsed_seconds=perf_counter()-started)
        raise
    finally:
        atomic_write_json(output / 'manifest.json', manifest)
    _progress(stage='complete', run=str(output))
    return 0
