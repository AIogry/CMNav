"""Recompute fine navigation, high-level readouts and paired outcomes from saved records."""
from __future__ import annotations

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.methods.replay_goal_readout import make_goal_examples
from cmnav.reporting.partitioned_cml import audit_partitioned_record
from cmnav.reporting.verified_macro_training import audit_high_imagination, matrix_hash, paired_outcomes
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, load_json


MODES = ('unchanged_300', 'one_step', 'future_goal')


def _matrices(path, edges, n_states, expected_hash=None):
    path = Path(path)
    if expected_hash and sha256_file(path) != expected_hash:
        raise ValueError(f'Checkpoint fingerprint mismatch: {path}')
    checkpoint = load_checkpoint(path)
    if list(map(tuple, checkpoint['edges'])) != list(map(tuple, edges)) or checkpoint['n_states'] != n_states:
        raise ValueError(f'State or action identity mismatch: {path}')
    return {name: np.asarray(checkpoint[name]) for name in ('Q', 'V', 'W', 'G')}


def _probe_audit(model, edges, train, probes, reported):
    fit_pairs = {(s, goal) for s, _, immediate, future, _ in train for goal in (immediate, future)}
    probe_pairs = {(s, future) for s, _, _, future, _ in probes}
    if fit_pairs & probe_pairs:
        raise ValueError('Readout train/probe pairs overlap')
    rows = [r for r in probes if r[4] > 1]
    span_counts = Counter(r[4] for r in rows)
    if (len(rows) != reported['replay_examples'] or len({(r[0], r[3]) for r in rows}) != reported['unique_pairs']
            or dict(span_counts) != {int(k): v for k, v in reported['spans'].items()}):
        raise ValueError('Stored multistep readout probe sample differs from replay')
    eligible = defaultdict(list)
    for action, (s, _) in enumerate(edges):
        eligible[s].append(action)
    readout = model['W'].astype(np.float64)
    q = model['Q'].astype(np.float64)
    exact_wins = 0
    plausible_wins = 0
    for source, action, _, goal, _ in rows:
        actions = eligible[source]
        scores = readout[actions] @ (q[:, goal] - q[:, source])
        best = scores.max()
        tied = np.isclose(scores, best, atol=1e-5, rtol=2e-5)
        if tied[actions.index(action)]:
            plausible_wins += 1
            exact_wins += int(tied.sum() == 1)
    if not exact_wins <= reported['replay_first_action_matches'] <= plausible_wins:
        raise ValueError('Multistep replay first-action agreement disagrees with saved W')
    return {'checked_examples': len(rows), 'correct_lower_bound': exact_wins,
            'correct_upper_bound': plausible_wins, 'reported_correct': reported['replay_first_action_matches']}


def _check_task_records(method_record, graph, interface, models, groups, distances, protocol, checks):
    path = Path(method_record['file'])
    if sha256_file(path) != method_record['sha256']:
        raise ValueError(f'Evaluation fingerprint mismatch: {path}')
    records = {cohort: {} for cohort in groups}
    methods = method_record['high_method']
    portal_index = {p: i for i, p in enumerate(interface['port_nodes'])}
    counts, statuses, stages = Counter(), Counter(), Counter()
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            pair = row['start'], row['goal']
            cohort = row['cohort']
            if cohort not in groups or pair not in groups[cohort] or pair in records[cohort]:
                raise ValueError('Unexpected or repeated task in readout evaluation')
            if row['high_method'] != methods or row['controller'] != 'regional':
                raise ValueError('Planner identity differs from declared readout method')
            if row['shortest_steps_audit_only'] != distances[pair]:
                raise ValueError('Reference distance differs from independent BFS')
            checks.update(audit_partitioned_record(row, graph, interface, {'reference': 'current'}, protocol, models))
            checks.update(audit_high_imagination(row, models['high'], interface))
            counts.update(row['counts'])
            counts['tasks'] += 1
            counts['successes'] += int(row['success'])
            if row['success']:
                counts['successful_graph_steps'] += row['graph_steps']
                if not np.isclose(row['path_stretch'], row['graph_steps'] / distances[pair]):
                    raise ValueError('Incorrect path stretch on successful task')
            else:
                stages[row['failure_stage']] += 1
            statuses[row['status']] += 1
            records[cohort][pair] = {'success': bool(row['success']), 'graph_steps': row['graph_steps'],
                'model_decisions': row['counts']['model_decisions'], 'status': row['status'],
                'actions': row['actions'],
                'high_called': bool(row['high_decisions']) if methods == 'cml' else row['high_plan'] is not None,
                'high_pair': (tuple(portal_index[row['attachments'][k]] for k in ('entry','exit'))
                              if row['attachments'] else None)}
    if any(set(records[c]) != groups[c] for c in groups):
        raise ValueError('Missing readout evaluation pairs')
    if counts != Counter(method_record['counts']) or statuses != Counter(method_record['statuses']) or stages != Counter(method_record['failure_stages']):
        raise ValueError('Saved readout task or stage totals disagree with audit')
    checks['task_records'] += counts['tasks']
    return records


def _verify_parent_routes(method, records):
    path = Path(method['file'])
    if sha256_file(path) != method['sha256']:
        raise ValueError('Parent epoch baseline evaluation file changed')
    seen = set()
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            cohort, pair = row['cohort'], (row['start'], row['goal'])
            key = (cohort, pair)
            if row['high_method'] != method['high_method'] or key in seen or pair not in records.get(cohort, {}):
                raise ValueError('Unchanged readout parent has unexpected planner or cohort')
            seen.add(key)
            if any(records[cohort][pair][k] != row[k] for k in ('actions', 'success', 'status')):
                raise ValueError(f'Unchanged readout route differs from parent: {method["high_method"]}, {key}')
    if len(seen) != sum(len(group) for group in records.values()):
        raise ValueError('Unchanged readout has missing parent routes')
    return len(seen)


def _write_report(out, summary):
    lines = ['# 使用宏重放中的未来目标训练高层动作评分', '',
        '每个模型种子从同一份高层检查点出发。优化只更新动作读出 W。one_step 以当前动作的直接后继作为目标，future_goal 以同一条已实现宏轨迹中的后续状态作为目标。两种监督的源状态和首个动作相同。', '',
        '| 种子 | 队列 | 规划器 | 原权重 | 单步目标 | 未来目标 | 相对单步新增成功 / 新增失败 | 共同成功路径步数 单步 / 未来 |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary['comparisons']:
        if row['left'] != 'one_step' or row['right'] != 'future_goal' or row['subset'] != 'all':
            continue
        baseline = next(r for r in summary['results'] if (r['seed'], r['cohort'], r['method'], r['mode']) ==
                        (row['seed'], row['cohort'], row['method'], 'unchanged_300'))
        tn = row['tasks']
        lines.append(f"| {row['seed']} | {row['cohort']} | {row['method']} | {baseline['successes']}/{tn} | {row['left_successes']}/{tn} | {row['right_successes']}/{tn} | {row['wins']} / {row['losses']} | {row['left_steps_on_joint']} / {row['right_steps_on_joint']} |")
    lines += ['', 'CML 高层实际作出动作选择的子集与完整配对记录见 summary.json。开发队列与新队列分别在两个种子下重复；新队列使用相同场景、观察图、区域和局部控制器。', '',
        '| 种子 | 模式 | 留出多步重放记录中预测首动作正确 | 不同门户对 |', '| ---: | --- | ---: | ---: |']
    for row in summary['probes']:
        p = row['probe']
        lines.append(f"| {row['seed']} | {row['mode']} | {p['replay_first_action_matches']}/{p['replay_examples']} | {p['unique_pairs']} |")
    lines += ['', '## 细状态任务映射到的首次高层查询', '',
        '仅统计两种读出都实际执行了高层 CML 动作选择的细状态任务。根据首次高层决策时的入口和目标门户，检查这对门户是否作为跨度至少两步的目标出现在读出训练中。新细状态任务仍可能共享已训练的门户对。表中单步组和未来组使用相同的细状态任务。', '',
        '| 种子 | 队列 | 多步监督 | 细状态任务数 | 不同首门户对 | 单步目标成功 | 未来目标成功 | 新增成功 / 新增失败 |',
        '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for row in summary['comparisons']:
        if (row['left'], row['right'], row['method']) != ('one_step', 'future_goal', 'cml'):
            continue
        if row['subset'] not in ('high_called_first_multistep_seen','high_called_first_multistep_unseen'):
            continue
        label = '见过' if row['subset'].endswith('_seen') else '未见'
        n = row['tasks']
        small = '（少于5）' if n < 5 else ''
        lines.append(f"| {row['seed']} | {row['cohort']} | {label} | {n}{small} | {row['distinct_first_portal_pairs']} | {row['left_successes']} | {row['right_successes']} | {row['wins']} / {row['losses']} |")
    lines += ['', '表中的“未见”指首次门户对没有出现在跨度至少两步的附加读出训练标签中。该门户对仍可能受到单步监督、原始300轮训练，或与其他查询共享下游动作。每个查询后续的门户对可能再次变化。', '',
        '重放中的不同路径可从同一源状态通往同一目标。探测指标衡量对重放首动作的复现。任务成功以实际底层连续路线到达目标计。配对路径步数仅汇总两种方法均成功的任务。']
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def verify_and_summarize(out, manifest, parent):
    """Audit the fixed checkpoints and every outcome of the paired readout comparison."""
    out = Path(out)
    experiment = load_json(out / 'protocol.json')
    protocol = load_json(parent['source_protocol_path'])
    data = load_json(parent['graph_path'])
    graph = BenchmarkGraph(data['n_states'], tuple(map(tuple, data['edges'])), data['family'], data['metadata'])
    distances = shortest_step_distances(graph)
    task_record = load_json(parent['tasks_path'])
    groups = {name: set(map(tuple, pairs)) for name, pairs in task_record['cohorts'].items()}
    if sum(map(len, groups.values())) != len(set(map(tuple, task_record['tasks']))) or set.union(*groups.values()) != set(map(tuple, task_record['tasks'])):
        raise ValueError('Readout cohorts overlap or disagree with saved tasks')
    seeds = sorted(map(int, parent['seeds']))
    checked, outcomes, probes, training_labels = Counter(), {}, [], {}
    parent_files = {**parent['input_hashes'], **parent['output_hashes']}
    for path, digest in manifest['input_hashes'].items():
        if (path in parent_files and digest != parent_files[path]) or sha256_file(Path(path)) != digest:
            raise ValueError(f'Source fingerprint differs from parent experiment: {path}')
    expected = {(seed, mode) for seed in seeds for mode in MODES}
    actual = [(b['seed'], b['mode']) for b in manifest['blocks']]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Incomplete readout training blocks')
    for seed in seeds:
        source = parent['seeds'][str(seed)]
        interface = load_json(source['pruned_interface_path'])
        edges = interface['edges']
        base_block, = [b for b in parent['blocks'] if b['seed'] == seed and b['condition'] == 'pruned_retrained' and b['epoch'] == experiment['base_epoch']]
        base_path = base_block['checkpoint_path']
        base = _matrices(base_path, edges, len(interface['port_nodes']), parent['output_hashes'][base_path])
        models = {'global': _matrices(source['global_path'], graph.edges, graph.n_states),
                  'local': [_matrices(p, r['edges'], len(r['nodes'])) if p else None
                            for p, r in zip(source['local_paths'], interface['regions'])]}
        train, validation = make_goal_examples(load_json(source['pruned_replay_path'])['trajectories'], edges, experiment['horizon'], experiment['split_seed'])
        examples = manifest['examples'][str(seed)]
        example_path = Path(examples['file'])
        if sha256_file(example_path) != examples['sha256']:
            raise ValueError('Frozen replay examples differ from their published hash')
        saved = load_json(example_path)
        if (saved['training'] != train or saved['readout_probe'] != validation or
                saved['columns'] != ['source', 'first_action', 'immediate', 'achieved', 'steps']):
            raise ValueError('Achieved goals or withheld pairs differ from recorded replay segments')
        training_labels[seed] = {mode: {(row[0], row[col]) for row in train}
                                 for mode, col in (('one_step', 2), ('future_goal', 3))}
        training_labels[seed]['multistep'] = {(r[0], r[3]) for r in train if r[4] > 1}
        for mode in MODES:
            block, = [b for b in manifest['blocks'] if b['seed'] == seed and b['mode'] == mode]
            high = _matrices(block['checkpoint_path'], edges, len(interface['port_nodes']), block['checkpoint_sha256'])
            if matrix_hash(high) != block['parameter_hash']:
                raise ValueError('Saved readout parameter identity mismatch')
            settings = block['training']
            if mode == 'unchanged_300':
                if settings['steps'] or settings['training_examples_drawn']:
                    raise ValueError('Unchanged model reports extra training')
            elif (settings['steps'] != experiment['steps'] or settings['batch_size'] != experiment['batch_size']
                    or settings['training_examples_drawn'] != experiment['steps'] * experiment['batch_size']
                    or settings['learning_rate'] != experiment['learning_rate'] or settings['mode'] != mode
                    or settings['minibatch_seed'] != experiment['optimization_seed'] + seed):
                raise ValueError('Replay training conditions differ from paired protocol')
            models['high'] = high
            frozen = ('Q', 'V', 'G', 'W') if mode == 'unchanged_300' else ('Q', 'V', 'G')
            if any(not np.array_equal(base[k], high[k]) for k in frozen):
                raise ValueError('Readout fine-tuning changed frozen matrix values')
            verification = _probe_audit(high, edges, train, validation, block['probe'])
            probes.append({'seed': seed, 'mode': mode, 'probe': block['probe'], 'probe_audit': verification})
            names = [m['high_method'] for m in block['methods']]
            if sorted(names) != sorted(experiment['methods']):
                raise ValueError('Missing or duplicated readout method')
            for method in block['methods']:
                records = _check_task_records(method, graph, interface, models, groups, distances, protocol, checked)
                if mode == 'unchanged_300':
                    reference, = [m for m in base_block['methods'] if m['high_method'] == method['high_method']]
                    checked['unchanged_parent_routes_matched'] += _verify_parent_routes(reference, records)
                for cohort, rows in records.items():
                    outcomes[seed, mode, method['high_method'], cohort] = rows
            checked['checkpoints'] += 1
    results, comparisons = [], []
    for (seed, mode, method, cohort), records in outcomes.items():
        high = [r for r in records.values() if r['high_called']]
        results.append(dict(seed=seed, mode=mode, method=method, cohort=cohort, tasks=len(records),
            successes=sum(r['success'] for r in records.values()), high_calls=len(high),
            successes_on_high_calls=sum(r['success'] for r in high),
            high_query_pairs_covered_by_one_step_labels=sum(r['high_pair'] in training_labels[seed]['one_step'] for r in high),
            high_query_pairs_covered_by_future_goal_labels=sum(r['high_pair'] in training_labels[seed]['future_goal'] for r in high),
            failure_statuses=dict(Counter(r['status'] for r in records.values() if not r['success']))))
    for seed in seeds:
        for method in experiment['methods']:
            for cohort in groups:
                for left, right in (('unchanged_300','one_step'), ('unchanged_300','future_goal'), ('one_step','future_goal')):
                    before, after = (outcomes[seed, mode, method, cohort] for mode in (left, right))
                    subsets = {'all': set(before)}
                    if method == 'cml':
                        called = {p for p in before if before[p]['high_called'] and after[p]['high_called']}
                        if any(before[p]['high_pair'] != after[p]['high_pair'] for p in called):
                            raise ValueError('Readout modes differ in initial high-level subgoals')
                        seen = {p for p in called if before[p]['high_pair'] in training_labels[seed]['multistep']}
                        subsets.update(high_called_both=called, high_called_first_multistep_seen=seen,
                                       high_called_first_multistep_unseen=called - seen)
                    for subset, keys in subsets.items():
                        a, b = {p: before[p] for p in keys}, {p: after[p] for p in keys}
                        comparisons.append(dict(seed=seed, method=method, cohort=cohort, left=left, right=right,
                            subset=subset, **paired_outcomes(a, b),
                            distinct_first_portal_pairs=len({a[p]['high_pair'] for p in keys if a[p]['high_called']}),
                            win_pairs=sorted(p for p in keys if not a[p]['success'] and b[p]['success']),
                            loss_pairs=sorted(p for p in keys if a[p]['success'] and not b[p]['success'])))
    summary = {'seeds':seeds, 'results':results, 'comparisons':comparisons, 'probes':probes}
    _write_report(out, summary)
    atomic_write_json(out / 'summary.json', summary)
    atomic_write_json(out / 'verification.json', {'status':'passed', **dict(checked),
        'recomputed_actions_routes_work_and_goal_readout':True, 'unchanged_Q_V_G':True, 'unchanged_baseline_W':True})
    return summary
