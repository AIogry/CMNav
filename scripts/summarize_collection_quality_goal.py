"""Seal the collection-quality goal's learning entry, comparisons and costs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from cmnav.research_data.common import _now, _sha, _save


def build(goal, landmarks, segments, segment_verification, output):
    goal, landmarks, segments, segment_verification, output = [Path(p).resolve() for p in
        (goal, landmarks, segments, segment_verification, output)]
    if output.exists():
        raise FileExistsError(output)
    sources = {}

    def read(path):
        sources[str(path)] = _sha(path)
        return json.loads(path.read_text())

    def sealed(folder, name='seal.json'):
        seal = read(folder / name)
        for filename, expected in seal['files'].items():
            path = (folder / filename).resolve()
            if not path.is_relative_to(folder) or _sha(path) != expected:
                raise ValueError(f'Seal mismatch: {path}')
            sources[str(path)] = expected

    sealed(goal.parent)
    registration = read(goal)
    sealed(landmarks / 'landmark_analysis')
    analysis = read(landmarks / 'landmark_analysis/summary.json')
    if (analysis['status'] != 'complete' or Path(analysis['goal']) != goal
            or Path(analysis['batch']) != landmarks):
        raise ValueError('Landmark analysis incomplete')
    sealed(segments)
    caps = read(segments / 'summary.json')
    sealed(segment_verification)
    verification = read(segment_verification / 'verification.json')
    if (verification['status'] != 'passed' or verification['source_seal_sha256'] != _sha(segments / 'seal.json')
            or len(verification['arms']) != 57 or caps['status'] != 'complete'
            or Path(caps['goal']) != goal or caps['goal_sha256'] != _sha(goal)
            or Path(verification['source_output']) != segments
            or {c['case']['case_id'] for c in caps['cases']} != {c['case_id'] for c in registration['segment_cap_experiment']['cases']}):
        raise ValueError('Segment diagnostics not fully verified')
    sealed(landmarks, 'consumer_compatibility.seal.json')
    consumer = read(landmarks / 'consumer_compatibility.json')
    if (consumer['status'] != 'passed' or consumer['totals']['trajectories_checked'] != 72
            or Path(consumer['batch']) != landmarks):
        raise ValueError('Consumer compatibility incomplete')
    sessions, point_sets = [], {}
    for row in analysis['sessions']:
        registered = next(j for j in registration['landmark_experiment']['jobs'] if j['id'] == row['id'])
        old = read(Path(registered['fixed_audit']))
        new = read(Path(row['fixed_audit']))
        if old['points_file_sha256'] != new['points_file_sha256']:
            raise ValueError('Independent audit points differ')
        old_points, new_points = [set(q['coverage']['covered_point_indices']) for q in (old, new)]
        old_headings, new_headings = [set(map(tuple, q['coverage']['observed_point_heading_pairs'])) for q in (old, new)]
        changes = {'retained_old_points': len(old_points & new_points), 'lost_old_points': len(old_points - new_points),
                   'gained_points': len(new_points - old_points), 'retained_old_point_headings': len(old_headings & new_headings),
                   'lost_old_point_headings': len(old_headings - new_headings), 'gained_point_headings': len(new_headings - old_headings)}
        sealed(Path(row['learning_manifest']).parent)
        learning = read(Path(row['learning_manifest']))
        if len(learning['trajectories']) != 24:
            raise ValueError('Wrong learning budget')
        quality_path = landmarks / row['id'] / 'quality/quality.json'
        quality = read(quality_path)
        session = {**row, 'session_key': f"{row['scene_id']}_seed{row['seed']}_landmark32_n24",
                   'point_set_changes': changes, 'quality': str(quality_path),
                   'environment_config': read(Path(row['run']) / 'audit/plan.json')['config']['environment_config'],
                   'observations': quality['integrity']['observations'],
                   'certified_joints': len(quality['integrity']['reset_joint_certificates']),
                   'byte_identical_joints': sum(j['rgb_and_depth_identical'] for j in quality['integrity']['reset_joint_certificates'])}
        sessions.append(session)
        point_sets[row['seed']] = (old, new)
    if len(sessions) != 3 or {s['seed'] for s in sessions} != {104759, 104761, 104773}:
        raise ValueError('Missing or substituted seeds')
    costs = {**analysis['totals'], 'segment_diagnostic_actions': verification['physical_actions_verified'],
             'segment_diagnostic_resets': verification['physical_resets_verified']}
    costs['total_new_simulator_actions'] = sum(costs[k] for k in
        ('new_collection_actions', 'new_suite_replay_actions', 'fixed_task_replay_actions', 'segment_diagnostic_actions'))
    costs['total_new_resets'] = sum(costs[k] for k in
        ('new_collection_resets', 'new_suite_replay_resets', 'fixed_task_replay_resets', 'segment_diagnostic_resets'))
    aggregate = {}
    for label in ('landmark16', 'landmark32'):
        failures = Counter()
        for s in sessions:
            failures.update(s['budget'][label]['waypoint_failures'])
        aggregate[label] = {'mean_point_coverage': mean(s['coverage'][label]['fraction'] for s in sessions),
            'mean_heading_coverage': mean(s['coverage'][label]['point_heading_bins_fraction'] for s in sessions),
            'forward_actions': sum(s['motion'][label]['forward_denominator'] for s in sessions),
            'forward_collisions': sum(s['motion'][label]['forward_collisions'] for s in sessions),
            'stalled_forward': sum(s['motion'][label]['stalled_forward'] for s in sessions),
            'waypoint_failures': dict(failures), 'raw_bytes': sum(s['budget'][label]['raw_bytes'] for s in sessions),
            'scan_actions': sum(s['budget'][label]['phase_counts'].get('scan', 0) for s in sessions),
            'mechanism_candidates': sum(s['tasks'][label]['candidates'] for s in sessions),
            'accepted_mechanism_tasks': sum(s['tasks'][label]['accepted'] for s in sessions)}
    retention = {}
    for label in ('baseline_6', 'baseline_24'):
        counts = Counter()
        for s in sessions:
            counts.update(s['fixed_task_retention'][label])
        retention[label] = dict(counts)
    summary = {'schema_version': 1, 'created_at': _now(), 'status': 'complete',
        'aggregate_landmarks': aggregate, 'physical_costs': costs, 'fixed_task_retention': retention,
        'segment_caps': caps['totals_by_cap'], 'segment_verification': str(segment_verification / 'verification.json'),
        'source_depth_layout_note': verification['meaning'], 'consumer_verification': str(landmarks / 'consumer_compatibility.json'),
        'per_seed_point_set_changes': {s['seed']: s['point_set_changes'] for s in sessions},
        'limitations': ['Three development seeds in one scene; no cross-scene or training-success claim.',
            'Landmark definitions change, so landmark-pair counts are descriptive, not a fixed topological denominator.',
            'Missing exact old starts is unsupported in the registered graph, not physical unreachability.',
            'Old mechanism tasks were conditioned on old memory; retention is compatibility evidence, not an unbiased quality score.',
            'Fixed old queries from 6/24 baselines may duplicate; replays are deduplicated by exact task definition.',
            '192/288 diagnostic caps both exceed the unchanged full-trajectory budget of 160; they are not distinct effective segment limits in that collector.',
            'GPU timing occurred with other workloads; action budgets are the controlled comparison.']}
    index = {'schema_version': 1, 'dataset_version': output.name, 'status': 'complete', 'goal_plan': str(goal),
        'sessions': sessions, 'segment_diagnostics': str(segments / 'summary.json'),
        'segment_diagnostics_verification': str(segment_verification / 'verification.json'),
        'learning_inputs': ['rgb', 'depth', 'actual_actions'], 'generic_parameter_training_split': 'unassigned',
        'permissions': 'All truth, fixed queries, waypoint/identity labels and segment-cap trajectories are privileged diagnostics, not default training inputs.',
        'memory_rule': 'Each session uses its own task suite. Do not pool 16/32 memories or copy labels across them without a new audit.'}
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (seed, pair), color in zip(sorted(point_sets.items()), ['#1976d2', '#f18701', '#239a5a']):
        for audit, style in zip(pair, ['--', '-']):
            x = [160 * (i + 1) for i in range(24)]
            axes[0].plot(x, [100 * t['cumulative_covered_points'] / audit['coverage']['denominator'] for t in audit['trajectories']], color=color, linestyle=style)
            axes[1].plot(x, [100 * t['cumulative_point_heading_bins'] / audit['coverage']['point_heading_bins_possible'] for t in audit['trajectories']], color=color, linestyle=style)
    for ax, title, upper in zip(axes, ['Fixed-point position coverage', 'Fixed point-heading occupancy'], [100, 50]):
        ax.set(title=title, xlabel='Actual collection actions (24 resets)', ylabel='Percent', ylim=(0, upper))
        ax.grid(alpha=.2)
    handles = [Line2D([0], [0], color=c, label=str(s)) for s, c in zip(sorted(point_sets), ['#1976d2', '#f18701', '#239a5a'])]
    handles += [Line2D([0], [0], color='black', linestyle='--', label='16 landmarks'), Line2D([0], [0], color='black', label='32 landmarks')]
    fig.legend(handles=handles, loc='lower center', ncol=5, bbox_to_anchor=(.5, -.015))
    fig.suptitle('pRbA3pwrgk9: same 3,840-action budget; independent 2,030-point audit')
    fig.tight_layout(rect=(0, .07, 1, .94))
    fig.savefig(output / 'coverage_comparison.png', dpi=170)
    fig.savefig(output / 'coverage_comparison.pdf')
    plt.close(fig)
    _save(output / 'index.json', index)
    _save(output / 'summary.json', summary)
    _save(output / 'source_inventory.json', {'files_sha256': sources, 'implementation_sha256': _sha(Path(__file__))})
    _save(output / 'seal.json', {'files': {p.name: _sha(p) for p in output.iterdir() if p.is_file()}})
    return output / 'index.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('goal', 'landmarks', 'segments', 'segment-verification', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    print(build(args.goal, args.landmarks, args.segments, args.segment_verification, args.output))
