"""Join sealed budget, fixed-point and replay results into a consumer catalog.

This produces a new directory; it never merges memories or modifies inputs.
Run only after the batch, independent audits and budget analysis have finished.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def summarize(batch, fixed, graphs, graph_verification, output):
    batch, fixed, graphs, graph_verification, output = [Path(p).resolve() for p in (
        batch, fixed, graphs, graph_verification, output)]
    if output.exists():
        raise FileExistsError(output)
    sources = {}

    def read(path):
        path = Path(path)
        sources[str(path)] = sha(path)
        return json.loads(path.read_text())

    def sealed(folder):
        seal = read(folder / 'seal.json')
        inventory = seal.get('files', seal.get('files_sha256'))
        if not isinstance(inventory, dict) or not inventory:
            raise ValueError('Missing seal inventory')
        for name, expected in inventory.items():
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or sha(path) != expected:
                raise ValueError(f'Invalid seal: {path}')
            sources[str(path)] = expected

    sealed(batch / 'budget_analysis')
    analysis = read(batch / 'budget_analysis/summary.json')
    if analysis['status'] != 'complete':
        raise ValueError('Incomplete budget analysis')
    if not all(p['all_budget_conditions_form_exact_nested_prefixes'] for p in analysis['paired_conditions']):
        raise ValueError('Budget conditions are not identical nested prefixes')
    sessions, curves = [], {}
    fixed_hashes = defaultdict(set)
    for record in analysis['sessions']:
        scene, seed, budget = record['scene_id'], record['seed'], record['trajectories_budget']
        suite = Path(record['tasks']['suite'])
        folder = suite.parent.parent
        audit_dir = fixed / ('runs' if record['is_new'] else 'baseline') / (
            record['id'] if record['is_new'] else f'{scene}_{seed}')
        sealed(audit_dir)
        audit = read(audit_dir / 'quality.json')
        quality = read(folder / 'quality/quality.json')
        manifest = read(Path(record['run']) / 'dataset.json')
        if (audit['run'] != record['run'] or audit['run_sha256'] != sha(Path(record['run']) / 'dataset.json')
                or audit['collection_seed'] != seed or audit['scene_id'] != scene
                or len(audit['trajectories']) != budget or quality['integrity']['status'] != 'passed'
                or quality['run'] != record['run'] or quality['run_sha256'] != audit['run_sha256']
                or audit['status'] != 'complete' or audit['integrity']['status'] != 'passed'
                or not all(t['actions'] == 160 for t in audit['trajectories'])):
            raise ValueError('Audit provenance or completeness mismatch')
        points_path = Path(audit['points_path'])
        if sha(points_path) != audit['points_file_sha256']:
            raise ValueError('Fixed point set changed')
        sources[str(points_path)] = audit['points_file_sha256']
        fixed_hashes[scene].add(audit['points_file_sha256'])
        cov = audit['coverage']
        delivery = folder / 'delivery'
        if record['status'] == 'frozen_development':
            sealed(delivery)
            inventory = read(delivery / 'inventory.json')
            quality_records = [i for i in inventory['files'] if i['root'] == 'quality' and i['path'] == 'quality.json']
            if (len(quality_records) != 1 or quality_records[0]['sha256'] != sha(folder / 'quality/quality.json')
                    or Path(inventory['roots']['quality']).resolve() != folder / 'quality'):
                raise ValueError('Quality report differs from frozen release')
            learning_manifest = str(delivery / 'learning.json')
        else:
            learning_manifest = None
        row = {**record,
               'session_key': f'{scene}_seed{seed}_n{budget}',
               'learning_manifest': learning_manifest, 'task_suite': str(suite),
               'environment_config': manifest['config']['environment_config'] if 'config' in manifest else
                   read(Path(record['run']) / 'audit/plan.json')['config']['environment_config'],
               'fixed_audit': str(audit_dir / 'quality.json'), 'quality': str(folder / 'quality/quality.json'),
               'fixed_coverage': {k: cov[k] for k in ('numerator', 'denominator', 'fraction',
                   'point_heading_bins_observed', 'point_heading_bins_possible', 'point_heading_bins_fraction', 'height_bins')},
               'motion': quality['motion'], 'budget': quality['budget'],
               'observations': quality['integrity']['observations'],
               'certified_reset_joints': len(quality['integrity']['reset_joint_certificates']),
               'byte_identical_reset_joints': sum(j['rgb_and_depth_identical'] for j in quality['integrity']['reset_joint_certificates']),
               'actual_directed_landmark_connections': len(audit['relations']['observed_directed_landmark_connections']),
               'distinct_directed_landmark_pairs': audit['relations']['unique_directed_landmark_pairs'],
               'per_trajectory': [{k: t[k] for k in ('trajectory_id', 'actions', 'actual_path_m',
                   'new_points', 'previously_visited_points', 'repeated_point_fraction',
                   'cumulative_covered_points', 'new_point_heading_bins', 'cumulative_point_heading_bins')}
                   for t in audit['trajectories']]}
        sessions.append(row)
        if budget == 24:
            curves[scene, seed] = (cov['denominator'], audit['trajectories'])
    if any(len(hashes) != 1 for hashes in fixed_hashes.values()):
        raise ValueError('Budgets/seeds do not share one point set per scene')
    grouped = []
    for scene in sorted(fixed_hashes):
        for budget in (6, 12, 24):
            rows = [s for s in sessions if s['scene_id'] == scene and s['trajectories_budget'] == budget]
            if len(rows) != 3:
                raise ValueError('Expected three seeds per condition')
            grouped.append({'scene_id': scene, 'trajectories_budget': budget,
                'seeds': [r['seed'] for r in rows],
                'coverage_by_seed': [r['fixed_coverage']['fraction'] for r in rows],
                'mean_coverage': mean(r['fixed_coverage']['fraction'] for r in rows),
                'mean_heading_coverage': mean(r['fixed_coverage']['point_heading_bins_fraction'] for r in rows),
                'accepted_tasks_by_seed': [r['tasks']['accepted'] for r in rows],
                'candidate_tasks_per_seed': rows[0]['tasks']['candidates'],
                'mean_task_acceptance_fraction': mean(r['tasks']['acceptance_fraction'] for r in rows)})
    new = [s for s in sessions if s['is_new']]
    new_totals = {k: sum(r['budget'][k] for r in new) for k in ('attempted_actions', 'resets', 'raw_bytes')}
    failures = Counter()
    for row in new:
        failures.update(row['budget']['waypoint_failures'])
    new_totals['waypoint_failures_by_reason'] = dict(failures)
    new_totals['waypoint_failures'] = sum(failures.values())
    new_totals.update(trajectories=sum(r['actual_trajectories'] for r in new),
        observations=sum(r['observations'] for r in new),
        forward_actions=sum(r['motion']['forward_denominator'] for r in new),
        forward_collisions=sum(r['motion']['forward_collisions'] for r in new),
        stalled_forward=sum(r['motion']['stalled_forward'] for r in new),
        accepted_mechanism_tasks=sum(r['tasks']['accepted'] for r in new),
        replay_passed=sum(r['tasks']['replay_passed'] for r in new),
        certified_reset_joints=sum(r['certified_reset_joints'] for r in new),
        byte_identical_reset_joints=sum(r['byte_identical_reset_joints'] for r in new))
    graph_index = read(graphs / 'index.json')
    sealed(graph_verification)
    graph_verification_report = read(graph_verification / 'verification.json')
    if (graph_verification_report['status'] != 'passed'
            or Path(graph_verification_report['source_index']).resolve() != graphs / 'index.json'
            or graph_verification_report['source_index_sha256'] != sha(graphs / 'index.json')):
        raise ValueError('Graph verification report is not bound to this graph index')
    for name, expected in graph_verification_report['source_artifact_hashes'].items():
        path = (graphs / name).resolve()
        if not path.is_relative_to(graphs) or sha(path) != expected:
            raise ValueError('Graph artifact differs from source verification')
        sources[str(path)] = expected
    consumer = read(batch / 'consumer_compatibility.json')
    if consumer['status'] != 'passed':
        raise ValueError('Consumer compatibility not confirmed')
    summary = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
        'status': 'complete', 'grouped': grouped, 'new_collection': new_totals,
        'physical_costs': analysis['physical_costs'],
        'nonrepeated_by_budget_prefix_actions': analysis['nonrepeated_by_budget_prefix_actions_all_pairs'],
        'paired_conditions': analysis['paired_conditions'], 'graph_diagnostics': graph_index,
        'graph_source_reverification': graph_verification_report,
        'consumer_compatibility': consumer,
        'collection_timing': read(batch / 'collect_batch.json')['groups'],
        'finish_timing': read(batch / 'finish_batch.json')['groups']}
    summary['implementation_sha256'] = sha(Path(__file__))
    index = {'schema_version': 1, 'status': 'complete', 'sessions': sessions,
        'reference_graph_index': str(graphs / 'index.json'),
        'permissions': 'Learning inputs are RGB-D/actions only. Fixed audits, ground-truth graphs and reference answers are privileged diagnostics.',
        'memory_rule': 'Each task suite is bound to its own session. Do not pool memories and retain mechanism labels.',
        'paired_budget_rule': '6/12/24 contain repeated exact prefixes. Choose one budget per scene/seed; do not treat conditions as independent samples.',
        'scope': 'Development on two existing train scenes, largest NavMesh island only; fixed sample coverage is not area coverage.',
        'training_split': 'unassigned', 'gcml_evaluation_performed': False}
    output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, scene in zip(axes, sorted(fixed_hashes)):
        scene_denominator = None
        for (sid, seed), (den, trajectory) in sorted(curves.items()):
            if sid == scene:
                scene_denominator = den
                ax.plot(range(1, 25), [100 * t['cumulative_covered_points'] / den for t in trajectory], label=str(seed))
        ax.set(title=f'{scene} (fixed n={scene_denominator})', xlabel='Complete trajectories (160 actions each)', xticks=[1, 6, 12, 18, 24], ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.legend(title='Collection seed', fontsize=8)
    axes[0].set_ylabel('Fixed audit points within geodesic 0.5 m (%)')
    fig.suptitle('Budget ladder: paired prefixes, largest island; sampled-point coverage')
    fig.tight_layout()
    fig.savefig(output / 'coverage_curve.png', dpi=170)
    fig.savefig(output / 'coverage_curve.pdf')
    plt.close(fig)
    for name, value in [('index.json', index), ('summary.json', summary), ('sources.json', sources)]:
        (output / name).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    (output / 'seal.json').write_text(json.dumps({'algorithm': 'sha256', 'files': {
        p.name: sha(p) for p in sorted(output.iterdir())}}, indent=2, sort_keys=True) + '\n')
    return output / 'index.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('batch', 'fixed', 'graphs', 'graph-verification', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    print(summarize(args.batch, args.fixed, args.graphs, args.graph_verification, args.output))
