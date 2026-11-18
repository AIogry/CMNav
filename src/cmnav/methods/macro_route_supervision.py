"""Generate directed, cost-sensitive portal-route labels for high-level W training."""
from __future__ import annotations

from collections import Counter
from math import isclose, isfinite
import random

from cmnav.analysis.graph_abstraction import weighted_distances
from cmnav.methods.replay_goal_readout import is_readout_probe_pair
from cmnav.planning.graph_routes import dijkstra_routes


def _example_statistics(rows, outgoing):
    if not rows:
        return {'rows': 0, 'unique_pairs': 0, 'mean_source_out_degree': None,
                'mean_span': None, 'span_histogram': {}}
    return {'rows': len(rows), 'unique_pairs': len({(s,g) for s,_,_,g,_ in rows}),
            'mean_source_out_degree': sum(len(outgoing[s]) for s,*_ in rows) / len(rows),
            'mean_span': sum(row[4] for row in rows) / len(rows),
            'span_histogram': dict(sorted(Counter(row[4] for row in rows).items()))}


def build_route_supervision(interface, replay_train, *, split_seed, shuffle_seed):
    """Create matched and uniformly covered pair curricula on one verified macro graph.

    The matched curriculum keeps replay pair order and multiplicity, retaining each
    demonstrated first action when it is on any minimum-cost route. The broad
    curriculum uses one example for every reachable training pair. Its deterministic
    tie break chooses the smallest action ID. Both losses use only source and final
    goal as query, and the first action as target. Immediate successor and macro
    step span are diagnostic columns. The hashed split withholds labeled pairs,
    not edges of the teacher's observed macro graph.
    """
    n_states = len(interface['port_nodes'])
    edges = [tuple(e) for e in interface['edges']]
    costs = [float(row['cost']) for row in interface['macros']]
    if (not edges or len(costs) != len(edges) or len(set(edges)) != len(edges)
            or any(not isfinite(cost) or cost <= 0 for cost in costs)):
        raise ValueError('Route supervision needs unique edges with finite positive costs')
    outgoing = [[] for _ in range(n_states)]
    for action, (source, target) in enumerate(edges):
        if not 0 <= source < n_states or not 0 <= target < n_states:
            raise ValueError('Portal endpoint outside the interface vocabulary')
        macro = interface['macros'][action]
        if (macro['source'], macro['target'], macro['action']) != (source, target, action):
            raise ValueError('Macro records and edge vocabulary disagree')
        outgoing[source].append(action)

    # Floyd-Warshall gives costs to the goal; separate forward Dijkstra traces
    # provide a witness for measuring the length of the selected route.
    distances = weighted_distances(n_states, edges, costs)
    paths = [dijkstra_routes(n_states, edges, costs, s) for s in range(n_states)]
    choices = {}
    for source in range(n_states):
        for goal in range(n_states):
            optimum = distances[source, goal]
            if source == goal or not isfinite(optimum):
                continue
            optimal = []
            for action in outgoing[source]:
                target = edges[action][1]
                after = distances[target, goal]
                if after < optimum and isclose(costs[action] + after, optimum, rel_tol=1.e-12, abs_tol=1.e-12):
                    optimal.append(action)
            if not optimal:
                raise ValueError('A reachable pair has no legal descending shortest action')
            choices[source, goal] = optimal

    def make_row(source, goal, action):
        successor = edges[action][1]
        tail = paths[successor][goal]
        node = successor
        for next_action in tail:
            if edges[next_action][0] != node:
                raise ValueError('Discontinuous shortest-route witness')
            node = edges[next_action][1]
        cost = costs[action] + sum(costs[a] for a in tail)
        if (edges[action][0] != source or node != goal or not distances[successor, goal] < distances[source, goal]
                or not isclose(cost, distances[source, goal], rel_tol=1.e-12, abs_tol=1.e-12)):
            raise ValueError('Independent route witness failed legal, decreasing or optimal-cost check')
        return [source, action, successor, goal, 1+len(tail)]

    changed = 0
    matched = []
    for source, demonstrated, immediate, goal, _ in replay_train:
        if (not 0 <= demonstrated < len(edges) or edges[demonstrated] != (source, immediate)
                or (source, goal) not in choices or is_readout_probe_pair(source, goal, split_seed)):
            raise ValueError('Invalid replay training pair or first action')
        admissible = choices[source, goal]
        action = demonstrated if demonstrated in admissible else min(admissible)
        changed += int(action != demonstrated)
        matched.append(make_row(source, goal, action))
    broad, probe = [], []
    for (source, goal), admissible in choices.items():
        row = make_row(source, goal, min(admissible))
        if is_readout_probe_pair(source, goal, split_seed):
            probe.append(row)
        else:
            broad.append(row)
    random.Random(shuffle_seed).shuffle(broad)
    metadata = {'split_seed': split_seed, 'shuffle_seed': shuffle_seed,
                'split': 'ordered reachability pairs (s,g), sha256 first 8 bytes big-endian of ASCII seed:s:g, modulo 5 == 0 held out',
                'permission': 'complete verified high-level directed symbolic edge costs used for teacher labels only',
                'columns': ['source', 'first_action', 'actual_immediate', 'goal', 'shortest_witness_macro_steps'],
                'reachable_nonidentity_pairs': len(choices), 'ties_across_reachable_pairs': sum(len(v)>1 for v in choices.values()),
                'macro_states': n_states, 'macro_edges': len(edges), 'mean_graph_out_degree': len(edges)/n_states,
                'matched_labels_changed': changed, 'matched_labels_preserved': len(matched)-changed,
                'matched': _example_statistics(matched, outgoing), 'broad': _example_statistics(broad, outgoing),
                'probe': _example_statistics(probe, outgoing)}
    return {'matched_rows': matched, 'broad_rows': broad, 'probe_rows': probe,
            'probe_optimal_actions': [choices[row[0], row[3]] for row in probe], 'metadata': metadata}
