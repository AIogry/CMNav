"""Directed abstraction audits and goal-independent hierarchy proposals.

These are observed-graph construction diagnostics. A preserved symbolic route
is distinct from successful learned-controller refinement.
"""
from __future__ import annotations

from time import perf_counter
import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.graph_partitions import partition_graph, build_portal_interface


def weighted_distances(n_states, edges, costs=None):
    costs = [1.] * len(edges) if costs is None else costs
    if len(costs) != len(edges) or any(not 0 < c < float("inf") for c in costs):
        raise ValueError("Abstraction needs positive finite transition costs")
    result = np.full((n_states, n_states), np.inf)
    np.fill_diagonal(result, 0.)
    for (source, target), cost in zip(edges, costs):
        result[source, target] = min(result[source, target], cost)
    for node in range(n_states):
        result = np.minimum(result, result[:, node, None] + result[None, node, :])
    return result


def _owners(n_states, groups):
    if sorted(n for g in groups for n in g) != list(range(n_states)) or any(not g for g in groups):
        raise ValueError("Abstraction groups must be a disjoint nonempty cover")
    owners = np.empty(n_states, dtype=int)
    for group, nodes in enumerate(groups):
        owners[nodes] = group
    return owners


def quotient_audit(graph, groups):
    """Check the semantic cost of forgetting each abstract state's entry point."""
    owner = _owners(graph.n_states, groups)
    edges = sorted({(int(owner[s]), int(owner[t])) for s, t in graph.edges if owner[s] != owner[t]})
    truth = np.isfinite(weighted_distances(graph.n_states, graph.edges))
    abstract = np.isfinite(weighted_distances(len(groups), edges))
    lifted = abstract[np.ix_(owner, owner)]
    false = np.argwhere(lifted & ~truth)
    merged = owner[:, None] == owner[None, :]
    return {"states": len(groups), "edges": len(edges), "sizes": list(map(len, groups)),
            "pairs_checked_including_identity": graph.n_states**2,
            "spurious_reachability_pairs": len(false),
            "lost_reachability_pairs": int(np.count_nonzero(truth & ~lifted)),
            "within_group_unreachable_ordered_pairs": int(np.count_nonzero(merged & ~truth)),
            "false_examples": false[:12].tolist(),
            "goal_semantics": "group_equality_does_not_mean_arrival_at_the_requested_fine_state"}


def strongly_connected_groups(graph):
    reach = np.isfinite(weighted_distances(graph.n_states, graph.edges))
    unseen, groups = set(range(graph.n_states)), []
    while unseen:
        source = min(unseen)
        group = [v for v in sorted(unseen) if reach[source, v] and reach[v, source]]
        groups.append(group); unseen.difference_update(group)
    return groups


def replay_context_features(walks, n_states, window):
    """Hellinger features of within-trajectory state co-occurrence, without goals."""
    if window < 1:
        raise ValueError("Replay context window must be positive")
    counts = np.eye(n_states)
    for trajectory in walks["trajectories"]:
        rows = trajectory["transitions"]
        if not rows:
            continue
        nodes = [rows[0][0], *[t for _, _, t in rows]]
        for i, source in enumerate(nodes):
            for target in nodes[max(0, i-window):i+window+1]:
                counts[source, target] += 1
    return np.sqrt(counts / counts.sum(axis=1, keepdims=True))


def connected_feature_groups(graph, features, target_regions, max_nodes=None):
    """Merge adjacent groups by Ward feature loss; no coordinates/goals are read."""
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or features.shape[0] != graph.n_states or not np.isfinite(features).all():
        raise ValueError("Features must have one finite row per observed state")
    if not 1 <= target_regions <= graph.n_states:
        raise ValueError("Invalid requested abstraction size")
    max_nodes = graph.n_states if max_nodes is None else max_nodes
    groups = {i: [i] for i in range(graph.n_states)}
    centers = {i: features[i].copy() for i in groups}
    owner = np.arange(graph.n_states)
    merges = []
    while len(groups) > target_regions:
        pairs = {tuple(sorted((int(owner[s]), int(owner[t])))) for s, t in graph.edges if owner[s] != owner[t]}
        choices = []
        for a, b in sorted(pairs):
            na, nb = len(groups[a]), len(groups[b])
            if na + nb <= max_nodes:
                loss = na*nb/(na+nb) * float(np.sum((centers[a]-centers[b])**2))
                choices.append((loss, a, b))
        if not choices:
            break
        loss, a, b = min(choices)
        na, nb = len(groups[a]), len(groups[b])
        centers[a] = (na*centers[a]+nb*centers[b])/(na+nb)
        owner[groups[b]] = a
        groups[a] = sorted(groups[a]+groups.pop(b)); centers.pop(b)
        merges.append({"left": a, "right": b, "loss": loss, "size": na+nb})
    return {"regions": sorted(groups.values(), key=min), "merges": merges,
            "requested_regions": target_regions, "max_nodes": max_nodes,
            "criterion": "connected_Ward_feature_loss_without_directional_equivalence_constraint"}


def portal_distance_audit(graph, interface):
    """Check all attachment combinations, and audit the actual nearest choice."""
    truth = weighted_distances(graph.n_states, graph.edges, interface.get("input_edge_costs"))
    local = np.asarray(interface["local_distances"], dtype=float)
    local = np.where(local >= 0, local, np.inf)
    ports = interface["port_nodes"]
    macro = weighted_distances(len(ports), interface["edges"], [r["cost"] for r in interface["macros"]])
    lifted = local.copy()
    if ports:
        # Min-plus multiplication: every valid start attachment is retained.
        to_port = np.full((graph.n_states, len(ports)), np.inf)
        for entry in range(len(ports)):
            to_port = np.minimum(to_port, local[:, ports[entry], None] + macro[entry, None, :])
        for exit_port in range(len(ports)):
            lifted = np.minimum(lifted, to_port[:, exit_port, None] + local[ports[exit_port], None, :])
    finite = np.isfinite(truth)
    unreachable_mismatch = int(np.count_nonzero(np.isfinite(lifted) != finite))
    distance_mismatch = int(np.count_nonzero(~np.isclose(lifted[finite], truth[finite])))
    nearest_failures, nearest_count, nearest_longer = [], 0, 0
    port_id = {p: i for i, p in enumerate(ports)}
    owner = interface["owner"]
    outgoing = [[p for p in ports if owner[p] == owner[s] and np.isfinite(local[s,p])] for s in range(graph.n_states)]
    incoming = [[p for p in ports if owner[p] == owner[g] and np.isfinite(local[p,g])] for g in range(graph.n_states)]
    for source, goal in np.argwhere(finite):
        source, goal = int(source), int(goal)
        if source == goal:
            continue
        if owner[source] == owner[goal] and np.isfinite(local[source, goal]):
            distance = local[source, goal]
        else:
            nearest_count += 1
            if not outgoing[source] or not incoming[goal]:
                nearest_failures.append([source,goal]); continue
            a = min(outgoing[source], key=lambda p: (local[source,p],p))
            b = min(incoming[goal], key=lambda p: (local[p,goal],p))
            distance = local[source,a] + macro[port_id[a],port_id[b]] + local[b,goal]
            if not np.isfinite(distance):
                nearest_failures.append([source,goal]); continue
        nearest_longer += int(distance > truth[source,goal]+1e-8)
    return {"pairs_checked_including_identity": graph.n_states**2,
            "all_attachments_reachability_mismatches": unreachable_mismatch,
            "all_attachments_shortest_distance_mismatches": distance_mismatch,
            "nearest_attachment_cross_region_queries": nearest_count,
            "nearest_attachment_unreachable_pairs": len(nearest_failures),
            "nearest_attachment_failures_first12": nearest_failures[:12],
            "nearest_or_same_region_distance_longer_pairs": nearest_longer,
            "scope": "symbolic_structure_with_ideal_refinement;not_CML_success"}


def automatic_portal_hierarchy(graph, candidate_sizes, seed, max_levels=4, minimum_reduction=.15):
    """Choose successive portal reductions by a declared active-readout proxy.

    The proxy max(local action count)+high action count assumes equal latent
    dimensions and one query at each layer. It is not measured navigation cost.
    A flat option is always available; no task success labels are used.
    """
    started = perf_counter()
    levels, original_nodes, cost = [], list(range(graph.n_states)), [1.] * len(graph.edges)
    current = graph
    stop = "max_levels"
    for level in range(max_levels):
        candidates = []
        for size in candidate_sizes:
            partition = partition_graph(current, "spectral_connected", size, seed+level)
            if len(partition["regions"]) < 2:
                continue
            interface = build_portal_interface(current, partition, macro_mode="shortest_segments", edge_costs=cost)
            high_states = len(interface["port_nodes"])
            high_actions = len(interface["edges"])
            largest_local = max(len(r["edges"]) for r in interface["regions"])
            proxy = largest_local + high_actions
            accepted = (2 <= high_states <= (1-minimum_reduction)*current.n_states
                        and 0 < high_actions < len(current.edges) and proxy < len(current.edges))
            candidates.append({"max_nodes": size, "proxy_action_rows": proxy,
                "high_states": high_states, "high_actions": high_actions,
                "largest_local_actions": largest_local, "eligible": accepted,
                "partition": partition, "interface": interface})
        eligible = [c for c in candidates if c["eligible"]]
        brief = [{k:v for k,v in c.items() if k not in {"partition","interface"}} for c in candidates]
        if not eligible:
            stop = "no_candidate_improves_flat_proxy_and_compression"
            return {"levels": levels, "stop": stop, "rejected_final_candidates": brief,
                    "construction_seconds": perf_counter()-started}
        chosen = min(eligible, key=lambda c:(c["proxy_action_rows"],c["high_states"],c["max_nodes"]))
        interface = chosen["interface"]
        audit = portal_distance_audit(current, interface)
        if audit["all_attachments_reachability_mismatches"] or audit["all_attachments_shortest_distance_mismatches"]:
            raise RuntimeError("Automatic hierarchy failed symbolic refinement preservation")
        record = {"level": level, "input_states": current.n_states, "input_actions": len(current.edges),
                  "input_original_node_ids": original_nodes, "flat_proxy_action_rows": len(current.edges),
                  "chosen_max_nodes": chosen["max_nodes"], "proxy_action_rows": chosen["proxy_action_rows"],
                  "candidates": brief, "partition": chosen["partition"], "interface": interface, "audit": audit}
        levels.append(record)
        original_nodes = [original_nodes[p] for p in interface["port_nodes"]]
        cost = [r["cost"] for r in interface["macros"]]
        current = BenchmarkGraph(len(original_nodes), tuple(map(tuple, interface["edges"])), "recursive_portal_graph")
    return {"levels": levels, "stop": stop, "construction_seconds": perf_counter()-started}
