"""Connected graph partitions and directed portal interfaces for local CMLs.

Partition proposals use the undirected projection. Portal edges and witnesses
retain the original directions. Full observed-graph closure is explicit extra
construction work; its witnesses are never a replacement local controller.
"""
from __future__ import annotations

from collections import deque
from time import perf_counter
import numpy as np

from cmnav.planning.graph_routes import breadth_first_routes, dijkstra_routes


def _neighbors(graph):
    neighbors = [set() for _ in range(graph.n_states)]
    for u, v in graph.edges:
        if u != v:
            neighbors[u].add(v)
            neighbors[v].add(u)
    return neighbors


def _components(nodes, neighbors):
    unseen, result = set(nodes), []
    while unseen:
        source = min(unseen)
        unseen.remove(source)
        queue, component = [source], [source]
        for u in queue:
            for v in sorted(neighbors[u] & unseen):
                unseen.remove(v)
                queue.append(v)
                component.append(v)
        result.append(sorted(component))
    return result


def partition_graph(graph, method, max_nodes, seed):
    if type(max_nodes) is not int or max_nodes < 2:
        raise ValueError("max_nodes must be an integer at least two")
    neighbors = _neighbors(graph)
    rng = np.random.default_rng(seed)
    priority = rng.permutation(graph.n_states).tolist()
    order = {node: i for i, node in enumerate(priority)}

    def grow(nodes):
        unseen, result = set(nodes), []
        while unseen:
            start = min(unseen, key=order.get)
            queue, selected = deque([start]), []
            queued = {start}
            while queue and len(selected) < max_nodes:
                node = queue.popleft()
                if node not in unseen:
                    continue
                unseen.remove(node)
                selected.append(node)
                for v in sorted(neighbors[node] & unseen, key=order.get):
                    if v not in queued:
                        queue.append(v)
                        queued.add(v)
            result.append(sorted(selected))
        return result

    def spectral(nodes):
        if len(nodes) <= max_nodes:
            return [sorted(nodes)]
        nodes = sorted(nodes)
        adjacency = np.asarray([[float(v in neighbors[u]) for v in nodes] for u in nodes])
        degree = adjacency.sum(axis=1)
        laplacian = np.diag(degree) - adjacency
        _, vectors = np.linalg.eigh(laplacian)
        vector = vectors[:, 1]
        anchor = int(np.argmax(np.abs(vector)))
        vector *= 1 if vector[anchor] >= 0 else -1
        ranking = sorted(range(len(nodes)), key=lambda i: (float(vector[i]), nodes[i]))
        choices = []
        for split in range(max(1, len(nodes)//4), min(len(nodes), 3*len(nodes)//4 + 1)):
            left_ids, right_ids = ranking[:split], ranking[split:]
            left, right = [nodes[i] for i in left_ids], [nodes[i] for i in right_ids]
            if len(_components(left, neighbors)) != 1 or len(_components(right, neighbors)) != 1:
                continue
            cut = float(adjacency[np.ix_(left_ids, right_ids)].sum())
            score = cut * (1/max(1., degree[left_ids].sum()) + 1/max(1., degree[right_ids].sum()))
            choices.append((score, abs(len(left)-len(right)), tuple(left), tuple(right)))
        if not choices:
            return grow(nodes)
        _, _, left, right = min(choices)
        return spectral(left) + spectral(right)

    started = perf_counter()
    if method == "balanced_bfs":
        regions = grow(range(graph.n_states))
    elif method == "spectral_connected":
        regions = [part for component in _components(range(graph.n_states), neighbors) for part in spectral(component)]
    elif method == "room_reference":
        labels = graph.metadata.get("regions_for_audit_only")
        if labels is None:
            raise ValueError("Room reference explicitly requires supplied room labels")
        regions = [part for label in sorted(set(labels))
                   for part in _components([i for i, x in enumerate(labels) if x == label], neighbors)]
    else:
        raise ValueError("Unknown partition method")
    regions = sorted(regions, key=lambda r: min(r))
    return {"schema": "cmnav.graph_partition.v1", "method": method, "max_nodes": max_nodes,
            "seed": seed, "regions": regions, "construction_seconds": perf_counter()-started,
            "information": "provided_room_labels_reference" if method == "room_reference" else "observed_adjacency_without_goals_or_coordinates"}


def build_portal_interface(graph, partition, *, macro_mode="full", edge_costs=None):
    if macro_mode not in {"full", "shortest_segments"}:
        raise ValueError("Unknown portal macro construction")
    costs = [1.] * len(graph.edges) if edge_costs is None else list(edge_costs)
    if len(costs) != len(graph.edges) or any(not 0 < c < float("inf") for c in costs):
        raise ValueError("Interface edge costs must be finite and strictly positive")
    started = perf_counter()
    groups = partition["regions"]
    flattened = [node for group in groups for node in group]
    if sorted(flattened) != list(range(graph.n_states)) or any(not group for group in groups):
        raise ValueError("Regions must form a nonempty, disjoint cover of all states")
    owner = [-1] * graph.n_states
    for region, nodes in enumerate(groups):
        for node in nodes:
            owner[node] = region
    cross_actions = [a for a, (s, t) in enumerate(graph.edges) if owner[s] != owner[t]]
    ports = sorted({node for a in cross_actions for node in graph.edges[a]})
    port_ids = {node: i for i, node in enumerate(ports)}
    region_records, macro_records = [], []
    local_reach = np.eye(graph.n_states, dtype=bool)
    distances = np.full((graph.n_states, graph.n_states), -1, dtype=np.float64 if edge_costs is not None else np.int64)
    np.fill_diagonal(distances, 0)
    bfs_queries = 0
    for region, nodes in enumerate(groups):
        ids = {node: i for i, node in enumerate(nodes)}
        actions = [a for a, (s, t) in enumerate(graph.edges) if owner[s] == region and owner[t] == region]
        local_edges = [[ids[graph.edges[a][0]], ids[graph.edges[a][1]]] for a in actions]
        boundary = [node for node in ports if owner[node] == region]
        region_records.append({"region": region, "nodes": nodes, "global_actions": actions,
                               "edges": local_edges, "port_nodes": boundary})
        for source in nodes:
            routes = (breadth_first_routes(graph.n_states, graph.edges, source, nodes) if edge_costs is None
                      else dijkstra_routes(graph.n_states, graph.edges, costs, source, nodes))
            bfs_queries += 1
            for target, path in routes.items():
                path_cost = sum(costs[a] for a in path)
                local_reach[source, target], distances[source, target] = True, path_cost
                if source in port_ids and target in port_ids and source != target:
                    # A removed shortest macro decomposes at intermediate portals
                    # into shorter macros. Positive costs make this recursive
                    # decomposition finite, preserving weighted graph distances.
                    if macro_mode == "shortest_segments" and any(
                            graph.edges[a][1] in port_ids for a in path[:-1]):
                        continue
                    macro_records.append({"source": port_ids[source], "target": port_ids[target],
                        "source_node": source, "target_node": target, "region": region, "kind": "local",
                        "cost": path_cost, "witness_actions": path})
    for action in cross_actions:
        source, target = graph.edges[action]
        macro_records.append({"source": port_ids[source], "target": port_ids[target],
            "source_node": source, "target_node": target, "region": None, "kind": "bridge",
            "cost": costs[action], "witness_actions": [action], "bridge_action": action})
    macro_records.sort(key=lambda row: (row["source"], row["target"]))
    for action, row in enumerate(macro_records):
        row["action"] = action
    high_edges = [[row["source"], row["target"]] for row in macro_records]
    stats = {"regions": len(groups), "region_sizes": [len(g) for g in groups],
             "internal_actions": len(graph.edges)-len(cross_actions), "bridge_actions": len(cross_actions),
             "cut_fraction": len(cross_actions)/max(1, len(graph.edges)), "port_states": len(ports),
             "macro_actions": len(high_edges), "local_bfs_queries": bfs_queries if edge_costs is None else 0,
             "local_shortest_path_queries": bfs_queries,
             "local_search_algorithm": "bfs" if edge_costs is None else "dijkstra",
             "construction_seconds": perf_counter()-started}
    return {"schema": "cmnav.portal_interface.v1", "macro_mode": macro_mode,
            "input_edge_costs": costs,
            "n_states": graph.n_states, "owner": owner,
            "regions": region_records, "port_nodes": ports, "edges": high_edges, "macros": macro_records,
            "local_distances": distances.tolist(), "stats": stats,
            "information": {"construction": "complete_observed_graph_directed_local_reachability_and_shortest_witness_costs",
                            "handoff": "global_state_id_to_independent_local_index;no_latent_vector_transfer",
                            "witness_use": "construction_and_audit_only;local_controller_must_generate_its_own_actions",
                            "attachments": "nearest_reachable_port_by_precomputed_within_region_distance_then_id"}}


def audit_portal_interface(graph, interface):
    """Exhaustive representational check, independent of controller success."""
    ports, owner = interface["port_nodes"], interface["owner"]
    high_reach = np.zeros((len(ports), len(ports)), dtype=np.int64)
    for source in range(len(ports)):
        high_reach[source, list(breadth_first_routes(len(ports), interface["edges"], source))] = 1
    local = np.asarray(interface["local_distances"]) >= 0
    lifted = local.copy()
    if ports:
        lifted |= local[:, ports].astype(np.int64) @ high_reach @ local[ports, :].astype(np.int64) > 0
    truth = np.zeros_like(local)
    for source in range(graph.n_states):
        truth[source, list(breadth_first_routes(graph.n_states, graph.edges, source))] = True
    quotient_edges = sorted({(owner[s], owner[t]) for s, t in graph.edges if owner[s] != owner[t]})
    quotient = np.zeros((len(interface["regions"]), len(interface["regions"])), dtype=bool)
    for source in range(len(quotient)):
        quotient[source, list(breadth_first_routes(len(quotient), quotient_edges, source))] = True
    naive = quotient[np.ix_(owner, owner)]
    for record in interface["macros"]:
        node = record["source_node"]
        for action in record["witness_actions"]:
            if graph.edges[action][0] != node:
                raise ValueError("Discontinuous portal witness")
            if record["kind"] == "local" and (owner[node] != record["region"] or owner[graph.edges[action][1]] != record["region"]):
                raise ValueError("Local macro witness leaves its region")
            node = graph.edges[action][1]
        costs = interface.get("input_edge_costs", [1.] * len(graph.edges))
        if node != record["target_node"] or not np.isclose(sum(costs[a] for a in record["witness_actions"]), record["cost"]):
            raise ValueError("Portal witness endpoint/cost mismatch")
    return {"checked_pairs_including_identity": graph.n_states**2,
            "portal_spurious_pairs": int(np.count_nonzero(lifted & ~truth)),
            "portal_lost_pairs": int(np.count_nonzero(truth & ~lifted)),
            "region_only_spurious_pairs": int(np.count_nonzero(naive & ~truth)),
            "regions_internally_strongly_connected": [bool(local[np.ix_(r["nodes"], r["nodes"])].all()) for r in interface["regions"]],
            "scope": "all_directed_portal_pairs_and_all_attachments;does_not_certify_the_learned_controllers"}


def regional_replay(global_walks, interface):
    """Split the same replay at boundaries; never invent cross-reset edges."""
    owner = interface["owner"]
    mappings = [{"nodes": {node: i for i, node in enumerate(r["nodes"])},
                 "actions": {action: i for i, action in enumerate(r["global_actions"])}} for r in interface["regions"]]
    result = [[] for _ in mappings]
    for trajectory in global_walks["trajectories"]:
        active, chunk = None, []
        def flush():
            if chunk:
                result[active].append(list(chunk))
        for source, action, target in trajectory["transitions"]:
            region = owner[source]
            if owner[target] != region:
                flush(); active, chunk = None, []
                continue
            if active != region:
                flush(); active, chunk = region, []
            mapping = mappings[region]
            chunk.append((mapping["nodes"][source], mapping["actions"][action], mapping["nodes"][target]))
        flush()
    return result
