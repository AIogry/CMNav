"""Explicit-graph reference searches with independently countable expansions."""
from __future__ import annotations

from collections import deque
import heapq


def breadth_first_routes(n_states, edges, source, allowed_nodes=None):
    allowed = set(range(n_states)) if allowed_nodes is None else set(allowed_nodes)
    adjacency = [[] for _ in range(n_states)]
    for action, (u, v) in enumerate(edges):
        if u in allowed and v in allowed:
            adjacency[u].append((v, action))
    parents = {source: None}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v, action in adjacency[u]:
            if v not in parents:
                parents[v] = (u, action)
                queue.append(v)
    routes = {}
    for target in parents:
        path, node = [], target
        while node != source:
            node, action = parents[node]
            path.append(action)
        routes[target] = list(reversed(path))
    return routes


def dijkstra_routes(n_states, edges, costs, source, allowed_nodes=None):
    """All reachable paths, for explicit weighted interface construction."""
    allowed = set(range(n_states)) if allowed_nodes is None else set(allowed_nodes)
    if len(costs) != len(edges) or any(not 0 < cost < float("inf") for cost in costs):
        raise ValueError("Interface costs must be finite and strictly positive")
    adjacency = [[] for _ in range(n_states)]
    for action, ((u, v), cost) in enumerate(zip(edges, costs)):
        if u in allowed and v in allowed:
            adjacency[u].append((v, action, float(cost)))
    queue, distances, parents = [(0., source)], {source: 0.}, {}
    while queue:
        distance, u = heapq.heappop(queue)
        if distance != distances[u]:
            continue
        for v, action, cost in adjacency[u]:
            candidate = distance + cost
            if candidate < distances.get(v, float("inf")):
                distances[v], parents[v] = candidate, (u, action)
                heapq.heappush(queue, (candidate, v))
    routes = {}
    for target in distances:
        path, node = [], target
        while node != source:
            node, action = parents[node]
            path.append(action)
        routes[target] = path[::-1]
    return routes


def dijkstra_route(n_states, edges, costs, start, goal):
    adjacency = [[] for _ in range(n_states)]
    for action, ((source, target), cost) in enumerate(zip(edges, costs)):
        if cost < 0:
            raise ValueError("Dijkstra requires nonnegative costs")
        adjacency[source].append((target, action, float(cost)))
    queue, distances, parents = [(0., start)], {start: 0.}, {}
    expansions = 0
    while queue:
        distance, source = heapq.heappop(queue)
        if distance != distances[source]:
            continue
        expansions += 1
        if source == goal:
            actions, node = [], goal
            while node != start:
                node, action = parents[node]
                actions.append(action)
            return {"actions": actions[::-1], "cost": distance, "expansions": expansions}
        for target, action, cost in adjacency[source]:
            candidate = distance + cost
            if candidate < distances.get(target, float("inf")):
                distances[target], parents[target] = candidate, (source, action)
                heapq.heappush(queue, (candidate, target))
    return {"actions": None, "cost": None, "expansions": expansions}
