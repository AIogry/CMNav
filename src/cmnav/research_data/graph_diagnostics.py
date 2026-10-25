"""CPU-only, privileged raw-experience graph diagnostics, not GCML supervision.

Run ``python -m cmnav.research_data.graph_diagnostics --help``. Exact observation
node goals deliberately differ from PointNav position-region goals. No simulator
or NavMesh is consulted and no new query is claimed physically replayed.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import heapq
import json
from pathlib import Path
import random
import sys

from cmnav.collection_config import data_path
from .audit import load_run
from .common import (_now, _save, _sha, certified, pose_error, source_state)
from .tasks import experience_graph


PERMISSIONS = {
    "role": "privileged_development_diagnostics_only",
    "default_learning_input": False,
    "training_supervision_authorized": False,
    "privileged_fields": ["raw_node_identity", "true_pose", "identity_certificates",
                          "reachability", "shortest_action_distance", "reference_path"],
    "graph": "Dense raw observation graph; not a learned or compressed GCML graph.",
    "edges": "Recorded directed actions and certified same-pose reset identities only.",
    "excluded_edges": "No proximity/image matching, reverse actions, or NavMesh completion.",
    "goal": "Exact observation node including orientation; not a PointNav goal region.",
    "unreachable": "Unreachable in this memory graph, not physically unreachable in scene.",
    "physical_replay": "Not performed for these queries; graph verification only.",
    "stop": "No STOP is appended or executed; distance counts recorded actions only.",
}


def build_graph(rows, attachments):
    """Preserve every observation, including terminal and isolated observations."""
    nodes, node_ids, certificates = [], {}, []
    for tid in sorted(rows):
        row = rows[tid]
        if len(row["truth"]) != len(row["transitions"]) + 1:
            raise ValueError("T+1 observation alignment mismatch")
        for index, truth in enumerate(row["truth"]):
            node_ids[tid, index] = len(nodes)
            nodes.append({"id": len(nodes), "raw_index": [tid, index],
                          "terminal_observation": index == len(row["transitions"]),
                          "position": truth["position"], "rotation_xyzw": truth["rotation_xyzw"],
                          "raw_rgb": f"trajectories/{tid}/frames/{index:06d}.rgb.png",
                          "raw_depth": f"trajectories/{tid}/frames/{index:06d}.depth.npy"})
    by_pair = {}
    for attachment in attachments:
        a, b = tuple(attachment["source"]), tuple(attachment["destination"])
        if a not in node_ids or b not in node_ids or a[0] == b[0] or b[1] != 0:
            raise ValueError("Invalid reset identity endpoints")
        if not certified(rows[a[0]]["truth"][a[1]], rows[b[0]]["truth"][b[1]]):
            raise ValueError("Uncertified reset identity")
        if (a, b) in by_pair or (b, a) in by_pair:
            raise ValueError("Duplicate reset identity")
        identifier = len(certificates)
        by_pair[a, b] = by_pair[b, a] = identifier
        certificates.append({"id": identifier, "source": list(a), "destination": list(b),
                             "verified_error": pose_error(rows[a[0]]["truth"][a[1]],
                                                          rows[b[0]]["truth"][b[1]]),
                             "position_tolerance_m": 1e-5, "angle_tolerance_degrees": .001,
                             "start_record": f"audit/{b[0]}.start.json",
                             "semantics": "same state identity, not physical movement or reset action"})
    raw_graph = experience_graph(rows, attachments)
    edges = []
    for raw in sorted(node_ids):
        for edge in raw_graph.get(raw, []):
            target = tuple(edge["to"])
            movement = edge["source"] is not None
            record = {"id": len(edges), "from": node_ids[raw], "to": node_ids[target],
                      "cost": int(movement), "kind": "actual_action" if movement else "identity"}
            if movement:
                record.update(action=edge["action"], raw_transition=[edge["source"], edge["index"]])
            else:
                record["certificate_id"] = by_pair[raw, target]
            edges.append(record)
    return {"schema_version": 1, "nodes": nodes, "edges": edges,
            "identity_certificates": certificates}


def adjacency(graph):
    result = {node["id"]: [] for node in graph["nodes"]}
    for edge in graph["edges"]:
        if edge["cost"] not in (0, 1) or edge["to"] not in result:
            raise ValueError("Invalid graph edge")
        result[edge["from"]].append(edge)
    return result


def zero_one_bfs(adj, start):
    """Minimum count of actual actions; strict relaxations tolerate zero cycles."""
    if start not in adj:
        raise ValueError("Unknown start node")
    distances, previous = {start: 0}, {}
    queue = deque([(start, 0)])
    while queue:
        node, queued_cost = queue.popleft()
        if distances[node] != queued_cost:
            continue
        for edge in adj[node]:
            cost, target = queued_cost + edge["cost"], edge["to"]
            if cost < distances.get(target, float("inf")):
                distances[target] = cost
                previous[target] = edge
                (queue.appendleft if edge["cost"] == 0 else queue.append)((target, cost))
    return distances, previous


def dijkstra_distances(graph, start):
    """Independent heap-based oracle; builds adjacency directly from serialized edges."""
    outgoing = {node["id"]: [] for node in graph["nodes"]}
    for edge in graph["edges"]:
        outgoing[edge["from"]].append((edge["to"], edge["cost"]))
    frontier, settled = [(0, start)], {}
    while frontier:
        cost, node = heapq.heappop(frontier)
        if node in settled:
            continue
        settled[node] = cost
        for target, weight in outgoing[node]:
            if target not in settled:
                heapq.heappush(frontier, (cost + weight, target))
    return settled


def reconstruct(previous, start, goal):
    path, seen, node = [], set(), goal
    while node != start:
        if node in seen or node not in previous:
            raise ValueError("Broken or cyclic predecessor witness")
        seen.add(node)
        edge = previous[node]
        path.append(edge["id"])
        node = edge["from"]
    return list(reversed(path))


def validate_witness(graph, query):
    nodes = {node["id"] for node in graph["nodes"]}
    if query["start"] not in nodes or query["goal"] not in nodes:
        raise ValueError("Unknown query endpoint")
    if not query["reachable"]:
        if query["witness_edge_ids"] is not None or query["shortest_action_distance"] is not None:
            raise ValueError("Unreachable query must have null distance and witness")
        return
    edges = {edge["id"]: edge for edge in graph["edges"]}
    node, cost = query["start"], 0
    for identifier in query["witness_edge_ids"]:
        edge = edges.get(identifier)
        if edge is None or edge["from"] != node:
            raise ValueError("Illegal witness edge or discontinuity")
        node, cost = edge["to"], cost + edge["cost"]
    if node != query["goal"] or cost != query["shortest_action_distance"]:
        raise ValueError("Witness endpoint or cost mismatch")


def query_suite(graph, seed=20261025, per_stratum=8, max_candidate_starts=128):
    """Deterministic bounded diagnostic sampling, not a scene task distribution."""
    if per_stratum < 1 or max_candidate_starts < 1:
        raise ValueError("Query limits must be positive")
    rng = random.Random(seed)
    ids = [node["id"] for node in graph["nodes"]]
    rng.shuffle(ids)
    lookup = {node["id"]: node for node in graph["nodes"]}
    edges = {edge["id"]: edge for edge in graph["edges"]}
    adj, cache, queries, used, counts = adjacency(graph), {}, [], set(), Counter()
    strata = ("same_node", "zero_action_identity", "short_1_to_12_actions",
              "long_at_least_80_actions", "cross_trajectory_multi_action_source", "memory_graph_unreachable")

    def search(start):
        if start not in cache:
            cache[start] = zero_one_bfs(adj, start)
        return cache[start]

    def add(start, goal, stratum):
        if (start, goal) in used or counts[stratum] >= per_stratum:
            return
        distances, previous = search(start)
        distance = distances.get(goal)
        path = reconstruct(previous, start, goal) if distance is not None else None
        sources = [edges[e]["raw_transition"][0] for e in (path or []) if edges[e]["cost"]]
        query = {"id": f"query_{len(queries):04d}", "stratum": stratum,
                 "start": start, "goal": goal, "goal_semantics": "exact_observation_node",
                 "start_raw_index": lookup[start]["raw_index"], "goal_raw_index": lookup[goal]["raw_index"],
                 "reachable": distance is not None, "shortest_action_distance": distance,
                 "witness_edge_ids": path, "witness_action_sources": sorted(set(sources)),
                 "witness_source_runs": sum(i == 0 or s != sources[i - 1] for i, s in enumerate(sources)),
                 "identity_edges_in_witness": sum(edges[e]["cost"] == 0 for e in (path or [])),
                 "physical_replay_status": "not_performed_graph_only", "appended_stop_actions": 0}
        validate_witness(graph, query)
        queries.append(query)
        used.add((start, goal))
        counts[stratum] += 1

    for start in ids[:per_stratum]:
        add(start, start, "same_node")
    identity_edges = [edge for edge in graph["edges"] if edge["cost"] == 0]
    rng.shuffle(identity_edges)
    for edge in identity_edges:
        add(edge["from"], edge["to"], "zero_action_identity")
    # Include roots and terminal observations before random interior observations.
    starts = [i for i in ids if lookup[i]["terminal_observation"] or lookup[i]["raw_index"][1] == 0]
    starts += [i for i in ids if i not in set(starts)]
    examined = 0
    for start in starts[:max_candidate_starts]:
        examined += 1
        distances, previous = search(start)
        for goal in ids:
            if (start, goal) in used:
                continue
            distance = distances.get(goal)
            if distance is None:
                add(start, goal, "memory_graph_unreachable")
            elif 1 <= distance <= 12:
                add(start, goal, "short_1_to_12_actions")
            elif distance >= 80:
                add(start, goal, "long_at_least_80_actions")
            if (distance is not None and distance > 0 and lookup[start]["raw_index"][0] != lookup[goal]["raw_index"][0]
                    and counts["cross_trajectory_multi_action_source"] < per_stratum and (start, goal) not in used):
                path = reconstruct(previous, start, goal)
                sources = {edges[e]["raw_transition"][0] for e in path if edges[e]["cost"]}
                if len(sources) >= 2:
                    add(start, goal, "cross_trajectory_multi_action_source")
        if all(counts[s] >= per_stratum for s in strata[2:]):
            break
    # Independent algorithm checks complete distance maps for every query start,
    # which is stronger than checking only the selected start/goal pairs.
    verified_starts = sorted({q["start"] for q in queries})
    for start in verified_starts:
        if dijkstra_distances(graph, start) != search(start)[0]:
            raise ValueError("0-1 BFS and independent Dijkstra disagree")
    return {"schema_version": 1, "seed": seed, "requested_per_stratum": per_stratum,
            "max_candidate_starts": max_candidate_starts, "candidate_starts_examined": examined,
            "stratum_counts": {s: counts[s] for s in strata}, "queries": queries,
            "sampling_scope": "Bounded deterministic diagnostic examples, not representative task sampling; missing strata retained as zero.",
            "cross_trajectory_scope": "Shortest-action witness uses >=2 action sources; not a minimum-source necessity claim.",
            "verification": {"method": "0-1 BFS versus independent heap Dijkstra full distance maps",
                             "query_starts_checked": len(verified_starts), "queries_checked": len(queries),
                             "all_distances_and_witnesses_valid": True}}


def source_inventory(run, rows):
    """Keep direct input hashes plus transitively verified RGB-D manifest entries."""
    files = {str(p.relative_to(run)): {"sha256": _sha(p), "size_bytes": p.stat().st_size}
             for p in sorted((run / "audit").rglob("*")) if p.is_file()}
    files["dataset.json"] = {"sha256": _sha(run / "dataset.json"), "size_bytes": (run / "dataset.json").stat().st_size}
    for tid, row in rows.items():
        directory = row["path"]
        prefix = str(directory.relative_to(run))
        manifest = json.loads((directory / "manifest.json").read_text())
        files[prefix + "/manifest.json"] = {"sha256": _sha(directory / "manifest.json"),
                                             "size_bytes": (directory / "manifest.json").stat().st_size}
        for rel, digest in manifest["files"].items():
            files[prefix + "/" + rel] = digest
    return {"run": str(run), "files": files,
            "validation": "TrajectoryReader verified every raw manifest checksum; reset identities re-certified from truth."}


def seal_output(output):
    _save(output / "seal.json", {"schema_version": 1, "status": "complete",
          "files": {str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob("*.json")) if p.name != "seal.json"}})


def graph_from_run(run, rows, attachments):
    """Canonical graph with raw frame references taken from manifest directories."""
    graph = build_graph(rows, attachments)
    for node in graph["nodes"]:
        tid, index = node["raw_index"]
        prefix = str(rows[tid]["path"].relative_to(run))
        node["raw_rgb"] = f"{prefix}/frames/{index:06d}.rgb.png"
        node["raw_depth"] = f"{prefix}/frames/{index:06d}.depth.npy"
    return graph


def export_run(run, output, seed=20261025, per_stratum=8):
    run, manifest, plan, rows, attachments = load_run(run)
    if _sha(run / "audit/plan.json") != manifest["plan_sha256"]:
        raise ValueError("Changed collection plan")
    output = data_path(Path(plan["config"]["project_root"]), output)
    output.mkdir(parents=True, exist_ok=False)
    graph = graph_from_run(run, rows, attachments)
    queries = query_suite(graph, seed, per_stratum)
    _save(output / "graph.json", graph)
    _save(output / "queries.json", queries)
    _save(output / "source_inventory.json", source_inventory(run, rows))
    _save(output / "manifest.json", {
        "schema_version": 1, "document_type": "privileged_raw_graph_diagnostics", "created_at": _now(),
        "run": str(run), "scene_id": plan["scene_id"], "collection_seed": plan["config"]["seed"],
        "permissions": PERMISSIONS, "source": source_state(Path(plan["config"]["project_root"])),
        "runtime": {"python": sys.version, "simulator_used": False, "gpu_used": False},
        "counts": {"nodes": len(graph["nodes"]), "actual_action_edges": sum(e["cost"] for e in graph["edges"]),
                   "directed_identity_edges": sum(e["cost"] == 0 for e in graph["edges"]),
                   "identity_certificates": len(attachments), "queries": len(queries["queries"]),
                   "reachable_queries": sum(q["reachable"] for q in queries["queries"]),
                   "terminal_observations": sum(n["terminal_observation"] for n in graph["nodes"])},
        "files": {"graph": "graph.json", "queries": "queries.json", "sources": "source_inventory.json"},
        "validation": queries["verification"], "status": "complete_graph_verified_not_physically_replayed"})
    seal_output(output)
    verify_output(output, verify_sources=True)
    return output / "manifest.json"


def verify_output(output, *, verify_sources=False):
    """Check serialization internally; --sources additionally grounds the graph.

    A recomputed seal is not proof that edges came from raw experiences. Source
    verification rebuilds the complete graph from the declared raw collection,
    re-certifies identity joints and compares every node, edge and certificate.
    Neither mode asserts simulator replay or authenticates an external publisher.
    """
    output = Path(output).resolve()
    seal = json.loads((output / "seal.json").read_text())
    actual = {str(p.relative_to(output)) for p in output.rglob("*.json") if p.name != "seal.json"}
    if actual != set(seal["files"]):
        raise ValueError("Sealed file inventory changed")
    for rel, expected in seal["files"].items():
        path = (output / rel).resolve()
        if not path.is_relative_to(output) or _sha(path) != expected:
            raise ValueError("Sealed output changed")
    graph = json.loads((output / "graph.json").read_text())
    queries = json.loads((output / "queries.json").read_text())["queries"]
    cache = {}
    for query in queries:
        validate_witness(graph, query)
        if query["start"] not in cache:
            cache[query["start"]] = dijkstra_distances(graph, query["start"])
        distance = cache[query["start"]].get(query["goal"])
        if distance != query["shortest_action_distance"] or (distance is not None) != query["reachable"]:
            raise ValueError("Incorrect graph reachability or shortest action distance")
    if verify_sources:
        inventory = json.loads((output / "source_inventory.json").read_text())
        root = Path(inventory["run"]).resolve()
        for rel, expected in inventory["files"].items():
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or path.stat().st_size != expected["size_bytes"] or _sha(path) != expected["sha256"]:
                raise ValueError("Source file changed")
        run, manifest, plan, rows, attachments = load_run(root)
        if _sha(run / "audit/plan.json") != manifest["plan_sha256"]:
            raise ValueError("Changed collection plan")
        if inventory["files"] != source_inventory(run, rows)["files"]:
            raise ValueError("Source inventory does not cover the complete source run")
        metadata = json.loads((output / "manifest.json").read_text())
        if (Path(metadata["run"]).resolve() != run or metadata["scene_id"] != plan["scene_id"]
                or metadata["collection_seed"] != plan["config"]["seed"]):
            raise ValueError("Diagnostic manifest source run, scene or seed mismatch")
        if graph != graph_from_run(run, rows, attachments):
            raise ValueError("Serialized graph differs from rebuilt source graph")
    return {"status": "verified", "queries": len(queries), "source_hashes_verified": verify_sources,
            "source_graph_rebuilt_and_matched": verify_sources,
            "verification_scope": "source_grounded_graph_and_query_consistency" if verify_sources
                                  else "serialized_graph_internal_consistency_only",
            "physical_replay_verified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "baselines"):
        command = commands.add_parser(name)
        command.add_argument("input", type=Path, help="raw run directory" if name == "export" else "workplan JSON")
        command.add_argument("output", type=Path, help="fresh output directory under project data/")
        command.add_argument("--seed", type=int, default=20261025)
        command.add_argument("--per-stratum", type=int, default=8)
    verify = commands.add_parser("verify")
    verify.add_argument("output", type=Path)
    verify.add_argument("--sources", action="store_true",
                        help="verify complete raw inventory and rebuild/match the source graph; without this only internal consistency is checked")
    args = parser.parse_args(argv)
    if args.command == "verify":
        print(json.dumps(verify_output(args.output, verify_sources=args.sources)))
    elif args.command == "export":
        print(export_run(args.input, args.output, args.seed, args.per_stratum))
    else:
        workplan = json.loads(args.input.read_text())
        output = data_path(Path(workplan["project_root"]), args.output)
        output.mkdir(parents=True, exist_ok=False)
        entries = []
        for item in workplan["budget_experiment"]["existing_baselines"]:
            if _sha(Path(item["plan"])) != item["plan_sha256"]:
                raise ValueError("Workplan baseline changed")
            destination = output / f'{item["scene_id"]}_{item["seed"]}'
            manifest = export_run(item["run"], destination, args.seed, args.per_stratum)
            metadata = json.loads(manifest.read_text())
            entries.append({"scene_id": item["scene_id"], "seed": item["seed"],
                            "manifest": str(manifest), "seal_sha256": _sha(destination / "seal.json"),
                            "counts": metadata["counts"]})
            print(manifest, flush=True)
        _save(output / "index.json", {"schema_version": 1, "workplan": str(args.input.resolve()),
              "workplan_sha256": _sha(args.input), "permissions": PERMISSIONS,
              "entries": entries, "status": "complete_graph_verified_not_physically_replayed"})
        seal_output(output)


if __name__ == "__main__":
    main()
