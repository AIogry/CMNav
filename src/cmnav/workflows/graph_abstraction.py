"""Audit state merging, recursive portal construction and controller-based interfaces."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import torch

from cmnav.analysis.graph_abstraction import (automatic_portal_hierarchy, connected_feature_groups,
    portal_distance_audit, quotient_audit, replay_context_features, strongly_connected_groups, weighted_distances)
from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.evaluation.partitioned_cml import evaluate_partitioned_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.planning.graph_routes import dijkstra_route
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash
from cmnav.runtime.source_snapshot import archive_package_sources


def _local_inverse(model):
    if model is None:
        return None
    q = model.Q.detach().cpu().numpy().astype(float)
    delta = np.stack([q[:,t]-q[:,s] for s,t in model.edges], axis=1)
    return torch.as_tensor(np.linalg.pinv(delta,rcond=1e-10),dtype=model.Q.dtype,device=model.device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--source-run",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.graph_abstraction_protocol.v1":
        raise ValueError("Unsupported abstraction protocol")
    inputs = {}
    def read(path):
        path = Path(path).resolve(); digest = sha256_file(path)
        if str(path) in inputs and inputs[str(path)] != digest:
            raise ValueError("Previously verified input changed")
        inputs[str(path)] = digest
        return json.loads(path.read_text())
    parent, parent_protocol = read(args.source_run/"manifest.json"), read(args.source_run/"protocol.json")
    if parent["status"] != "completed" or len(parent["graphs"]) != 1:
        raise ValueError("Abstraction audit requires one completed graph model bank")
    for block in parent["blocks"]:
        interface_path = Path(block["directory"]).parent/"interface.json"
        if sha256_file(interface_path) != block["interface_sha256"]:
            raise ValueError("A source portal interface changed")
        inputs[str(interface_path.resolve())] = block["interface_sha256"]
        for path,digest in block["model_file_hashes"].items():
            if sha256_file(Path(path)) != digest:
                raise ValueError("A source model checkpoint changed")
            inputs[path] = digest
    for path,digest in parent.get("frozen_input_hashes",{}).items():
        if sha256_file(Path(path)) != digest:
            raise ValueError("Frozen source input changed")
        inputs[path] = digest
    graph_dir = Path(parent["graphs"][0]["directory"])
    if (sha256_file(graph_dir/"graph.json") != parent["graphs"][0]["graph_sha256"]
            or sha256_file(graph_dir/"tasks.json") != parent["graphs"][0]["tasks_sha256"]):
        raise ValueError("Source graph or cohort changed")
    data = read(graph_dir/"graph.json")
    graph = BenchmarkGraph(data["n_states"],tuple(map(tuple,data["edges"])),data["family"],data["metadata"])
    tasks = read(graph_dir/"tasks.json")["tasks"]
    walks = read(graph_dir/f"seed_{parent_protocol['seeds'][0]}"/"walks.json")
    output = args.output or Path("outputs/graph_abstraction")/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    atomic_write_json(output/"protocol.json",protocol)
    archive_package_sources(output/"source")
    device = torch.device(protocol["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA unavailable")
        torch.cuda.set_per_process_memory_fraction(protocol.get("gpu_memory_fraction",.15),device)
    def load(path):
        path = Path(path).resolve(); digest = sha256_file(path)
        if str(path) in inputs and inputs[str(path)] != digest:
            raise ValueError("Previously verified model changed")
        inputs[str(path)] = digest
        return GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(path),device=device)
    manifest = {"status":"running","source_run":str(args.source_run.resolve()),
        "scope":"one_known_observed_graph;structural_abstraction_and_fixed_controller_probes",
        "device":str(device),"torch":torch.__version__,"numpy":np.__version__,
        "started_at":datetime.now(timezone.utc).isoformat(),"input_hashes":inputs}
    atomic_write_json(output/"manifest.json",manifest)
    print(f"Graph abstraction audit: {output.resolve()}",flush=True)
    started = perf_counter()
    try:
        fine_reference = []
        for start,goal in tasks:
            route = dijkstra_route(graph.n_states,graph.edges,[1.]*len(graph.edges),start,goal)
            checked = audit_graph_actions(route["actions"] or [],start,goal,graph.edges,[1.]*len(graph.edges))
            if not checked["continuous_valid"] or not checked["graph_arrived"]:
                raise RuntimeError("A supposedly supported query lacks a fine graph route")
            fine_reference.append({"start":start,"goal":goal,"route":route,"audit":checked})
        atomic_write_json(output/"fine_graph_reference.json",fine_reference)
        structures, groups, merge_rows = [], {}, []
        for spec in parent_protocol["partitions"]:
            name = spec["name"]
            interface = read(graph_dir/name/"interface.json")
            partition = read(graph_dir/name/"partition.json")
            result = portal_distance_audit(graph,interface)
            if result["all_attachments_reachability_mismatches"] or result["all_attachments_shortest_distance_mismatches"]:
                raise RuntimeError("Parent portal structure does not preserve exact distances")
            structures.append({"partition":name,"stats":interface["stats"],"audit":result})
            groups[name] = partition["regions"]
            merge_rows.append({"name":name,"seed":None,"features":"observed_topology",
                               **quotient_audit(graph,partition["regions"])})
        scc = strongly_connected_groups(graph)
        groups["strongly_connected"] = scc
        merge_rows.append({"name":"strongly_connected","seed":None,"features":"directed_mutual_reachability",
                           **quotient_audit(graph,scc)})
        if merge_rows[-1]["spurious_reachability_pairs"]:
            raise RuntimeError("SCC quotient should preserve reachability")
        features = replay_context_features(walks,graph.n_states,protocol["context_window"])
        merge = connected_feature_groups(graph,features,protocol["target_regions"],protocol["max_merged_nodes"])
        groups["replay_context"] = merge["regions"]
        merge_rows.append({"name":"replay_context","seed":None,"features":"within_saved_trajectory_cooccurrence",
                           **quotient_audit(graph,merge["regions"])})
        atomic_write_json(output/"replay_context_merges.json",merge)
        for seed in parent_protocol["seeds"]:
            model = load(graph_dir/f"seed_{seed}"/"global_model.pt")
            initial = GenerativeCognitiveMapLearner(graph.n_states,graph.edges,dimension=model.dimension,seed=seed)
            for name,m in (("initial_Q",initial),("trained_Q",model)):
                features = m.Q.detach().cpu().numpy().T.astype(float)
                features /= np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
                merge = connected_feature_groups(graph,features,protocol["target_regions"],protocol["max_merged_nodes"])
                identity = f"{name}_{seed}"
                groups[identity] = merge["regions"]
                merge_rows.append({"name":identity,"seed":seed,"features":"unit_normalized_CML_state_vector",
                                   **quotient_audit(graph,merge["regions"])})
                atomic_write_json(output/(identity+"_merges.json"),merge)
            print(json.dumps({"stage":"feature_merging","seed":seed}),flush=True)
        hierarchy = automatic_portal_hierarchy(graph,protocol["hierarchy_candidate_sizes"],
            protocol["hierarchy_seed"],protocol["max_levels"],protocol["minimum_state_reduction"])
        atomic_write_json(output/"automatic_hierarchy.json",hierarchy)
        atomic_write_json(output/"abstraction_groups.json",groups)
        atomic_write_json(output/"structural_audits.json",{"portals":structures,"merges":merge_rows})
        probes, repairs = [], []
        for name in protocol["probe_partitions"]:
            interface = read(graph_dir/name/"interface.json")
            trap_pairs = next(s for s in structures if s["partition"]==name)["audit"]["nearest_attachment_failures_first12"]
            for seed in parent_protocol["seeds"]:
                bank = graph_dir/name/f"seed_{seed}"
                global_model = load(graph_dir/f"seed_{seed}"/"global_model.pt")
                local = [load(bank/f"region_{r:03d}.pt") if row["edges"] else None for r,row in enumerate(interface["regions"])]
                raw = [m.W.clone() if m else None for m in local]
                exact = list(map(_local_inverse,local))
                for condition in protocol["probe_conditions"]:
                    for m,w in zip(local,raw if condition["parameters"]=="raw" else exact):
                        if m is not None: m.W = w
                    identities = [parameter_hash(m) if m else None for m in local]
                    settings = {**parent_protocol["planning"],"reference":condition["reference"],
                        "max_graph_steps":parent_protocol["execution_steps_per_state"]*graph.n_states,
                        "max_model_decisions":parent_protocol["decisions_per_state"]*graph.n_states}
                    prefix = f"{name}_{seed}_{condition['name']}"
                    accepted, counts, statuses = [], Counter(), Counter()
                    with gzip.open(output/(prefix+"_macro_probes.jsonl.gz"),"xt",encoding="utf-8") as stream:
                        for macro in interface["macros"]:
                            if macro["kind"]=="bridge":
                                accepted.append(copy.deepcopy(macro)); continue
                            record = evaluate_partitioned_task(graph,interface,global_model,local,None,
                                start=macro["source_node"],goal=macro["target_node"],controller="regional",
                                high_method="dijkstra",config=settings,seed=protocol["probe_seed"])
                            checked = audit_graph_actions(record["actions"],record["start"],record["goal"],graph.edges,[1.]*len(graph.edges))
                            if checked != record["audit"] or not checked["continuous_valid"]:
                                raise RuntimeError("Controller macro probe has an invalid actual route")
                            stream.write(json.dumps({"macro_action":macro["action"],"record":record})+"\n")
                            counts.update(record["counts"]);counts["attempted"]+=1;counts["arrived"]+=int(record["success"])
                            statuses[record["status"]]+=1
                            if record["success"]:
                                accepted.append({**copy.deepcopy(macro),"cost":record["graph_steps"],
                                    "witness_actions":record["actions"],"witness_origin":"observed_model_rollout"})
                    verified = copy.deepcopy(interface)
                    for action,row in enumerate(accepted): row["action"] = action
                    verified["macros"],verified["edges"] = accepted,[[r["source"],r["target"]] for r in accepted]
                    verified["stats"] = {**verified["stats"],"macro_actions":len(accepted)}
                    verified["formation"] = "successful_deterministic_regional_CML_probes_plus_observed_bridges"
                    atomic_write_json(output/(prefix+"_verified_interface.json"),verified)
                    accepted_by_pair = {(r["source"],r["target"]):r for r in accepted}
                    pruned = copy.deepcopy(interface)
                    pruned["macros"] = [copy.deepcopy(r) for r in interface["macros"]
                                        if (r["source"],r["target"]) in accepted_by_pair]
                    for action,row in enumerate(pruned["macros"]): row["action"] = action
                    pruned["edges"] = [[r["source"],r["target"]] for r in pruned["macros"]]
                    pruned["stats"]["macro_actions"] = len(pruned["edges"])
                    costs_only = copy.deepcopy(interface)
                    for row in costs_only["macros"]:
                        measured = accepted_by_pair.get((row["source"],row["target"]))
                        if measured is not None:
                            row["cost"],row["witness_actions"] = measured["cost"],measured["witness_actions"]
                    atomic_write_json(output/(prefix+"_pruned_symbolic_interface.json"),pruned)
                    atomic_write_json(output/(prefix+"_measured_costs_interface.json"),costs_only)
                    before = np.isfinite(weighted_distances(len(interface["port_nodes"]),interface["edges"]))
                    after = np.isfinite(weighted_distances(len(verified["port_nodes"]),verified["edges"]))
                    successes = Counter()
                    controls = {"graph_interface":interface,"measured_costs_only":costs_only,
                                "pruned_symbolic_costs":pruned,"controller_verified_interface":verified}
                    requested = protocol.get("interface_controls",["graph_interface","controller_verified_interface"])
                    if len(set(requested))!=len(requested) or set(requested)-set(controls):
                        raise ValueError("Unknown or repeated empirical interface control")
                    with gzip.open(output/(prefix+"_task_controls.jsonl.gz"),"xt",encoding="utf-8") as stream:
                        for mode in requested:
                            active = controls[mode]
                            for start,goal in tasks:
                                record = evaluate_partitioned_task(graph,active,global_model,local,None,start=start,goal=goal,
                                    controller="regional",high_method="dijkstra",config=settings,seed=protocol["probe_seed"])
                                stream.write(json.dumps({"mode":mode,"record":record})+"\n")
                                successes[mode]+=int(record["success"])
                    probes.append({"partition":name,"seed":seed,"condition":condition,"probe_counts":dict(counts),
                        "probe_statuses":dict(statuses),"retained_macro_actions":len(accepted),
                        "lost_reachable_portal_pairs":int(np.count_nonzero(before & ~after)),
                        "tasks":len(tasks),"dijkstra_successes":dict(successes)})
                    if trap_pairs:
                        successes = Counter()
                        with gzip.open(output/(prefix+"_attachment_traps.jsonl.gz"),"xt",encoding="utf-8") as stream:
                            for mode in ("nearest","reachable_nearest"):
                                for start,goal in trap_pairs:
                                    record = evaluate_partitioned_task(graph,interface,global_model,local,None,start=start,goal=goal,
                                        controller="regional",high_method="dijkstra",config={**settings,"attachment_mode":mode},seed=protocol["probe_seed"])
                                    stream.write(json.dumps({"mode":mode,"record":record})+"\n")
                                    successes[mode]+=int(record["success"])
                        repairs.append({"partition":name,"seed":seed,"condition":condition["name"],
                            "adaptive_diagnostic_pairs":trap_pairs,"successes":dict(successes)})
                    if identities != [parameter_hash(m) if m else None for m in local]:
                        raise RuntimeError("Probe execution changed the fixed local model")
                    print(json.dumps({"stage":"controller_probes","partition":name,"seed":seed,
                                      "condition":condition["name"],"macros":dict(counts),"tasks":probes[-1]["dijkstra_successes"]}),flush=True)
        summary = {"source_run":str(args.source_run.resolve()),"graph":graph.to_dict(),"structures":structures,
            "fine_dijkstra":{"successes":len(fine_reference),"tasks":len(tasks),
                "total_steps":sum(len(r["route"]["actions"]) for r in fine_reference),
                "total_expansions":sum(r["route"]["expansions"] for r in fine_reference)},
            "merge_audits":merge_rows,"hierarchy":{k:v for k,v in hierarchy.items() if k!="levels"},
            "levels":[{k:v for k,v in row.items() if k not in {"interface","partition","input_original_node_ids"}} for row in hierarchy["levels"]],
            "controller_probes":probes,"attachment_repair_probes":repairs,
            "protocol_note":"Frozen replay records are identical. Model seeds also change epoch batch shuffling; they do not change initialization alone.",
            "hierarchy_scope":"multiple_symbolic_levels_constructed_and_audited;recursive_CML_or_GCML_execution_not_tested"}
        atomic_write_json(output/"summary.json",summary)
        from cmnav.reporting.graph_abstraction import write_report, verify_controller_records
        verification = verify_controller_records(output,summary,parent_protocol)
        atomic_write_json(output/"verification.json",verification)
        write_report(output,summary,groups,hierarchy)
        if any(sha256_file(Path(p))!=digest for p,digest in inputs.items()):
            raise RuntimeError("An abstraction source input changed")
        manifest.update(status="completed",elapsed_seconds=perf_counter()-started,finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output/"manifest.json",manifest)
    except BaseException as exc:
        manifest.update(status="failed",error=f"{type(exc).__name__}: {exc}",elapsed_seconds=perf_counter()-started)
        atomic_write_json(output/"manifest.json",manifest)
        raise
    print(f"Graph abstraction complete: {output.resolve()}",flush=True)
    return 0
