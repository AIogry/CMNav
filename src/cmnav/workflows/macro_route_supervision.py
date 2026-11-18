"""Compare replay supervision with explicit weighted shortest-path action labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
from datetime import datetime, timezone

import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.methods.replay_goal_readout import fit_replay_goal_readout
from cmnav.methods.macro_route_supervision import build_route_supervision
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash, tensor_state
from cmnav.runtime.source_snapshot import archive_package_sources
from cmnav.workflows.verified_macro_training import evaluate_macro_methods


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol["schema"] != "cmnav.macro_route_supervision.v1":
        raise ValueError("Unknown route supervision protocol")
    device = torch.device(protocol["device"])
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(protocol["gpu_memory_fraction"],device)
    root = Path(protocol["readout_run"]).resolve()
    readout = json.loads((root/"manifest.json").read_text())
    if readout["status"] != "completed" or readout["device"] != str(device):
        raise ValueError("Expected completed readout experiment on the same GPU")
    readout_protocol = json.loads((root/"protocol.json").read_text())
    parent_path = Path(readout["parent_run"])
    parent = json.loads((parent_path/"manifest.json").read_text())
    parent_protocol = json.loads((parent_path/"protocol.json").read_text())
    if parent["status"] != "completed":
        raise ValueError("Source high-level training has not completed")
    data = json.loads(Path(parent["graph_path"]).read_text())
    graph = BenchmarkGraph(data["n_states"],tuple(map(tuple,data["edges"])),data["family"],data["metadata"])
    distances = shortest_step_distances(graph)
    cohorts = json.loads(Path(parent["tasks_path"]).read_text())["cohorts"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8]
    output = (args.output or Path("outputs/macro_route_supervision")/run_id).resolve()
    output.mkdir(parents=True,exist_ok=False)
    atomic_write_json(output/"protocol.json",protocol)
    archive_package_sources(output/"source")
    start = perf_counter()
    inputs = {str(p):sha256_file(p) for p in [root/"manifest.json", root/"protocol.json",
              root/"summary.json", root/"verification.json",parent_path/"manifest.json",parent_path/"protocol.json"]}
    expected = {**parent["input_hashes"],**parent["output_hashes"]}
    def check(path, digest):
        path = Path(path).resolve()
        if str(path) not in inputs:
            inputs[str(path)] = sha256_file(path)
        if inputs[str(path)] != digest:
            raise ValueError(f"Source hash differs for {path}")
        return path
    def load(path):
        checked = check(path,expected[str(path)])
        return GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(checked),device=device)
    for key in ("graph_path","tasks_path","source_protocol_path"):
        check(parent[key],expected[parent[key]])
    manifest = {"status":"running","started_at":datetime.now(timezone.utc).isoformat(),
                "parent_run":str(parent_path),"readout_run":str(root),"device":str(device),
                "gpu_name":torch.cuda.get_device_name(device),"torch":torch.__version__,
                "blocks":[],"input_hashes":inputs,"scope":"adaptive_graph_supervised_fixed_W_training_comparison"}
    atomic_write_json(output/"manifest.json",manifest)
    print(f"Teacher training: {output}",flush=True)
    try:
        for seed in parent_protocol["seeds"]:
            sources = parent["seeds"][str(seed)]
            int_path = check(sources["pruned_interface_path"],expected[sources["pruned_interface_path"]])
            interface = json.loads(int_path.read_text())
            exp = readout["examples"][str(seed)]
            rows = json.loads(check(exp["file"],exp["sha256"]).read_text())["training"]
            samples = build_route_supervision(interface,rows,split_seed=readout_protocol["split_seed"],
                                              shuffle_seed=protocol["shuffle_seed"])
            sample_path = output/f"seed_{seed}_labels.json"
            atomic_write_json(sample_path,samples)
            base, = [b for b in parent["blocks"] if b["seed"]==seed and b["epoch"]==readout_protocol["base_epoch"]
                     and b["condition"]=="pruned_retrained"]
            global_model = load(sources["global_path"])
            local = [load(p) if p else None for p in sources["local_paths"]]
            for mode, label in [("matched_teacher","matched_rows"),("broad_teacher","broad_rows")]:
                high = load(base["checkpoint_path"])
                directory = output/f"seed_{seed}"/mode
                directory.mkdir(parents=True)
                training = fit_replay_goal_readout(high,samples[label],mode="future_goal",
                    steps=readout_protocol["steps"],batch_size=readout_protocol["batch_size"],
                    learning_rate=readout_protocol["learning_rate"],seed=readout_protocol["optimization_seed"]+seed)
                identity = parameter_hash(high)
                checkpoint = directory/"model.pt"
                torch.save(tensor_state(high),checkpoint)
                methods = evaluate_macro_methods(directory,graph,interface,global_model,local,high,cohorts,
                    distances,readout_protocol["methods"],parent["planning"],parent_protocol["planning_seed"])
                manifest["blocks"].append({"seed":seed,"mode":mode,"training":training,"metadata":samples["metadata"],
                    "sample_file":str(sample_path),"sample_sha256":sha256_file(sample_path),"checkpoint_path":str(checkpoint),
                    "checkpoint_sha256":sha256_file(checkpoint),"parameter_hash":identity,"methods":methods})
                atomic_write_json(output/"manifest.json",manifest)
                print(f"Evaluated {seed}: {mode}",flush=True)
        from cmnav.reporting.macro_route_supervision import verify_teacher_run
        summary = verify_teacher_run(output,manifest,parent,readout)
        atomic_write_json(output/"summary.json",summary)
        if any(sha256_file(Path(p)) != digest for p,digest in inputs.items()):
            raise ValueError("Teacher experiment source changed during training")
        manifest["status"]="completed"
    except BaseException as exc:
        manifest.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(finished_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=perf_counter()-start,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
        atomic_write_json(output/"manifest.json",manifest)
    print(f"Teacher experiment complete: {output}",flush=True)
    return 0
