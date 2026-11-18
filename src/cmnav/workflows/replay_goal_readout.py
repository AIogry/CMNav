"""Train a high-level goal-conditioned action readout from achieved macro goals."""
from __future__ import annotations

import argparse
import json
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.methods.replay_goal_readout import make_goal_examples, fit_replay_goal_readout, readout_probe
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, tensor_state, parameter_hash
from cmnav.runtime.source_snapshot import archive_package_sources


def _now():
    return datetime.now(timezone.utc).isoformat()


def _record_inputs(paths, fingerprints):
    for item in paths:
        if item is not None:
            path = Path(item).resolve()
            fingerprint = sha256_file(path)
            if str(path) in fingerprints and fingerprints[str(path)] != fingerprint:
                raise ValueError(f"Source changed during training: {path}")
            fingerprints[str(path)] = fingerprint


def _load(path, device):
    return GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(Path(path)), device=device)


def _run(output, protocol, manifest):
    from cmnav.workflows.verified_macro_training import evaluate_macro_methods
    from cmnav.reporting.replay_goal_readout import verify_and_summarize
    source = Path(protocol["parent_run"])
    listed = manifest["input_hashes"]
    _record_inputs([source/"manifest.json", source/"protocol.json"], listed)
    parent = json.loads((source/"manifest.json").read_text())
    if parent["status"] != "completed":
        raise ValueError("Readout training needs a completed source run")
    config = json.loads((source/"protocol.json").read_text())
    _record_inputs([parent[k] for k in ("graph_path","tasks_path","source_protocol_path")], listed)
    low_protocol = json.loads(Path(parent["source_protocol_path"]).read_text())
    data = json.loads(Path(parent["graph_path"]).read_text())
    graph = BenchmarkGraph(data["n_states"], tuple(map(tuple,data["edges"])), data["family"], data["metadata"])
    distances = shortest_step_distances(graph)
    cohorts = json.loads(Path(parent["tasks_path"]).read_text())["cohorts"]
    settings = {**low_protocol["planning"], "reference":"current",
                "max_graph_steps": low_protocol["execution_steps_per_state"]*graph.n_states,
                "max_model_decisions": low_protocol["decisions_per_state"]*graph.n_states}
    device = torch.device(protocol["device"])
    for seed in config["seeds"]:
        sources = parent["seeds"][str(seed)]
        block, = [row for row in parent["blocks"] if row["seed"] == seed
                  and row["epoch"] == protocol["base_epoch"] and row["condition"] == "pruned_retrained"]
        _record_inputs([sources[k] for k in ("pruned_interface_path","pruned_replay_path","global_path")] +
                       sources["local_paths"] + [block["checkpoint_path"]], listed)
        if sha256_file(Path(block["checkpoint_path"])) != parent["output_hashes"][block["checkpoint_path"]]:
            raise ValueError("Source high model differs from its published checkpoint")
        interface = json.loads(Path(sources["pruned_interface_path"]).read_text())
        replay = json.loads(Path(sources["pruned_replay_path"]).read_text())
        global_model = _load(sources["global_path"], device)
        local = [_load(p, device) if p else None for p in sources["local_paths"]]
        train, probe = make_goal_examples(replay["trajectories"], interface["edges"], protocol["horizon"],
                                          protocol["split_seed"])
        seed_dir = output/f"seed_{seed}"
        seed_dir.mkdir()
        examples_path = seed_dir/"goal_examples.json"
        atomic_write_json(examples_path, {"columns":["source","first_action","immediate","achieved","steps"],
                                          "training":train,"readout_probe":probe})
        manifest["examples"][str(seed)] = {"file":str(examples_path.resolve()),"sha256":sha256_file(examples_path),
            "training_examples":len(train),"probe_examples":len(probe), "split_seed":protocol["split_seed"],
            "unique_train_future_pairs":len({(r[0],r[3]) for r in train})}
        for mode in ("unchanged_300","one_step","future_goal"):
            model = _load(block["checkpoint_path"],device)
            directory = seed_dir/mode
            directory.mkdir()
            start = perf_counter()
            training = {"steps":0,"training_examples_drawn":0}
            if mode != "unchanged_300":
                training = fit_replay_goal_readout(model,train,mode=mode,steps=protocol["steps"],
                    batch_size=protocol["batch_size"],learning_rate=protocol["learning_rate"],
                    seed=protocol["optimization_seed"]+seed)
            torch.cuda.synchronize(device)
            training["seconds"] = perf_counter()-start
            metric = readout_probe(model,probe)
            checkpoint = directory/"model.pt"
            identity = parameter_hash(model)
            torch.save(tensor_state(model),checkpoint)
            results = evaluate_macro_methods(directory,graph,interface,global_model,local,model,
                cohorts,distances,protocol["methods"],settings,config["planning_seed"])
            if identity != parameter_hash(model):
                raise RuntimeError("Evaluation changed the trained model")
            manifest["blocks"].append({"seed":seed,"mode":mode,"checkpoint_path":str(checkpoint.resolve()),
                "checkpoint_sha256":sha256_file(checkpoint),"parameter_hash":identity,"training":training,
                "probe":metric,"methods":results})
            atomic_write_json(output/"manifest.json",manifest)
            print(f"Evaluated seed {seed} / {mode}, probe {metric['replay_first_action_matches']}/{metric['replay_examples']}",flush=True)
    summary = verify_and_summarize(output,manifest,parent)
    atomic_write_json(output/"summary.json",summary)
    expected_hashes = {**parent["input_hashes"], **parent["output_hashes"]}
    for key, expected in expected_hashes.items():
        if key in listed and listed[key] != expected:
            raise ValueError(f"Input differs from the original training run: {key}")
    _record_inputs(list(listed), listed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol["schema"]!="cmnav.replay_goal_readout.v1":
        raise ValueError("Unknown replay readout protocol")
    device = torch.device(protocol["device"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The replay readout GPU protocol requires its declared CUDA device")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(protocol["gpu_memory_fraction"],device)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    output = (args.output or Path("outputs/replay_goal_readout") / run_id).resolve()
    output.mkdir(parents=True,exist_ok=False)
    atomic_write_json(output/"protocol.json",protocol)
    archive_package_sources(output/"source")
    manifest = {"status":"running","parent_run":str(Path(protocol["parent_run"]).resolve()),"device":str(device),
                "gpu_name":torch.cuda.get_device_name(device),"torch":torch.__version__,"started_at":_now(),
                "blocks":[],"examples":{},"input_hashes":{}}
    atomic_write_json(output/"manifest.json",manifest)
    print(f"Readout training: {output}", flush=True)
    started = perf_counter()
    try:
        _run(output,protocol,manifest)
        manifest["status"]="completed"
    except BaseException as exc:
        manifest.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest.update(finished_at=_now(),elapsed_seconds=perf_counter()-started,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device))
        atomic_write_json(output/"manifest.json",manifest)
    print(f"Readout training complete: {output}",flush=True)
    return 0
