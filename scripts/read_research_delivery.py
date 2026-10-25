"""Minimal consumer using the trajectory reader API in either checkout.

The pipeline moved its reader to cmnav.data.trajectories; the data branch
still provides cmnav.trajectories. Fall back only when the new module itself
is absent, so missing reader dependencies are never hidden. The stored
trajectory schema is unchanged. No research audit module, simulator state,
waypoint identity, or task witness is loaded.
"""
import argparse
import hashlib
import json
from pathlib import Path

try:
    from cmnav.data.trajectories import TrajectoryReader
except ModuleNotFoundError as exc:
    if exc.name not in {"cmnav.data", "cmnav.data.trajectories"}:
        raise
    from cmnav.trajectories import TrajectoryReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--trajectory", type=int, default=0)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest["trajectory_schema_version"] != 1 or manifest["observation_fields"] != ["rgb", "depth"]:
        raise ValueError("Unsupported learning contract")
    entry = manifest["trajectories"][args.trajectory]
    directory = Path(entry["path"])
    if hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest() != entry["manifest_sha256"]:
        raise ValueError("Trajectory manifest changed")
    reader = TrajectoryReader(directory)
    sample = next(reader.transitions())
    window = next(reader.windows(length=8, stride=8))
    print(json.dumps({"version": manifest["dataset_version"], "trajectory": entry["trajectory_id"],
                      "actions": len(reader), "observations": reader.summary["observation_count"],
                      "rgb_shape": list(sample["obs"]["rgb"].shape),
                      "depth_dtype": str(sample["obs"]["depth"].dtype), "first_action": sample["action"],
                      "window_source_indices": [item["index"] for item in window],
                      "observation_fields": sorted(sample["obs"])}))


if __name__ == "__main__":
    main()
