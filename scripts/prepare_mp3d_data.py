#!/usr/bin/env python3
"""Prepare the MP3D example scene, or install a train scene from a local Habitat ZIP.

Extracted assets and provenance stay inside CMNav/data. Obtain the optional
full Habitat ZIP independently through the official MP3D access process.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
CACHE = DATA_ROOT / "downloads/matterport"
CHUNK_SIZE = 1024 * 1024


def archive_specs(sources: dict, scene: str) -> tuple[dict, dict]:
    scene_spec = {
        "name": sources["example_scene"]["name"],
        "url": sources["example_scene"]["url"],
        "bytes": sources["example_scene"]["bytes"],
        "destination": "scene_datasets/mp3d",
        "members": (
            f"{scene}/{scene}.glb",
            f"{scene}/{scene}.navmesh",
            f"{scene}/{scene}.house",
            f"{scene}/{scene}_semantic.ply",
            "mp3d.scene_dataset_config.json",
            "MP_TOS.pdf",
        ),
    }
    episodes_spec = {
        **sources["pointnav_v1"],
        "destination": "datasets/pointnav/mp3d/v1",
        "members": (
            "train/train.json.gz",
            f"train/content/{scene}.json.gz",
        ),
    }
    return scene_spec, episodes_spec


def project_path(path: Path) -> Path:
    """Prevent pre-existing symlinks from redirecting data outside CMNav."""
    path.resolve().relative_to(ROOT)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec: dict) -> tuple[Path, str]:
    destination = project_path(CACHE / spec["name"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = project_path(destination.with_suffix(destination.suffix + ".part"))
        # Exclusive creation also avoids clobbering another active download.
        with temporary.open("xb") as stream:
            try:
                print(f"Downloading {spec['name']} ({spec['bytes']:,} bytes)", flush=True)
                request = urllib.request.Request(spec["url"], headers={"User-Agent": "CMNav/0.1"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 200:
                        raise ValueError(f"Expected HTTP 200 for {spec['name']}, got {response.status}")
                    length = response.headers.get("Content-Length")
                    if length is not None and int(length) != spec["bytes"]:
                        raise ValueError(f"Remote archive size changed: {spec['name']}")
                    received, last_progress = 0, time.monotonic()
                    for chunk in iter(lambda: response.read(CHUNK_SIZE), b""):
                        received += len(chunk)
                        if received > spec["bytes"]:
                            raise ValueError(f"Archive exceeds expected size: {spec['name']}")
                        stream.write(chunk)
                        if time.monotonic() - last_progress >= 5:
                            print(f"  {received:,}/{spec['bytes']:,} bytes", flush=True)
                            last_progress = time.monotonic()
                    if received != spec["bytes"]:
                        raise ValueError(f"Incomplete download: {received:,}/{spec['bytes']:,} bytes")
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        temporary.replace(destination)
    if destination.stat().st_size != spec["bytes"]:
        raise ValueError(f"Cached archive has an unexpected size: {destination}; move it aside and retry")
    print(f"Checking SHA-256: {destination.name}", flush=True)
    return destination, sha256(destination)


def extract_member(
    archive: zipfile.ZipFile, member: str, destination: Path, *, relative_name: str | None = None,
) -> dict:
    if archive.namelist().count(member) != 1:
        raise ValueError(f"Archive must contain exactly one {member}")
    info = archive.getinfo(member)
    if info.is_dir():
        raise ValueError(f"Expected a file: {member}")
    target = project_path(destination / (relative_name if relative_name is not None else member))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = project_path(target.with_suffix(target.suffix + ".part"))
    digest, count = hashlib.sha256(), 0
    # Read every selected member to EOF so ZipFile checks its CRC, including
    # when an identical extracted target already exists.
    with temporary.open("xb") as output:
        try:
            with archive.open(info) as source:
                for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    count += len(chunk)
            if count != info.file_size:
                raise ValueError(f"Extracted size mismatch: {member}")
            checksum = digest.hexdigest()
            if target.exists() and sha256(target) != checksum:
                raise ValueError(f"Refusing to replace a different existing asset: {target}")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if target.exists():
        temporary.unlink()
    else:
        temporary.replace(target)
    print(f"Ready: {target.relative_to(DATA_ROOT)}", flush=True)
    return {
        "archive_member": member,
        "path": str(target.relative_to(DATA_ROOT)),
        "bytes": count,
        "sha256": checksum,
        "zip_crc32": f"{info.CRC:08x}",
    }


def prepare_public_archive(spec: dict) -> dict:
    cached, checksum = download(spec)
    destination = project_path(DATA_ROOT / spec["destination"])
    with zipfile.ZipFile(cached) as archive:
        members = [extract_member(archive, member, destination) for member in spec["members"]]
    return {
        "url": spec["url"],
        "path": str(cached.relative_to(DATA_ROOT)),
        "bytes": spec["bytes"],
        "sha256": checksum,
        "members": members,
    }


def install_habitat_scene(archive_path: Path, scene: str, episodes_spec: dict) -> list[dict]:
    destination = project_path(DATA_ROOT / "scene_datasets/mp3d")
    scene_config = project_path(destination / "mp3d.scene_dataset_config.json")
    if not scene_config.is_file():
        raise ValueError("Prepare the example scene first to install mp3d.scene_dataset_config.json")

    archive_path = archive_path.expanduser().resolve()
    with zipfile.ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        required = [f"mp3d/{scene}/{scene}{suffix}" for suffix in (".glb", ".navmesh")]
        missing = [member for member in required if member not in members]
        if missing:
            raise ValueError(f"Habitat ZIP is missing required scene files: {', '.join(missing)}")
        optional = [f"mp3d/{scene}/{scene}{suffix}" for suffix in (".house", "_semantic.ply")]
        selected = required + [member for member in optional if member in members]
        episodes = prepare_public_archive(episodes_spec)
        assets = [extract_member(archive, member, destination, relative_name=member[len("mp3d/"):])
                  for member in selected]
    return [{"path": str(archive_path), "bytes": archive_path.stat().st_size, "members": assets}, episodes]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", help="MP3D PointNav train scene ID to install from a local Habitat ZIP")
    parser.add_argument("--habitat-archive", type=Path, help="Local authorized mp3d_habitat.zip")
    args = parser.parse_args()
    if (args.scene is None) != (args.habitat_archive is None):
        parser.error("--scene and --habitat-archive must be supplied together")
    if args.scene is not None and not re.fullmatch(r"[A-Za-z0-9]{11}", args.scene):
        parser.error("--scene must be an 11-character alphanumeric MP3D ID")

    project_path(DATA_ROOT)
    sources = json.loads(project_path(DATA_ROOT / "mp3d_sources.json").read_text(encoding="utf-8"))
    scene = args.scene or sources["example_scene"]["scene_id"]
    scene_spec, episodes_spec = archive_specs(sources, scene)
    print(f"Preparing MP3D scene {scene} under {DATA_ROOT}", flush=True)
    if args.habitat_archive is None:
        archives = [prepare_public_archive(spec) for spec in (scene_spec, episodes_spec)]
        manifest_name = "mp3d_smoke.json"
        scope = "Single scene from official mp3d_example_v1.1 and matching PointNav MP3D v1 train shard; not the full release"
    else:
        archives = install_habitat_scene(args.habitat_archive, scene, episodes_spec)
        manifest_name = f"mp3d_{scene}.json"
        scope = "Single scene from a user-provided Habitat ZIP and matching PointNav MP3D v1 train shard"

    manifest = {
        "dataset": "mp3d",
        "scene_ids": [scene],
        "scope": scope,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "integrity_note": "Downloaded archive sizes were checked against the source manifest. SHA-256 values are computed locally for provenance. Selected ZIP members were checked against their CRC values.",
        "archives": archives,
    }
    target = project_path(DATA_ROOT / "manifests" / manifest_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = project_path(target.with_suffix(".json.part"))
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(target)
    print(f"MP3D single-scene data ready. Provenance: {target}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        print(f"MP3D preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
