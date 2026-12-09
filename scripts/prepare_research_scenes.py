#!/usr/bin/env python3
"""Fetch a fixed random MP3D train subset via authorized Habitat ZIP ranges.

Only selected Habitat members are transferred, not the full 16 GB archive or
raw scans. The existing official downloader supplies the archive location.
ZIP CRCs verify decoded contents; locally computed SHA-256s record provenance.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import struct
import time
from datetime import datetime, timezone
import urllib.request
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
_DEFAULT_SOURCE = Path("/home/eai/Navigation/CMNav/data")
SOURCE = _DEFAULT_SOURCE if _DEFAULT_SOURCE.is_dir() else DATA
CACHE = DATA / "downloads/research_scenes_v1"
MANIFEST = DATA / "manifests/research_scenes_v1.json"
SEED = 20261023
EXISTING = "17DRP5sb8fy"
CHUNK = 1024 * 1024
MAX_TRANSFER = 5 * 1024**3


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def writable(path: Path) -> Path:
    path.resolve().relative_to(DATA.resolve())
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path: Path, value: dict) -> None:
    writable(path).parent.mkdir(parents=True, exist_ok=True)
    temporary = writable(path.with_suffix(path.suffix + ".part"))
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def failure(operation: str, error: Exception) -> None:
    writable(CACHE).mkdir(parents=True, exist_ok=True)
    # Exception strings can contain URLs; retain type/status without exposing them.
    record = {"time": now(), "operation": operation,
              "exception_type": type(error).__name__,
              "http_status": getattr(error, "code", None)}
    with writable(CACHE / "failures.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


class ArchiveRanges(io.RawIOBase):
    """Seekable metadata reader with bounded requests and immutable ETag."""

    def __init__(self, url: str):
        self.url, self.position, self.transferred = url, 0, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
            self.length = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
            self.modified = response.headers.get("Last-Modified")

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.length + offset
        return self.position

    def open_range(self, start: int, count: int):
        if start < 0 or count <= 0 or start + count > self.length:
            raise ValueError("Invalid archive range")
        end = start + count - 1
        request = urllib.request.Request(self.url, headers={
            "Range": f"bytes={start}-{end}", "If-Match": self.etag,
            "Accept-Encoding": "identity", "User-Agent": "CMNav/0.1"})
        response = urllib.request.urlopen(request, timeout=60)
        expected = f"bytes {start}-{end}/{self.length}"
        if (response.status != 206 or response.headers.get("Content-Range") != expected
                or response.headers.get("ETag") != self.etag):
            response.close()
            raise ValueError("Archive did not honor an unchanged exact byte range")
        return response

    def read(self, size=-1):
        size = self.length - self.position if size < 0 else min(size, self.length - self.position)
        if size == 0:
            return b""
        if size > 2 * CHUNK:
            raise ValueError("Metadata read exceeds bound")
        with self.open_range(self.position, size) as response:
            content = response.read(size + 1)
        if len(content) != size:
            raise ValueError("Truncated archive metadata")
        self.position += size
        self.transferred += size
        return content

    def local_data_offset(self, member: zipfile.ZipInfo) -> int:
        self.seek(member.header_offset)
        header = self.read(30)
        fields = struct.unpack("<4s5H3I2H", header)
        if fields[0] != b"PK\x03\x04" or fields[2] & 1 or fields[3] != zipfile.ZIP_DEFLATED:
            raise ValueError("Unsupported local ZIP record")
        name = self.read(fields[-2]).decode("utf-8")
        if name != member.filename:
            raise ValueError("ZIP local and central names differ")
        return member.header_offset + 30 + fields[-2] + fields[-1]


def transfer_member(remote: ArchiveRanges, info: zipfile.ZipInfo) -> dict:
    relative = PurePosixPath(info.filename)
    if relative.parts[0] != "mp3d" or ".." in relative.parts or relative.is_absolute():
        raise ValueError("Unexpected archive member path")
    target = writable(DATA / "scene_datasets" / relative)
    cache = writable(CACHE / "compressed_members" / (str(relative) + ".deflate"))
    cache.parent.mkdir(parents=True, exist_ok=True)
    offset = remote.local_data_offset(info)
    if not cache.exists():
        for attempt in range(3):
            temporary = writable(cache.with_suffix(cache.suffix + ".part"))
            try:
                with temporary.open("xb") as output, remote.open_range(offset, info.compress_size) as response:
                    received = 0
                    while received < info.compress_size:
                        chunk = response.read(min(CHUNK, info.compress_size - received))
                        if not chunk:
                            raise ValueError("Truncated member download")
                        output.write(chunk)
                        received += len(chunk)
                        remote.transferred += len(chunk)
                    if response.read(1):
                        raise ValueError("Oversized member download")
                temporary.replace(cache)
                break
            except Exception as error:
                failure(f"download:{info.filename}:attempt{attempt + 1}", error)
                temporary.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    if cache.stat().st_size != info.compress_size:
        raise ValueError("Cached compressed size differs")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = writable(target.with_suffix(target.suffix + ".part"))
    digest, crc, size = hashlib.sha256(), 0, 0
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    try:
        with cache.open("rb") as source, temporary.open("xb") as output:
            for chunk in iter(lambda: source.read(CHUNK), b""):
                content = decoder.decompress(chunk)
                output.write(content)
                digest.update(content)
                crc = zlib.crc32(content, crc)
                size += len(content)
            content = decoder.flush()
            output.write(content)
            digest.update(content)
            crc = zlib.crc32(content, crc)
            size += len(content)
        if not decoder.eof or decoder.unused_data or size != info.file_size or crc != info.CRC:
            raise ValueError("ZIP decoded size/CRC mismatch")
        checksum = digest.hexdigest()
        if target.exists():
            if sha256(target) != checksum:
                raise ValueError("Refusing to replace a different existing asset")
            temporary.unlink()
        else:
            temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Ready {info.filename}: {size:,} bytes", flush=True)
    return {"archive_member": info.filename, "path": str(target.relative_to(DATA)),
            "bytes": size, "sha256": checksum, "zip_crc32": f"{crc:08x}",
            "compressed_bytes": info.compress_size, "compressed_sha256": sha256(cache),
            "archive_header_offset": info.header_offset, "archive_data_offset": offset}


def install_bytes(target: Path, content: bytes) -> dict:
    writable(target).parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.read_bytes() != content:
            raise ValueError("Refusing to replace a different existing local input")
    else:
        with target.open("xb") as stream:
            stream.write(content)
    return {"path": str(target.relative_to(DATA)), "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    script_path = SOURCE / "downloads/matterport/download_mp.py"
    script = script_path.read_text()
    base = re.search(r"BASE_URL = '([^']+)'", script).group(1).replace("http:", "https:")
    release = re.search(r"RELEASE_TASKS = '([^']+)'", script).group(1)
    task = re.search(r"'habitat': \['([^']+)'\]", script).group(1)
    archive_path = SOURCE / "downloads/matterport/pointnav_mp3d_v1.zip"
    with zipfile.ZipFile(archive_path) as episodes:
        train = sorted(PurePosixPath(name).name[:-8] for name in episodes.namelist()
                       if name.startswith("train/content/") and name.endswith(".json.gz"))
        selected = random.Random(SEED).sample([scene for scene in train if scene != EXISTING], 3)
        held_out = set()
        for split in ("val", "test"):
            data = json.loads(gzip.decompress(episodes.read(f"{split}/{split}.json.gz")))
            held_out.update(PurePosixPath(episode["scene_id"]).stem for episode in data["episodes"])
        if held_out.intersection(selected):
            raise ValueError("Selected scenes overlap held-out splits")
        remote = ArchiveRanges(base + release + task)
        with zipfile.ZipFile(remote) as archive:
            members = [archive.getinfo(f"mp3d/{scene}/{scene}{suffix}")
                       for scene in selected for suffix in (".glb", ".navmesh", ".house", "_semantic.ply")]
        estimated = sum(info.compress_size for info in members)
        print(json.dumps({"scenes": selected, "seed": SEED, "compressed_bytes": estimated,
                          "decoded_bytes": sum(info.file_size for info in members),
                          "archive_bytes": remote.length}), flush=True)
        if estimated > MAX_TRANSFER:
            raise ValueError("Selected transfer exceeds 5 GiB bound")
        if args.plan_only:
            return
        record = {"status": "preparing", "started_at_utc": now(),
                  "selection": {"seed": SEED, "algorithm": "random.Random(seed).sample(sorted(train excluding existing), 3)",
                                "existing_scene": EXISTING, "selected_scene_ids": selected,
                                "train_candidates": train, "held_out_scene_ids": sorted(held_out)},
                  "archive": {"source_official_script": str(script_path), "script_sha256": sha256(script_path),
                              "url": remote.url, "bytes": remote.length, "etag": remote.etag,
                              "last_modified": remote.modified, "selected_compressed_bytes": estimated},
                  "integrity_note": "ZIP CRC verifies archive member integrity; SHA-256s are locally computed provenance, not independently published official checksums.",
                  "assets": [], "episode_files": []}
        save_json(MANIFEST, record)
        for info in members:
            record["assets"].append(transfer_member(remote, info))
            save_json(MANIFEST, record)
        config_source = SOURCE / "scene_datasets/mp3d/mp3d.scene_dataset_config.json"
        record["scene_config"] = install_bytes(DATA / "scene_datasets/mp3d/mp3d.scene_dataset_config.json", config_source.read_bytes())
        record["scene_config"]["source"] = str(config_source)
        for member in ["train/train.json.gz"] + [f"train/content/{scene}.json.gz" for scene in selected]:
            item = install_bytes(DATA / "datasets/pointnav/mp3d/v1" / member, episodes.read(member))
            item["archive_member"] = member
            record["episode_files"].append(item)
        record["episodes_archive"] = {"path": str(archive_path), "sha256": sha256(archive_path)}
        record.update(status="ready", completed_at_utc=now(), network_bytes_this_run=remote.transferred)
        save_json(MANIFEST, record)
        print(f"Ready manifest: {MANIFEST}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        failure("prepare_research_scenes", error)
        print(f"Preparation failed ({type(error).__name__}); inspect {CACHE / 'failures.jsonl'}")
        raise SystemExit(1)
