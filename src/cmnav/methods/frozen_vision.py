"""Explicitly pinned frozen DINOv2 extraction for recorded RGB observations."""
from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from cmnav.runtime.artifacts import sha256_file


def extract_dinov2(frames, *, repository, commit, weights, device, batch_size=32):
    repository, weights = Path(repository).resolve(), Path(weights).resolve()
    actual_commit = subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != commit:
        raise ValueError("Visual encoder source differs from the registered commit")
    if str(repository) not in sys.path:
        sys.path.insert(0, str(repository))
    from dinov2.hub.backbones import dinov2_vits14
    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).to(device)
    mean = torch.tensor([.485, .456, .406], device=device).reshape(1, 3, 1, 1)
    scale = torch.tensor([.229, .224, .225], device=device).reshape(1, 3, 1, 1)
    outputs, checksums = [], []
    started = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(frames), batch_size):
            images = []
            for frame in frames[offset:offset + batch_size]:
                path = Path(frame["rgb"])
                checksums.append(sha256_file(path))
                with Image.open(path) as source:
                    image = source.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
                    images.append(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.)
            batch = torch.from_numpy(np.stack(images)).to(device)
            encoded = model((batch - mean) / scale)
            encoded = torch.nn.functional.normalize(encoded, dim=1)
            outputs.append(encoded.cpu().numpy())
            if offset % (batch_size * 10) == 0:
                print(f"DINOv2 extracted {min(offset + batch_size, len(frames))}/{len(frames)} RGB frames", flush=True)
    return np.concatenate(outputs), checksums, {
        "model": "DINOv2_ViT-S14", "source_commit": actual_commit,
        "weights_sha256": sha256_file(weights), "weights_path": str(weights), "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "feature_dimension": 384, "frozen": True, "device": str(device), "seconds": perf_counter() - started,
        "preprocessing": "full_RGB_image_resized_224_square_bicubic;ImageNet_mean_std;L2_normalized_cls_token",
        "depth_used": False, "image_file_hashes_sha256": hashlib.sha256("".join(checksums).encode()).hexdigest()}
