"""Patch-specific native-resolution crop planning and COLMAP execution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

from .cameras import CameraView


@dataclass
class PatchCrop:
    frame_name: str
    box: tuple[int, int, int, int]
    camera: CameraView


def projected_crop(camera: CameraView, points_world: np.ndarray,
                   padding_fraction: float = 0.1,
                   minimum_size: int = 1) -> PatchCrop:
    if minimum_size < 1:
        raise ValueError("minimum crop size must be positive")
    uv, _, valid = camera.project(points_world)
    uv = uv[valid]
    if not len(uv):
        raise ValueError("patch is not in front of the camera")
    lo, hi = uv.min(0), uv.max(0)
    pad = max(hi - lo) * padding_fraction
    center = (lo + hi) * 0.5
    span = np.maximum(hi - lo + 2 * pad, minimum_size)
    x0, y0 = np.floor(center - span * 0.5).astype(int)
    x1, y1 = np.ceil(center + span * 0.5).astype(int)
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > camera.width:
        x0 -= x1 - camera.width
        x1 = camera.width
    if y1 > camera.height:
        y0 -= y1 - camera.height
        y1 = camera.height
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(camera.width, x1), min(camera.height, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("projected crop is empty")
    return PatchCrop(camera.name, (x0, y0, x1, y1), camera.crop(x0, y0, x1 - x0, y1 - y0))


def write_crops(crops: list[PatchCrop], image_dir: Path, output_dir: Path) -> dict:
    from PIL import Image
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for crop in crops:
        source = Image.open(image_dir / crop.frame_name)
        destination = output_dir / crop.frame_name
        source.crop(crop.box).save(destination, format="PNG" if destination.suffix.lower() == ".png" else None)
        records.append({"frame": crop.frame_name, "box": crop.box, "camera": crop.camera.to_dict()})
    return {"crops": records}


def run_patch_match(workspace: Path, max_image_size: int | None = None,
                    extra_options: dict | None = None) -> None:
    command = ["colmap", "patch_match_stereo", "--workspace_path", str(workspace),
               "--workspace_format", "COLMAP", "--PatchMatchStereo.geom_consistency", "true"]
    if max_image_size:
        command += ["--PatchMatchStereo.max_image_size", str(max_image_size)]
    for key, value in sorted((extra_options or {}).items()):
        command += [f"--{key}", str(value)]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1000:] + proc.stderr[-3000:])
