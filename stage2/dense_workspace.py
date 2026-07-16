"""Native-resolution COLMAP dense workspace builder."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import numpy as np


def rescale_reconstruction(model_path: str | Path, image_dir: str | Path, output_model: str | Path):
    import pycolmap
    from PIL import Image

    rec = pycolmap.Reconstruction(str(model_path))
    seen = {}
    sizes = {}
    for image in rec.images.values():
        path = Path(image_dir) / image.name
        if not path.exists():
            raise FileNotFoundError(path)
        with Image.open(path) as source:
            width, height = source.size
        camera = rec.cameras[image.camera_id]
        existing = seen.get(image.camera_id)
        if existing is not None and existing != (width, height):
            raise ValueError(f"camera {image.camera_id} maps to mixed native sizes")
        seen[image.camera_id] = (width, height)
        sizes[image.camera_id] = (camera.width, camera.height)

    # A shared video camera must be rescaled exactly once.  Mutating it while
    # iterating images compounds the scale for every subsequent frame.
    for camera_id, (width, height) in seen.items():
        camera = rec.cameras[camera_id]
        source_width, source_height = sizes[camera_id]
        sx, sy = width / source_width, height / source_height
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"aspect ratio changed for camera {camera_id}")
        params = np.asarray(camera.params, float).copy()
        # OPENCV/PINHOLE family: fx,fy,cx,cy.  Refuse unknown layouts.
        if len(params) < 4:
            raise ValueError(f"unsupported native-res camera model: {camera.model_name}")
        params[[0, 2]] *= sx
        params[[1, 3]] *= sy
        camera.params = params
        camera.width, camera.height = width, height
    output = Path(output_model)
    output.mkdir(parents=True, exist_ok=True)
    rec.write(str(output))
    return rec


def build_native_workspace(model_path: str | Path, image_dir: str | Path,
                           workspace: str | Path, max_image_size: int | str = "native") -> dict:
    workspace = Path(workspace)
    if workspace.exists():
        shutil.rmtree(workspace)
    scaled = workspace / "sparse_scaled"
    rescale_reconstruction(model_path, image_dir, scaled)
    command = ["colmap", "image_undistorter", "--image_path", str(image_dir),
               "--input_path", str(scaled), "--output_path", str(workspace),
               "--output_type", "COLMAP"]
    if max_image_size != "native":
        command += ["--max_image_size", str(int(max_image_size))]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-1000:] + proc.stderr[-3000:])
    return {"workspace": str(workspace), "max_image_size": max_image_size,
            "images": len(list((workspace / "images").iterdir()))}
