"""Evaluate arbitrary mesh A/B artifacts on an existing run's held-out views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from .cameras import load_colmap_cameras
from .evaluation import silhouette_metrics
from .rendering import render_mesh


def _heldout_data(source_run: Path, output: Path, maximum: int) -> dict:
    from PIL import Image
    from rembg import new_session, remove

    localization = source_run / "steps" / "record_only_evaluation" / "heldout_localization"
    names = [line.strip() for line in (localization / "heldout.txt").read_text().splitlines()
             if line.strip()]
    cameras = load_colmap_cameras(localization / "model")
    mask_dir = output / "heldout_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    session = None
    heldout = {}
    for name in names:
        if name not in cameras:
            raise RuntimeError(f"held-out camera was not localized: {name}")
        camera = cameras[name]
        image = Image.open(localization / "images" / name).convert("RGB")
        mask_path = mask_dir / name
        if mask_path.is_file():
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        else:
            if session is None:
                session = new_session("isnet-general-use")
            mask = np.asarray(remove(image, session=session, only_mask=True)) > 127
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        scale = min(1.0, maximum / max(camera.width, camera.height))
        width, height = max(1, round(camera.width * scale)), max(1, round(camera.height * scale))
        if (width, height) != (camera.width, camera.height):
            camera = camera.rescale(width, height)
            mask = np.asarray(Image.fromarray(mask).resize(
                (width, height), Image.Resampling.NEAREST), bool)
        heldout[name] = {"camera": camera, "silhouette": mask}
    return heldout


def evaluate(source_run: Path, meshes: dict[str, Path], output: Path,
             maximum: int = 640) -> dict:
    source_run, output = source_run.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    heldout = _heldout_data(source_run, output, maximum)
    report = {"source_run": str(source_run), "evaluation_max_size": maximum,
              "held_out_views": list(heldout), "meshes": {}}
    for name, path in meshes.items():
        path = path.resolve()
        mesh = trimesh.load(path, force="mesh", process=False)
        per_view = {}
        for view_name, data in heldout.items():
            rendered = render_mesh(mesh.vertices, mesh.faces, data["camera"])
            per_view[view_name] = silhouette_metrics(
                rendered.silhouette, data["silhouette"])
        report["meshes"][name] = {
            "path": str(path),
            "held_out": per_view,
            "mean_silhouette_iou": float(np.mean(
                [item["silhouette_iou"] for item in per_view.values()])),
            "mean_boundary_distance_px": float(np.mean(
                [item["boundary_distance_px"] for item in per_view.values()])),
            "watertight": bool(mesh.is_watertight),
            "winding_consistent": bool(mesh.is_winding_consistent),
            "triangles": int(len(mesh.faces)),
            "volume": float(abs(mesh.volume)),
        }
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _mesh_argument(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("mesh must be NAME=PATH")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("mesh must be NAME=PATH")
    return name, Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--mesh", type=_mesh_argument, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum", type=int, default=640)
    args = parser.parse_args(argv)
    report = evaluate(args.source_run, dict(args.mesh), args.output, args.maximum)
    print(json.dumps({name: {
        "mean_iou": item["mean_silhouette_iou"],
        "mean_boundary_px": item["mean_boundary_distance_px"],
        "watertight": item["watertight"],
        "triangles": item["triangles"],
    } for name, item in report["meshes"].items()}, indent=2))


if __name__ == "__main__":
    main()
