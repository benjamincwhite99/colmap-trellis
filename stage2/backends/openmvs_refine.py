"""OpenMVS RefineMesh round-trip adapter."""

from pathlib import Path
import shutil

import numpy as np

from .base import run_command
from ..contracts import TransformRecord


def guard_refinement(source, candidate, maximum_drift: float = 0.01):
    """Keep the largest topology-preserving displacement layer inside a volume gate."""
    import trimesh

    source_volume = abs(float(source.volume))
    raw_delta = (abs(float(candidate.volume)) - source_volume) / max(source_volume, 1e-12)
    report = {"maximum_fraction": maximum_drift, "raw_delta_fraction": raw_delta,
              "layer_scale": 1.0, "final_delta_fraction": raw_delta}
    if abs(raw_delta) <= maximum_drift:
        return candidate, report
    if (np.asarray(candidate.vertices).shape != np.asarray(source.vertices).shape or
            not np.array_equal(np.asarray(candidate.faces), np.asarray(source.faces))):
        raise RuntimeError("RefineMesh exceeded volume gate after changing carrier topology")
    base = np.asarray(source.vertices, float)
    layer = np.asarray(candidate.vertices, float) - base

    def mesh_at(scale: float):
        return trimesh.Trimesh(vertices=base + layer * scale,
                               faces=np.asarray(source.faces), process=False)

    low, high = 0.0, 1.0
    accepted = source.copy()
    accepted_delta = 0.0
    for _ in range(24):
        scale = (low + high) / 2
        trial = mesh_at(scale)
        delta = (abs(float(trial.volume)) - source_volume) / max(source_volume, 1e-12)
        if abs(delta) <= maximum_drift:
            low, accepted, accepted_delta = scale, trial, delta
        else:
            high = scale
    report["layer_scale"] = low
    report["final_delta_fraction"] = accepted_delta
    return accepted, report


def transform_mesh(input_path: Path, output_path: Path, transform: TransformRecord) -> None:
    import trimesh
    mesh = trimesh.load(input_path, force="mesh", process=False)
    mesh.apply_transform(np.asarray(transform.validate().matrix))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path)


def build_scene(colmap_workspace: Path, image_dir: Path, output_scene: Path) -> None:
    slim = output_scene.parent / "openmvs_colmap"
    if slim.exists():
        shutil.rmtree(slim)
    sparse = colmap_workspace / "sparse"
    # COLMAP workspaces commonly store the only reconstruction in sparse/0.
    # Normalize that layout, and use COLMAP's own undistorter to produce the
    # PINHOLE cameras and matching images required by InterfaceCOLMAP. Merely
    # relabeling an OPENCV camera would make RefineMesh optimize against pixels
    # in the wrong coordinate system.
    numbered_model = sparse / "0"
    model = numbered_model if numbered_model.is_dir() else sparse
    slim.mkdir(parents=True)
    run_command(["colmap", "image_undistorter", "--image_path", str(image_dir),
                 "--input_path", str(model), "--output_path", str(slim),
                 "--output_type", "COLMAP"])
    run_command(["InterfaceCOLMAP", "-i", str(slim), "-o", str(output_scene),
                 "--image-folder", str(slim / "images"), "-w", str(output_scene.parent)])


def refine(scene: Path, input_mesh: Path, output_scene: Path, options: dict) -> Path:
    command = ["RefineMesh", str(scene), "--mesh-file", str(input_mesh),
               # InterfaceCOLMAP stores image names relative to the directory
               # containing scene.mvs. Keep that as OpenMVS's working folder
               # even when the candidate output lives in a child directory.
               "-o", str(output_scene), "-w", str(scene.parent)]
    for key, value in sorted(options.items()):
        command += [f"--{key}", str(value)]
    run_command(command)
    candidates = sorted(output_scene.parent.glob(f"{output_scene.stem}*.ply"))
    if not candidates:
        raise RuntimeError("RefineMesh produced no mesh")
    return candidates[0]


def round_trip(scene: Path, hybrid_mesh: Path, output_mesh: Path,
               output_to_colmap: TransformRecord, options: dict) -> dict:
    colmap_input = output_mesh.with_name(output_mesh.stem + "_colmap_input.ply")
    transform_mesh(hybrid_mesh, colmap_input, output_to_colmap)
    refined = refine(scene, colmap_input, output_mesh.with_suffix(".mvs"), options)
    transform_mesh(refined, output_mesh, output_to_colmap.inverse())
    return {"input_copy": str(colmap_input), "refined_colmap": str(refined),
            "output": str(output_mesh), "options": options}
