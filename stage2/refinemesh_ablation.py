"""Guarded OpenMVS RefineMesh A/Bs on an existing Stage 2 COLMAP-world mesh."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import trimesh

from .backends.openmvs_refine import build_scene, guard_refinement, refine
from .detail_diagnostics import deviation_statistics, surface_statistics, _render_clay


PRESETS = {
    "gentle": {
        "resolution-level": 1,
        "min-resolution": 640,
        "max-views": 6,
        "decimate": 1,
        "close-holes": 0,
        "ensure-edge-size": 0,
        "max-face-area": 0,
        "scales": 2,
        "scale-step": 0.5,
        "regularity-weight": 0.8,
        "rigidity-elasticity-ratio": 0.97,
        "gradient-step": 20.01,
        "reduce-memory": 1,
    },
    "conservative": {
        "resolution-level": 1,
        "min-resolution": 640,
        "max-views": 6,
        "decimate": 1,
        "close-holes": 0,
        # Preserve the watertight Stage 2 carrier topology. Forced edge sizing
        # collapsed the 243k-face carrier to ~10k faces before optimization.
        "ensure-edge-size": 0,
        "max-face-area": 0,
        "scales": 2,
        "scale-step": 0.5,
        "regularity-weight": 0.5,
        "rigidity-elasticity-ratio": 0.95,
        # OpenMVS packs this option as iterations.fractional_step: 20.02 means
        # 20 iterations with a 0.2 gradient step. An integer 20 is a no-op.
        "gradient-step": 20.02,
        "reduce-memory": 1,
    },
    "detail": {
        "resolution-level": 0,
        "min-resolution": 800,
        "max-views": 8,
        "decimate": 1,
        "close-holes": 0,
        "ensure-edge-size": 0,
        "max-face-area": 0,
        "scales": 3,
        "scale-step": 0.5,
        "regularity-weight": 0.3,
        "rigidity-elasticity-ratio": 0.9,
        "gradient-step": 35.03,
        "reduce-memory": 1,
    },
}


def run(job: Path, source_path: Path, output: Path, presets: list[str]) -> dict:
    job = job.resolve()
    source_path = source_path.resolve()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = output / "scene.mvs"
    if not scene.is_file():
        build_scene(job / "sfm", job / "selected_frames" / "normalized", scene)
    source = trimesh.load(source_path, force="mesh", process=False)
    report = {"job": str(job), "source": str(source_path), "candidates": {}}
    for name in presets:
        root = output / name
        root.mkdir(parents=True, exist_ok=True)
        input_copy = root / "input.ply"
        shutil.copy2(source_path, input_copy)
        refined = refine(scene, input_copy, root / f"{name}.mvs", PRESETS[name])
        raw_mesh = trimesh.load(refined, force="mesh", process=False)
        raw_path = root / f"{name}_raw.ply"
        shutil.copy2(refined, raw_path)
        mesh, volume_guard = guard_refinement(source, raw_mesh)
        mesh_path = root / f"{name}.ply"
        stl_path = root / f"{name}.stl"
        mesh.export(mesh_path)
        mesh.export(stl_path)
        clay = root / f"{name}_clay.png"
        _render_clay(mesh, clay, f"RefineMesh {name}")
        report["candidates"][name] = {
            "options": PRESETS[name], "refinemesh_output": str(refined),
            "raw_mesh": str(raw_path), "volume_guard": volume_guard,
            "mesh": str(mesh_path), "stl": str(stl_path), "clay": str(clay),
            "statistics": surface_statistics(mesh),
            "deviation_from_input": deviation_statistics(source, mesh),
            "volume_delta_from_input": volume_guard["final_delta_fraction"],
        }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=tuple(PRESETS), action="append", default=[])
    args = parser.parse_args(argv)
    value = run(args.job, args.source, args.output, args.preset or ["conservative"])
    print(json.dumps({name: {
        "triangles": item["statistics"]["triangles"],
        "watertight": item["statistics"]["watertight"],
        "normal_p95": item["statistics"]["normal_variation_degrees"]["p95"],
        "volume_delta": item["volume_delta_from_input"],
        "deviation_p95": item["deviation_from_input"]["candidate_to_reference"]["p95"],
    } for name, item in value["candidates"].items()}, indent=2))


if __name__ == "__main__":
    main()
