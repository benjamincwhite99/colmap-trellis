"""Offline smooth-base ablations that bypass the binary 256-grid extraction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from .detail_diagnostics import deviation_statistics, surface_statistics, _render_clay


def _largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.process(validate=True)
    pieces = list(mesh.split(only_watertight=False))
    if pieces:
        mesh = max(pieces, key=lambda value: (abs(float(value.volume)), float(value.area)))
    trimesh.repair.fix_normals(mesh)
    return mesh


def poisson_base(source: trimesh.Trimesh, depth: int, scale: float,
                 samples: int, target_faces: int) -> tuple[trimesh.Trimesh, dict]:
    """Screened-Poisson closure of the fine VGGT surface, retaining real normals."""
    sampled, face_ids = trimesh.sample.sample_surface(source, samples, seed=0)
    normals = np.asarray(source.face_normals, float)[face_ids]
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sampled))
    cloud.normals = o3d.utility.Vector3dVector(normals)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        cloud, depth=depth, scale=scale, linear_fit=True, n_threads=-1)
    raw_triangles = len(mesh.triangles)
    if len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(target_faces)
    mesh.compute_vertex_normals()
    result = _largest_component(trimesh.Trimesh(
        np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=False))
    density = np.asarray(density, float)
    return result, {
        "method": "open3d_screened_poisson", "depth": depth, "scale": scale,
        "samples": samples, "raw_triangles": int(raw_triangles),
        "density_p01": float(np.quantile(density, 0.01)),
        "density_median": float(np.median(density)),
        "target_faces": target_faces,
    }


def run(source_path: Path, control_path: Path, output: Path,
        depths: list[int], samples: int, target_faces: int, scale: float) -> dict:
    source = trimesh.load(source_path, force="mesh", process=False)
    control = trimesh.load(control_path, force="mesh", process=False)
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "source": str(source_path), "control": str(control_path),
        "source_statistics": surface_statistics(source), "candidates": {},
    }
    for depth in depths:
        name = f"vggt_poisson_d{depth}"
        mesh, method = poisson_base(source, depth, scale, samples, target_faces)
        ply = output / f"{name}.ply"
        stl = output / f"{name}.stl"
        mesh.export(ply)
        mesh.export(stl)
        clay = output / f"{name}_clay.png"
        _render_clay(mesh, clay, name.replace("_", " "))
        report["candidates"][name] = {
            "method": method, "statistics": surface_statistics(mesh),
            "deviation_from_vggt": deviation_statistics(source, mesh),
            "deviation_from_control": deviation_statistics(control, mesh),
            "volume_delta_from_control": float(
                (abs(mesh.volume) - abs(control.volume)) / max(abs(control.volume), 1e-12)),
            "mesh": str(ply), "stl": str(stl), "clay": str(clay),
        }
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth", type=int, action="append", default=[])
    parser.add_argument("--samples", type=int, default=200_000)
    parser.add_argument("--target-faces", type=int, default=500_000)
    parser.add_argument("--scale", type=float, default=1.03)
    args = parser.parse_args(argv)
    value = run(args.source, args.control, args.output, args.depth or [9, 10],
                args.samples, args.target_faces, args.scale)
    print(json.dumps({name: {
        "triangles": item["statistics"]["triangles"],
        "watertight": item["statistics"]["watertight"],
        "normal_p95": item["statistics"]["normal_variation_degrees"]["p95"],
        "volume_delta": item["volume_delta_from_control"],
        "vggt_distance_p95": item["deviation_from_vggt"]["candidate_to_reference"]["p95"],
    } for name, item in value["candidates"].items()}, indent=2))


if __name__ == "__main__":
    main()
