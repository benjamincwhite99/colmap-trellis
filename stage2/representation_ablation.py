"""Offline ablations for removing uniform-SDF terracing without new backends."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from .detail_diagnostics import deviation_statistics, surface_statistics, _render_clay
from .master_sdf import SparseEvidenceSDF


def _as_open3d(mesh: trimesh.Trimesh) -> o3d.geometry.TriangleMesh:
    value = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, float)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, np.int32)))
    value.compute_vertex_normals()
    return value


def _as_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    value = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                            process=False)
    trimesh.repair.fix_normals(value)
    return value


def taubin(mesh: trimesh.Trimesh, iterations: int) -> trimesh.Trimesh:
    smoothed = _as_open3d(mesh).filter_smooth_taubin(
        number_of_iterations=iterations, lambda_filter=0.5, mu=-0.53)
    smoothed.compute_vertex_normals()
    return _as_trimesh(smoothed)


def closest_points(target: trimesh.Trimesh, queries: np.ndarray):
    legacy = _as_open3d(target)
    tensor = o3d.t.geometry.TriangleMesh.from_legacy(legacy)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor)
    result = scene.compute_closest_points(
        o3d.core.Tensor(np.asarray(queries, np.float32)))
    points = result["points"].numpy().astype(float)
    distance = np.linalg.norm(points - queries, axis=1)
    return points, distance


def project_to_envelope(mesh: trimesh.Trimesh, envelope: trimesh.Trimesh,
                        maximum_distance: float, blend: float) -> tuple[trimesh.Trimesh, dict]:
    vertices = np.asarray(mesh.vertices, float)
    target, distance = closest_points(envelope, vertices)
    eligible = np.isfinite(distance) & (distance <= maximum_distance)
    moved = mesh.copy()
    updated = vertices.copy()
    updated[eligible] += blend * (target[eligible] - vertices[eligible])
    moved.vertices = updated
    trimesh.repair.fix_normals(moved)
    displacement = np.linalg.norm(updated - vertices, axis=1)
    return moved, {
        "eligible_vertices": int(eligible.sum()),
        "eligible_fraction": float(eligible.mean()),
        "blend": blend,
        "maximum_distance": maximum_distance,
        "movement_mean": float(displacement.mean()),
        "movement_p95": float(np.quantile(displacement, 0.95)),
        "movement_max": float(displacement.max()),
    }


def remesh_budget(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    if len(mesh.faces) >= target_faces:
        return mesh.copy()
    subdivided = _as_open3d(mesh).subdivide_midpoint(number_of_iterations=1)
    if len(subdivided.triangles) > target_faces:
        subdivided = subdivided.simplify_quadric_decimation(target_faces)
    subdivided.compute_vertex_normals()
    return _as_trimesh(subdivided)


def _cleanup_scalar(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.process(validate=True)
    components = list(mesh.split(only_watertight=False))
    if components:
        mesh = max(components, key=lambda value: float(value.area))
    trimesh.repair.fix_normals(mesh)
    return mesh


def run(control_path: Path, envelope_path: Path, sdf_path: Path, output: Path,
        voxel_size: float, target_faces: int = 500_000):
    output.mkdir(parents=True, exist_ok=True)
    control = trimesh.load(control_path, force="mesh", process=False)
    envelope = trimesh.load(envelope_path, force="mesh", process=False)
    maximum_projection = 2.0 * voxel_size
    candidates: dict[str, tuple[trimesh.Trimesh, dict]] = {
        "control_occupancy_256": (control, {"operation": "existing_authoritative"}),
    }
    try:
        scalar = _cleanup_scalar(SparseEvidenceSDF.load(sdf_path).extract_mesh())
        candidates["scalar_sdf_256"] = (scalar, {"operation": "continuous_sparse_sdf"})
    except Exception as error:
        candidates["scalar_sdf_256_failed"] = (
            control.copy(), {"operation": "continuous_sparse_sdf",
                             "error": f"{type(error).__name__}: {error}"})

    for iterations in (5, 10, 20):
        smooth = taubin(control, iterations)
        candidates[f"taubin_{iterations}"] = (
            smooth, {"operation": "volume_preserving_taubin", "iterations": iterations})
    base = taubin(control, 10)
    for blend in (0.5, 0.75, 1.0):
        projected, report = project_to_envelope(
            base, envelope, maximum_projection, blend)
        report.update({"operation": "taubin_then_bounded_vggt_projection",
                       "iterations": 10})
        candidates[f"taubin_10_vggt_{int(blend * 100):03d}"] = (projected, report)

    projected = candidates["taubin_10_vggt_075"][0]
    budget = remesh_budget(projected, target_faces)
    budget, projection = project_to_envelope(
        budget, envelope, maximum_projection, 0.5)
    projection.update({"operation": "subdivide_decimate_then_bounded_vggt_projection",
                       "target_faces": target_faces,
                       "base": "taubin_10_vggt_075"})
    candidates["taubin_vggt_budget500k"] = (budget, projection)

    report = {"voxel_size": voxel_size,
              "maximum_projection_distance": maximum_projection,
              "target_faces": target_faces, "candidates": {}}
    control_volume = abs(float(control.volume))
    for name, (mesh, operation) in candidates.items():
        mesh_path = output / f"{name}.ply"
        stl_path = output / f"{name}.stl"
        render_path = output / f"{name}_clay.png"
        mesh.export(mesh_path)
        mesh.export(stl_path)
        _render_clay(mesh, render_path, name.replace("_", " "))
        _, distance = closest_points(envelope, np.asarray(mesh.vertices, float))
        stats = surface_statistics(mesh)
        stats.update({
            "volume_delta_fraction": float(
                (abs(float(mesh.volume)) - control_volume) / max(control_volume, 1e-12)),
            "distance_to_vggt": {
                "mean": float(distance.mean()),
                "median": float(np.median(distance)),
                "p95": float(np.quantile(distance, 0.95)),
                "maximum": float(distance.max()),
            },
            "deviation_from_control": deviation_statistics(control, mesh),
        })
        report["candidates"][name] = {
            "mesh": str(mesh_path), "stl": str(stl_path), "clay": str(render_path),
            "operation": operation, "statistics": stats,
        }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--envelope", type=Path, required=True)
    parser.add_argument("--sdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, required=True)
    parser.add_argument("--target-faces", type=int, default=500_000)
    args = parser.parse_args(argv)
    report = run(args.control, args.envelope, args.sdf, args.output,
                 args.voxel_size, args.target_faces)
    summary = {name: {
        "triangles": value["statistics"]["triangles"],
        "watertight": value["statistics"]["watertight"],
        "normal_p95": value["statistics"]["normal_variation_degrees"]["p95"],
        "vggt_distance_p95": value["statistics"]["distance_to_vggt"]["p95"],
        "volume_delta": value["statistics"]["volume_delta_fraction"],
    } for name, value in report["candidates"].items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
