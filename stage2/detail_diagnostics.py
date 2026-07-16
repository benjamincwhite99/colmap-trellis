"""Record-only surface-detail diagnostics for matched hybrid ablations.

The metrics here are intentionally descriptive, not promotion gates.  They
locate the first representation step that adds roughness and quantify whether
a routed CUMVS patch changes geometry outside its declared support.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .master_sdf import SparseEvidenceSDF


ANGLE_BINS_DEGREES = np.asarray([0, 1, 2, 5, 10, 20, 45, 90, 180], float)


def _quantiles(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {key: 0.0 for key in ("median", "p90", "p95", "p99", "maximum")}
    q = np.quantile(values, [0.5, 0.9, 0.95, 0.99, 1.0])
    return {key: float(value) for key, value in
            zip(("median", "p90", "p95", "p99", "maximum"), q)}


def _face_normal_variation(mesh) -> np.ndarray:
    count = len(mesh.faces)
    result = np.zeros(count, float)
    observations = np.zeros(count, np.int32)
    adjacency = np.asarray(mesh.face_adjacency, np.int64)
    angles = np.asarray(mesh.face_adjacency_angles, float)
    if len(adjacency):
        np.add.at(result, adjacency[:, 0], angles)
        np.add.at(result, adjacency[:, 1], angles)
        np.add.at(observations, adjacency[:, 0], 1)
        np.add.at(observations, adjacency[:, 1], 1)
    return np.divide(result, observations, out=np.zeros_like(result), where=observations > 0)


def surface_statistics(mesh) -> dict[str, Any]:
    angles = np.degrees(np.asarray(mesh.face_adjacency_angles, float))
    histogram, _ = np.histogram(angles, bins=ANGLE_BINS_DEGREES)
    total = max(int(histogram.sum()), 1)
    diagonal = max(float(np.linalg.norm(mesh.extents)), 1e-12)
    edges = np.asarray(mesh.edges_unique_length, float) / diagonal
    return {
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "bbox_diagonal": diagonal,
        "normal_variation_degrees": _quantiles(angles),
        "curvature_spectrum": {
            "measure": "face-adjacency dihedral angle",
            "bin_edges_degrees": ANGLE_BINS_DEGREES.tolist(),
            "fractions": (histogram / total).tolist(),
        },
        "edge_length_fraction_of_bbox": _quantiles(edges),
    }


def _sample_rows(values: np.ndarray, maximum: int = 250_000) -> np.ndarray:
    if len(values) <= maximum:
        return values
    indices = np.sort(np.random.default_rng(0).choice(len(values), maximum, replace=False))
    return values[indices]


def deviation_statistics(reference, candidate) -> dict[str, Any]:
    """Symmetric nearest-vertex deviation, normalized by reference diagonal."""
    from scipy.spatial import cKDTree

    diagonal = max(float(np.linalg.norm(reference.extents)), 1e-12)
    reference_vertices = _sample_rows(np.asarray(reference.vertices, float))
    candidate_vertices = _sample_rows(np.asarray(candidate.vertices, float))
    candidate_to_reference = cKDTree(reference_vertices).query(
        candidate_vertices, workers=-1)[0] / diagonal
    reference_to_candidate = cKDTree(candidate_vertices).query(
        reference_vertices, workers=-1)[0] / diagonal
    return {
        "measure": "symmetric nearest sampled vertex distance",
        "units": "fraction_of_reference_bbox_diagonal",
        "candidate_to_reference": _quantiles(candidate_to_reference),
        "reference_to_candidate": _quantiles(reference_to_candidate),
        "symmetric_rms": float(np.sqrt(np.mean(np.concatenate([
            candidate_to_reference ** 2, reference_to_candidate ** 2])))),
    }


def patch_statistics(reference, candidate, patches: list[dict]) -> dict[str, Any]:
    """Compare deviation/roughness inside and outside each routed proxy patch."""
    from scipy.spatial import cKDTree

    if not patches:
        return {}
    diagonal = max(float(np.linalg.norm(reference.extents)), 1e-12)
    reference_vertices = np.asarray(reference.vertices, float)
    candidate_vertices = np.asarray(candidate.vertices, float)
    vertex_distance, nearest_vertex = cKDTree(reference_vertices).query(
        candidate_vertices, workers=-1)
    face_variation = np.degrees(_face_normal_variation(candidate))
    candidate_face_centers = np.asarray(candidate.triangles_center, float)
    nearest_face = cKDTree(np.asarray(reference.triangles_center, float)).query(
        candidate_face_centers, workers=-1)[1]
    result = {}
    reference_faces = np.asarray(reference.faces, np.int64)
    for patch in patches:
        face_ids = np.asarray(patch.get("face_ids", []), np.int64)
        face_ids = face_ids[(face_ids >= 0) & (face_ids < len(reference_faces))]
        reference_face_mask = np.zeros(len(reference.faces), bool)
        reference_face_mask[face_ids] = True
        reference_vertex_mask = np.zeros(len(reference.vertices), bool)
        if len(face_ids):
            reference_vertex_mask[np.unique(reference_faces[face_ids])] = True
        inside_vertices = reference_vertex_mask[nearest_vertex]
        inside_faces = reference_face_mask[nearest_face]

        def region(mask_vertices, mask_faces):
            distance = vertex_distance[mask_vertices] / diagonal
            variation = face_variation[mask_faces]
            return {"vertices": int(mask_vertices.sum()), "faces": int(mask_faces.sum()),
                    "deviation_fraction_of_bbox": _quantiles(distance),
                    "normal_variation_degrees": _quantiles(variation)}

        result[patch["patch_id"]] = {
            "inside": region(inside_vertices, inside_faces),
            "outside": region(~inside_vertices, ~inside_faces),
            "support_mapping": "nearest proxy vertex/face-center",
        }
    return result


def compare_candidate_to_baseline(proxy_path: Path, baseline_path: Path,
                                  candidate_path: Path,
                                  patches: list[dict]) -> dict[str, Any]:
    """Measure a source ablation against the no-source mesh by routed region."""
    import trimesh
    from scipy.spatial import cKDTree

    proxy = trimesh.load(proxy_path, force="mesh", process=False)
    baseline = trimesh.load(baseline_path, force="mesh", process=False)
    candidate = trimesh.load(candidate_path, force="mesh", process=False)
    diagonal = max(float(np.linalg.norm(proxy.extents)), 1e-12)
    candidate_vertices = np.asarray(candidate.vertices, float)
    baseline_vertices = np.asarray(baseline.vertices, float)
    proxy_vertices = np.asarray(proxy.vertices, float)
    deviation = cKDTree(baseline_vertices).query(candidate_vertices, workers=-1)[0] / diagonal
    nearest_proxy = cKDTree(proxy_vertices).query(candidate_vertices, workers=-1)[1]
    proxy_faces = np.asarray(proxy.faces, np.int64)
    selected_vertices = np.zeros(len(proxy.vertices), bool)
    per_patch = {}
    for patch in patches:
        face_ids = np.asarray(patch.get("face_ids", []), np.int64)
        face_ids = face_ids[(face_ids >= 0) & (face_ids < len(proxy_faces))]
        support = np.zeros(len(proxy.vertices), bool)
        if len(face_ids):
            support[np.unique(proxy_faces[face_ids])] = True
        selected_vertices |= support
        inside = support[nearest_proxy]
        per_patch[patch["patch_id"]] = {
            "inside_vertices": int(inside.sum()),
            "outside_vertices": int((~inside).sum()),
            "inside_deviation_fraction_of_bbox": _quantiles(deviation[inside]),
            "outside_deviation_fraction_of_bbox": _quantiles(deviation[~inside]),
        }
    inside_union = selected_vertices[nearest_proxy]
    return {
        "measure": "candidate nearest-vertex deviation from no-source baseline",
        "units": "fraction_of_proxy_bbox_diagonal",
        "overall": _quantiles(deviation),
        "selected_patch_union": {
            "inside_vertices": int(inside_union.sum()),
            "outside_vertices": int((~inside_union).sum()),
            "inside": _quantiles(deviation[inside_union]),
            "outside": _quantiles(deviation[~inside_union]),
        },
        "per_patch": per_patch,
    }


def _load_stage(name: str, path: Path):
    import trimesh

    if name.endswith("_sdf"):
        mesh, extraction = SparseEvidenceSDF.load(path).extract_authoritative()
        return mesh, extraction
    mesh = trimesh.load(path, force="mesh", process=False)
    return mesh, {"loaded_mesh": True}


def _render_clay(mesh, path: Path, title: str) -> None:
    import sys
    import trimesh

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from render_glb import render_views

    clay = mesh.copy()
    normals = np.asarray(clay.face_normals, float)
    light = np.asarray([0.35, -0.45, 0.82], float)
    light /= np.linalg.norm(light)
    diffuse = np.clip(normals @ light, 0, 1)
    # Bake neutral directional lighting into face colors.  The lightweight
    # turntable renderer has no light model of its own; uniform face color hid
    # the exact terracing these diagnostics are meant to expose.
    intensity = 0.28 + 0.70 * diffuse
    base = np.asarray([218, 212, 202], float)
    rgb = np.clip(intensity[:, None] * base[None, :], 0, 255).astype(np.uint8)
    colors = np.column_stack([rgb, np.full(len(rgb), 255, np.uint8)])
    clay.visual = trimesh.visual.ColorVisuals(
        mesh=clay, face_colors=colors)
    render_views(clay, path, title=title)


def diagnose_surfaces(paths: dict[str, Path], output_dir: Path,
                      patches: list[dict], render: bool = True) -> dict[str, Any]:
    import trimesh

    output_dir.mkdir(parents=True, exist_ok=True)
    meshes, stages = {}, {}
    for name, source in paths.items():
        mesh, extraction = _load_stage(name, Path(source))
        mesh_path = output_dir / f"{name}.ply"
        mesh.export(mesh_path)
        render_path = output_dir / f"{name}_clay.png"
        if render:
            _render_clay(mesh, render_path, name.replace("_", " "))
        meshes[name] = mesh
        stages[name] = {
            "source": str(source), "mesh": str(mesh_path),
            "clay_render": str(render_path) if render else None,
            "extraction": extraction, "statistics": surface_statistics(mesh),
        }

    final = meshes["adaptive_extract"].copy()
    stl_path = output_dir / "exported_stl_roundtrip.stl"
    final.export(stl_path)
    # STL stores independent triangle vertices.  Merge exact/near-exact copies
    # before topology and adjacency metrics so the round-trip is not falsely
    # reported as open with zero normal variation.
    stl_mesh = trimesh.load(stl_path, force="mesh", process=True)
    render_path = output_dir / "exported_stl_roundtrip_clay.png"
    if render:
        _render_clay(stl_mesh, render_path, "exported STL roundtrip")
    meshes["exported_stl_roundtrip"] = stl_mesh
    stages["exported_stl_roundtrip"] = {
        "source": str(stl_path), "mesh": str(stl_path),
        "clay_render": str(render_path) if render else None,
        "extraction": {"stl_roundtrip": True},
        "statistics": surface_statistics(stl_mesh),
    }

    reference = meshes["aligned_vggt"]
    patch_reference = meshes["coarse_proxy"]
    comparisons = {}
    previous_name = "aligned_vggt"
    for name, mesh in meshes.items():
        if name == "aligned_vggt":
            continue
        previous = meshes[previous_name]
        current_p95 = stages[name]["statistics"]["normal_variation_degrees"]["p95"]
        previous_p95 = stages[previous_name]["statistics"][
            "normal_variation_degrees"]["p95"]
        comparisons[name] = {
            "deviation_from_aligned_vggt": deviation_statistics(reference, mesh),
            "deviation_from_previous_stage": deviation_statistics(previous, mesh),
            "normal_variation_p95_delta_from_previous_degrees": float(
                current_p95 - previous_p95),
            "cumvs_patch_regions": patch_statistics(patch_reference, mesh, patches),
        }
        previous_name = name
    return {
        "status": "succeeded",
        "metrics_are_record_only": True,
        "stages": stages,
        "comparisons": comparisons,
    }
