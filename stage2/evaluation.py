"""Record-only held-out and geometry evaluation for Stage 2 candidates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .cameras import CameraView
from .contracts import CandidateSurface, EvaluationReport, SurfaceEvidence
from .rendering import mask_boundary, render_mesh


def _safe_quantile(values: np.ndarray, q: float) -> float | None:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.quantile(values, q)) if len(values) else None


def _weighted_mean(values: np.ndarray, weights: np.ndarray | None) -> float | None:
    values = np.asarray(values, float)
    if not len(values):
        return None
    if weights is None:
        return float(values.mean())
    weights = np.clip(np.asarray(weights, float), 0, None)
    return float(np.average(values, weights=weights)) if weights.sum() > 0 else None


def silhouette_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float | None]:
    predicted, observed = np.asarray(predicted, bool), np.asarray(observed, bool)
    intersection = np.logical_and(predicted, observed).sum()
    union = np.logical_or(predicted, observed).sum()
    iou = float(intersection / union) if union else 1.0
    try:
        from scipy.ndimage import distance_transform_edt
        pb, ob = mask_boundary(predicted), mask_boundary(observed)
        d_ob = distance_transform_edt(~ob)
        d_pb = distance_transform_edt(~pb)
        distances = np.r_[d_ob[pb], d_pb[ob]]
        boundary = float(np.mean(distances)) if len(distances) else 0.0
    except ImportError:
        boundary = None
    return {"silhouette_iou": iou, "boundary_distance_px": boundary}


def depth_metrics(predicted: np.ndarray, observed: np.ndarray,
                  confidence: np.ndarray | None = None) -> dict[str, float | None]:
    predicted, observed = np.asarray(predicted, float), np.asarray(observed, float)
    valid = np.isfinite(predicted) & np.isfinite(observed) & (predicted > 0) & (observed > 0)
    if confidence is not None:
        confidence = np.asarray(confidence, float)
        valid &= confidence > 0
    residual = np.abs(predicted[valid] - observed[valid])
    weights = np.asarray(confidence, float)[valid] if confidence is not None else None
    return {
        "depth_valid_fraction": float(valid.mean()),
        "depth_abs_p50": _safe_quantile(residual, 0.5),
        "depth_abs_p95": _safe_quantile(residual, 0.95),
        "depth_abs_confidence_weighted_mean": _weighted_mean(residual, weights),
    }


def normal_metrics(predicted: np.ndarray, observed: np.ndarray,
                   confidence: np.ndarray | None = None) -> dict[str, float | None]:
    p, o = np.asarray(predicted, float), np.asarray(observed, float)
    pn, on = np.linalg.norm(p, axis=-1), np.linalg.norm(o, axis=-1)
    valid = np.isfinite(p).all(-1) & np.isfinite(o).all(-1) & (pn > 1e-8) & (on > 1e-8)
    if confidence is not None:
        valid &= np.asarray(confidence) > 0
    dots = np.sum(p[valid] * o[valid], axis=-1) / (pn[valid] * on[valid])
    angles = np.degrees(np.arccos(np.clip(np.abs(dots), 0, 1)))
    weights = np.asarray(confidence, float)[valid] if confidence is not None else None
    return {"normal_angle_p50_deg": _safe_quantile(angles, 0.5),
            "normal_angle_p95_deg": _safe_quantile(angles, 0.95),
            "normal_angle_confidence_weighted_mean_deg": _weighted_mean(angles, weights)}


def symmetric_surface_distance(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    from scipy.spatial import cKDTree
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(a) or not len(b):
        return {"chamfer": None, "surface_error_p50": None, "surface_error_p95": None}
    da = cKDTree(b).query(a, workers=-1)[0]
    db = cKDTree(a).query(b, workers=-1)[0]
    both = np.r_[da, db]
    return {"chamfer": float(da.mean() + db.mean()),
            "surface_error_p50": _safe_quantile(both, 0.5),
            "surface_error_p95": _safe_quantile(both, 0.95)}


def repair_delta(before, after) -> dict[str, float | None]:
    a0, a1 = float(before.area), float(after.area)
    v0, v1 = abs(float(before.volume)), abs(float(after.volume))
    return {
        "repair_area_delta_fraction": abs(a1 - a0) / max(a0, 1e-12),
        "repair_volume_delta_fraction": abs(v1 - v0) / max(v0, 1e-12),
    }


def mesh_integrity(mesh) -> dict[str, Any]:
    result = {
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": int(len(mesh.split(only_watertight=False))),
        "area": float(mesh.area),
        "volume": abs(float(mesh.volume)),
        "self_intersections": "unchecked",
    }
    try:
        result["boundary_entities"] = int(len(mesh.outline().entities))
    except Exception:
        result["boundary_entities"] = None
    return result


def evidence_movement(before: np.ndarray, after: np.ndarray,
                      evidence: SurfaceEvidence) -> dict[str, float | None]:
    evidence.validate()
    before, after = np.asarray(before, float), np.asarray(after, float)
    if before.shape != after.shape or before.shape != evidence.positions.shape:
        raise ValueError("movement arrays must align with evidence samples")
    distance = np.linalg.norm(after - before, axis=1)
    prior = evidence.confidence_class.astype(str) == "prior_only"
    measured = ~prior
    return {
        "prior_only_motion_mean": float(distance[prior].mean()) if prior.any() else 0.0,
        "prior_only_motion_p95": _safe_quantile(distance[prior], 0.95),
        "measured_motion_mean": float(distance[measured].mean()) if measured.any() else 0.0,
        "measured_motion_p95": _safe_quantile(distance[measured], 0.95),
    }


def evaluate_candidate(candidate: CandidateSurface, job_dir: str | Path,
                       held_out: dict[str, dict[str, Any]],
                       evidence: SurfaceEvidence | None = None,
                       reference_points: np.ndarray | None = None,
                       baseline_vertices: np.ndarray | None = None) -> EvaluationReport:
    """Evaluate without applying thresholds.  ``held_out`` values contain a
    CameraView (or dict), silhouette, and optional depth/normals/confidence.
    """
    import trimesh

    candidate.validate(Path(job_dir))
    mesh = trimesh.load(Path(job_dir) / candidate.geometry_path, force="mesh", process=False)
    per_view = {}
    for name, data in held_out.items():
        camera = data["camera"]
        if not isinstance(camera, CameraView):
            camera = CameraView.from_dict(camera)
        render = render_mesh(mesh.vertices, mesh.faces, camera)
        metrics = silhouette_metrics(render.silhouette, data["silhouette"])
        if data.get("depth") is not None:
            metrics.update(depth_metrics(render.depth, data["depth"], data.get("confidence")))
        if data.get("normals") is not None:
            metrics.update(normal_metrics(render.normals, data["normals"], data.get("confidence")))
        per_view[name] = metrics
    metrics: dict[str, Any] = {"held_out": per_view, "print_integrity": mesh_integrity(mesh)}
    if evidence is not None:
        evidence.validate()
        classes, counts = np.unique(evidence.confidence_class.astype(str), return_counts=True)
        metrics["evidence_coverage"] = {k: float(v / len(evidence.sample_ids))
                                        for k, v in zip(classes, counts)}
        if baseline_vertices is not None:
            metrics["movement"] = evidence_movement(baseline_vertices, mesh.vertices, evidence)
    if reference_points is not None:
        samples, _ = trimesh.sample.sample_surface(mesh, min(100_000, max(10_000, len(mesh.faces))))
        metrics["ground_truth"] = symmetric_surface_distance(samples, reference_points)
    return EvaluationReport(candidate.candidate_id or "", metrics=metrics).validate()
