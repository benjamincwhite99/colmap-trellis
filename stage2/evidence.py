"""Surface evidence aggregation and confidence utilities."""

from __future__ import annotations

import numpy as np

from .contracts import ConfidenceClass, CoordinateFrame, FrequencyBand, SurfaceEvidence


def robust_confidence(support_count: np.ndarray, depth_dispersion: np.ndarray,
                      normal_dispersion: np.ndarray, mask_boundary_confidence: np.ndarray,
                      appearance_stability: np.ndarray, projected_footprint: np.ndarray) -> np.ndarray:
    """Transparent baseline combination; raw channels remain authoritative.

    This is intentionally monotone and parameter-free.  Benchmark-calibrated
    consumers may replace it, but no source channel is discarded.
    """
    support = 1.0 - np.exp(-np.asarray(support_count, float) / 3.0)
    depth = 1.0 / (1.0 + np.maximum(np.asarray(depth_dispersion, float), 0))
    normal = np.clip(1.0 - np.asarray(normal_dispersion, float) / np.pi, 0, 1)
    footprint = np.clip(np.asarray(projected_footprint, float), 0, 1)
    boundary = np.clip(np.asarray(mask_boundary_confidence, float), 0, 1)
    appearance = np.clip(np.asarray(appearance_stability, float), 0, 1)
    return np.clip(support * depth * normal * np.sqrt(footprint * boundary * appearance), 0, 1)


def aggregate_to_samples(sample_positions: np.ndarray, sample_normals: np.ndarray,
                         observations: list[dict], max_distance: float,
                         estimator_id: str = "colmap") -> SurfaceEvidence:
    from scipy.spatial import cKDTree

    positions = np.asarray(sample_positions, float)
    normals = np.asarray(sample_normals, float)
    n = len(positions)
    assigned: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    all_pos, all_normals, all_views = [], [], []
    for oi, obs in enumerate(observations):
        op = np.asarray(obs["positions"], float)
        on = np.asarray(obs["normals"], float)
        dist, idx = cKDTree(positions).query(op, workers=-1)
        for pi in np.flatnonzero(dist <= max_distance):
            assigned[int(idx[pi])].append((oi, int(pi)))
        all_pos.append(op)
        all_normals.append(on)
        all_views.append(obs)
    support_count = np.zeros(n, np.int32)
    depth_dispersion = np.full(n, np.inf)
    normal_dispersion = np.full(n, np.pi)
    projected = np.zeros(n)
    boundary = np.ones(n)
    track_len = np.zeros(n)
    reproj = np.full(n, np.inf)
    appearance = np.ones(n)
    offsets, view_ids = [0], []
    for si, refs in enumerate(assigned):
        points, ns, views = [], [], set()
        footprints, boundaries, tracks, errors, appearances = [], [], [], [], []
        for oi, pi in refs:
            obs = all_views[oi]
            points.append(all_pos[oi][pi])
            ns.append(all_normals[oi][pi])
            start, stop = obs["support_view_offsets"][pi:pi + 2]
            views.update(int(x) for x in obs["support_view_ids"][start:stop])
            for name, destination in (
                ("projected_footprint", footprints),
                ("mask_boundary_confidence", boundaries),
                ("sparse_track_length", tracks),
                ("sparse_reprojection_error", errors),
                ("appearance_stability", appearances),
            ):
                if name in obs:
                    value = np.asarray(obs[name])[pi]
                    if np.isfinite(value):
                        destination.append(float(value))
        support_count[si] = len(views)
        view_ids.extend(sorted(views))
        offsets.append(len(view_ids))
        if points:
            points = np.asarray(points)
            ns = np.asarray(ns)
            signed = (points - positions[si]) @ normals[si]
            depth_dispersion[si] = float(np.median(np.abs(signed - np.median(signed))))
            dots = np.clip(np.abs(ns @ normals[si]), 0, 1)
            normal_dispersion[si] = float(np.median(np.arccos(dots)))
            projected[si] = (float(np.median(footprints)) if footprints
                             else min(1.0, len(points) / 4.0))
            boundary[si] = float(np.median(boundaries)) if boundaries else 1.0
            track_len[si] = float(np.max(tracks)) if tracks else 0.0
            reproj[si] = float(np.median(errors)) if errors else np.inf
            appearance[si] = float(np.median(appearances)) if appearances else 1.0
    confidence = robust_confidence(support_count, depth_dispersion, normal_dispersion,
                                   boundary, appearance, projected)
    classes = np.full(n, ConfidenceClass.PRIOR_ONLY.value, dtype="U20")
    classes[(support_count > 0) & (confidence < 0.5)] = ConfidenceClass.MEASURED_LOW.value
    classes[confidence >= 0.5] = ConfidenceClass.MEASURED_HIGH.value
    return SurfaceEvidence(
        np.arange(n), positions, normals, support_count, depth_dispersion, normal_dispersion,
        projected, boundary, track_len, reproj, appearance, confidence, classes,
        np.full(n, FrequencyBand.MID.value, dtype="U10"),
        np.full(n, estimator_id, dtype="U32"), np.full(n, "full", dtype="U16"),
        np.asarray(offsets), np.asarray(view_ids), frame=CoordinateFrame.COLMAP_WORLD,
    ).validate()


def confidence_coverage(evidence: SurfaceEvidence, high_threshold: float = 0.5) -> dict[str, float]:
    evidence.validate()
    high = evidence.confidence >= high_threshold
    measured = evidence.support_count > 0
    return {
        "measured_high": float(high.mean()),
        "measured_low": float((measured & ~high).mean()),
        "prior_only": float((~measured).mean()),
    }
