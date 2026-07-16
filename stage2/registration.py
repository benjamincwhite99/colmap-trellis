"""Deterministic robust global similarity registration."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

from .contracts import CoordinateFrame, TransformRecord


@dataclass
class RegistrationResult:
    transform: TransformRecord
    diagnostics: dict
    ambiguous: bool


def area_centroid(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = np.asarray(vertices)[np.asarray(faces, int)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    centers = tri.mean(axis=1)
    return np.average(centers, axis=0, weights=area) if area.sum() > 0 else np.asarray(vertices).mean(0)


def sample_surface(vertices: np.ndarray, faces: np.ndarray, n: int, seed: int = 0,
                   vertex_confidence: np.ndarray | None = None) -> np.ndarray:
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, int)
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    if area.sum() <= 0:
        raise ValueError("mesh has no positive-area faces")
    probability = area.copy()
    if vertex_confidence is not None:
        confidence = np.asarray(vertex_confidence, float)
        if confidence.shape != (len(vertices),):
            raise ValueError("source confidence must have one value per vertex")
        if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
            raise ValueError("source confidence must be finite and in [0,1]")
        probability *= confidence[faces].mean(axis=1)
        if probability.sum() <= 0:
            raise ValueError("source confidence excludes every positive-area face")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(faces), size=n, replace=True, p=probability / probability.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    selected = tri[chosen]
    return selected[:, 0] + u[:, None] * (selected[:, 1] - selected[:, 0]) + v[:, None] * (selected[:, 2] - selected[:, 0])


def _normalize(points: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    center = points.mean(0)
    diag = np.linalg.norm(np.ptp(points, axis=0))
    scale = 1.0 / diag if diag > 0 else 1.0
    return (points - center) * scale, scale, center


def _axes(points: np.ndarray) -> np.ndarray:
    _, vec = np.linalg.eigh(np.cov((points - points.mean(0)).T))
    return vec[:, ::-1]


def _proper_axis_hypotheses(src_axes: np.ndarray, dst_axes: np.ndarray):
    for perm in permutations(range(3)):
        p = np.eye(3)[:, perm]
        for signs in product((-1.0, 1.0), repeat=3):
            r = dst_axes @ p @ np.diag(signs) @ src_axes.T
            if np.linalg.det(r) > 0.999:
                yield r


def _umeyama(src: np.ndarray, dst: np.ndarray, weights: np.ndarray, with_scale: bool) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, float), 0)
    weights /= max(weights.sum(), 1e-12)
    sm, dm = np.sum(src * weights[:, None], 0), np.sum(dst * weights[:, None], 0)
    s0, d0 = src - sm, dst - dm
    cov = (d0 * weights[:, None]).T @ s0
    u, singular, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    sign[-1] = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag(sign) @ vt
    scale = (np.sum(singular * sign) /
             max(np.sum(weights * np.sum(s0 * s0, axis=1)), 1e-12)) if with_scale else 1.0
    t = dm - scale * (r @ sm)
    result = np.eye(4)
    result[:3, :3] = scale * r
    result[:3, 3] = t
    return result


def _apply(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def register_corresponding_points(source: np.ndarray, target: np.ndarray,
                                  source_frame: CoordinateFrame,
                                  target_frame: CoordinateFrame,
                                  robust_iterations: int = 4) -> RegistrationResult:
    """Fit a robust similarity when source/target observations correspond."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("corresponding registration points must be aligned n x 3 arrays")
    if len(source) < 3 or not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("corresponding registration needs at least three finite pairs")
    weights = np.ones(len(source), float)
    matrix = np.eye(4)
    history = []
    for iteration in range(max(1, robust_iterations)):
        matrix = _umeyama(source, target, weights, with_scale=True)
        residual = np.linalg.norm(_apply(source, matrix) - target, axis=1)
        scale = max(float(np.median(residual)), 1e-9)
        weights = 1.0 / (1.0 + (residual / (2.5 * scale)) ** 2)
        history.append({"iteration": iteration, "median": float(np.median(residual)),
                        "p95": float(np.quantile(residual, 0.95))})
    residual = np.linalg.norm(_apply(source, matrix) - target, axis=1)
    target_diagonal = max(float(np.linalg.norm(np.ptp(target, axis=0))), 1e-9)
    p95_relative = float(np.quantile(residual, 0.95) / target_diagonal)
    record = TransformRecord(
        source_frame, target_frame, matrix.tolist(),
        "robust_corresponding_camera_centers",
        residuals={"median": float(np.median(residual)),
                   "p95": float(np.quantile(residual, 0.95)),
                   "p95_relative_to_target_diagonal": p95_relative},
        uncertainty=p95_relative,
    ).validate()
    return RegistrationResult(record, {"pairs": len(source), "iterations": history,
                                       "target_diagonal": target_diagonal},
                              ambiguous=False)


def _symmetric_trimmed(src: np.ndarray, dst: np.ndarray, transform: np.ndarray,
                       trim: float = 0.8) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree
    moved = _apply(src, transform)
    dst_tree, src_tree = cKDTree(dst), cKDTree(moved)
    ds, ids = dst_tree.query(moved, workers=-1)
    dd, _ = src_tree.query(dst, workers=-1)
    cutoff = np.quantile(np.r_[ds, dd], trim)
    keep = ds <= cutoff
    score = float(np.mean(np.r_[ds[keep] ** 2, dd[dd <= cutoff] ** 2]))
    return score, moved[keep], dst[ids[keep]], ds[keep]


def register_similarity(source_vertices: np.ndarray, source_faces: np.ndarray,
                        target_vertices: np.ndarray, target_faces: np.ndarray,
                        source_confidence: np.ndarray | None = None,
                        samples: int = 40_000, seed: int = 0,
                        ambiguity_ratio: float = 1.01,
                        source_frame: CoordinateFrame = CoordinateFrame.COLMAP_WORLD,
                        target_frame: CoordinateFrame = CoordinateFrame.RECONVIAGEN_NATIVE) -> RegistrationResult:
    src = sample_surface(source_vertices, source_faces, samples, seed, source_confidence)
    dst = sample_surface(target_vertices, target_faces, samples, seed + 1)
    sn, ss, sc = _normalize(src)
    dn, ds, dc = _normalize(dst)
    scores = []
    for r in _proper_axis_hypotheses(_axes(sn), _axes(dn)):
        t = np.eye(4)
        t[:3, :3] = r
        score, _, _, _ = _symmetric_trimmed(sn, dn, t)
        scores.append((score, t))
    scores.sort(key=lambda item: item[0])
    candidates = []
    for coarse_score, initial in scores[:6]:
        t = initial
        stages = []
        for iteration, (with_scale, trim) in enumerate(((True, 0.7), (False, 0.8), (False, 0.9))):
            score, matched_src, matched_dst, dist = _symmetric_trimmed(sn, dn, t, trim)
            robust = 1.0 / (1.0 + (dist / max(np.median(dist), 1e-8)) ** 2)
            delta = _umeyama(matched_src, matched_dst, robust, with_scale)
            t = delta @ t
            stages.append({"iteration": iteration, "score": score, "matches": len(dist)})
        final_score, _, _, _ = _symmetric_trimmed(sn, dn, t, 0.9)
        candidates.append((final_score, t, coarse_score, stages))
    candidates.sort(key=lambda item: item[0])
    best, second = candidates[0], candidates[1]
    ambiguous = second[0] <= best[0] * ambiguity_ratio

    source_to_norm = np.eye(4)
    source_to_norm[:3, :3] *= ss
    source_to_norm[:3, 3] = -ss * sc
    norm_to_target = np.eye(4)
    norm_to_target[:3, :3] /= ds
    norm_to_target[:3, 3] = dc
    total = norm_to_target @ best[1] @ source_to_norm
    record = TransformRecord(
        source_frame, target_frame,
        total.tolist(), "area_pca_24+symmetric_trimmed_icp",
        residuals={"trimmed_mse_normalized": best[0], "second_best_mse": second[0]},
        uncertainty=float(second[0] / max(best[0], 1e-12) - 1.0),
    ).validate()
    return RegistrationResult(record, {"hypotheses": len(scores), "stages": best[3],
                                       "best_score": best[0], "second_score": second[0]}, ambiguous)
