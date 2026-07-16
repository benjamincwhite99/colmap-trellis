"""Confidence-weighted coarse-to-fine constrained surface fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FitScale:
    data_weight: float
    differential_weight: float
    laplacian_weight: float
    max_displacement: float
    iterations: int = 5


@dataclass
class SurfaceFitResult:
    vertices: np.ndarray
    layers: list[np.ndarray]
    diagnostics: list[dict]


def vertex_laplacian(n_vertices: int, faces: np.ndarray):
    from scipy.sparse import coo_matrix, diags
    faces = np.asarray(faces, int)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    adjacency = coo_matrix((np.ones(2 * len(edges)),
                            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                           shape=(n_vertices, n_vertices)).tocsr()
    degree = np.asarray(adjacency.sum(1)).ravel()
    return diags(degree) - adjacency


def _huber_weights(residual: np.ndarray, delta: float) -> np.ndarray:
    absolute = np.abs(residual)
    return np.where(absolute <= delta, 1.0, delta / np.maximum(absolute, 1e-12))


def fit_surface(vertices: np.ndarray, faces: np.ndarray, measured_points: np.ndarray,
                measured_normals: np.ndarray, confidence: np.ndarray,
                scales: list[FitScale], silhouette_targets: np.ndarray | None = None,
                silhouette_weight: np.ndarray | None = None) -> SurfaceFitResult:
    """Fit one measured point/normal candidate per target vertex.

    Correspondence search remains an upstream responsibility so confidence,
    visibility and far-side gates cannot be bypassed inside the optimizer.
    """
    from scipy.sparse import diags, eye, kron, vstack
    from scipy.sparse.linalg import lsqr

    base = np.asarray(vertices, float)
    current = base.copy()
    points, normals = np.asarray(measured_points, float), np.asarray(measured_normals, float)
    confidence = np.clip(np.asarray(confidence, float), 0, 1)
    if points.shape != base.shape or normals.shape != base.shape or confidence.shape != (len(base),):
        raise ValueError("surface fitting arrays do not align")
    if silhouette_targets is not None:
        target = np.asarray(silhouette_targets, float)
        if target.shape != base.shape:
            raise ValueError("silhouette targets must align with surface vertices")
        if silhouette_weight is None or np.asarray(silhouette_weight).shape != (len(base),):
            raise ValueError("silhouette targets require one weight per vertex")
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    lap = vertex_laplacian(len(base), faces)
    lap3 = kron(lap, eye(3), format="csr")
    identity = eye(3 * len(base), format="csr")
    layers, diagnostics = [], []
    for scale_index, scale in enumerate(scales):
        before = current.copy()
        objective = []
        for iteration in range(scale.iterations):
            signed = np.sum((points - current) * normals, axis=1)
            finite = np.isfinite(points).all(1) & np.isfinite(normals).all(1) & (confidence > 0)
            delta = max(float(np.median(np.abs(signed[finite]))) if finite.any() else 0, 1e-8)
            robust = _huber_weights(signed, delta)
            weight = np.sqrt(confidence * robust * scale.data_weight)
            # Each point-to-plane equation is n_i dot d_i = signed_i.
            rows = np.repeat(np.arange(len(base)), 3)
            cols = np.arange(3 * len(base))
            from scipy.sparse import coo_matrix
            data = coo_matrix(((normals * weight[:, None]).ravel(), (rows, cols)),
                              shape=(len(base), 3 * len(base))).tocsr()
            rhs = signed * weight
            systems = [data, np.sqrt(scale.differential_weight) * identity,
                       np.sqrt(scale.laplacian_weight) * lap3]
            targets = [rhs, np.zeros(3 * len(base)), np.zeros(3 * len(base))]
            if silhouette_targets is not None:
                target = np.asarray(silhouette_targets, float)
                sw = np.sqrt(np.asarray(silhouette_weight, float))
                systems.append(diags(np.repeat(sw, 3)))
                targets.append(((target - current) * sw[:, None]).ravel())
            system = vstack(systems).tocsr()
            solution = lsqr(system, np.concatenate(targets), atol=1e-8, btol=1e-8, iter_lim=500)[0]
            update = solution.reshape(-1, 3)
            length = np.linalg.norm(update, axis=1)
            update *= np.minimum(1.0, scale.max_displacement / np.maximum(length, 1e-12))[:, None]
            update[~finite] = 0
            current += update
            value = float(np.sum(confidence * _huber_weights(signed, delta) * signed**2))
            objective.append(value)
            if np.linalg.norm(update, axis=1).max(initial=0) < 1e-8:
                break
        layer = current - before
        layers.append(layer)
        diagnostics.append({"scale": scale_index, "iterations": len(objective),
                            "objective": objective,
                            "motion_mean": float(np.linalg.norm(layer, axis=1).mean()),
                            "motion_max": float(np.linalg.norm(layer, axis=1).max(initial=0))})
    return SurfaceFitResult(current, layers, diagnostics)


def symmetric_correspondence_mask(target_points: np.ndarray, source_points: np.ndarray,
                                  max_distance: float) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree
    target, source = np.asarray(target_points, float), np.asarray(source_points, float)
    distance, source_idx = cKDTree(source).query(target, workers=-1)
    _, target_idx = cKDTree(target).query(source, workers=-1)
    mutual = np.arange(len(target)) == target_idx[source_idx]
    return mutual & (distance <= max_distance), source_idx
