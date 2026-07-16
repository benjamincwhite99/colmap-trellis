"""Bounded low-frequency embedded-graph alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LocalAlignmentResult:
    vertices: np.ndarray
    displacement: np.ndarray
    node_positions: np.ndarray
    node_translations: np.ndarray
    diagnostics: dict


def _farthest_nodes(points: np.ndarray, count: int) -> np.ndarray:
    center = points.mean(0)
    selected = [int(np.argmax(np.linalg.norm(points - center, axis=1)))]
    distance = np.linalg.norm(points - points[selected[0]], axis=1)
    while len(selected) < min(count, len(points)):
        idx = int(np.argmax(distance)); selected.append(idx)
        distance = np.minimum(distance, np.linalg.norm(points - points[idx], axis=1))
    return points[selected]


def bounded_deformation_graph(vertices: np.ndarray, correspondences: np.ndarray,
                              confidence: np.ndarray, node_count: int = 128,
                              neighbours: int = 4, stiffness: float = 20.0,
                              max_motion: float = 0.01) -> LocalAlignmentResult:
    """Solve a smooth translation-only embedded graph.

    Rotations are deliberately excluded in this first production-safe form:
    the field is a bounded low-frequency alignment, not a general non-rigid
    warp capable of consuming high-frequency detail.
    """
    from scipy.sparse import coo_matrix, eye, kron, vstack
    from scipy.sparse.linalg import lsqr
    from scipy.spatial import cKDTree

    vertices = np.asarray(vertices, float)
    target = np.asarray(correspondences, float)
    confidence = np.clip(np.asarray(confidence, float), 0, 1)
    if target.shape != vertices.shape or confidence.shape != (len(vertices),):
        raise ValueError("local alignment arrays do not align")
    nodes = _farthest_nodes(vertices[confidence > 0] if np.any(confidence > 0) else vertices, node_count)
    distance, ids = cKDTree(nodes).query(vertices, k=min(neighbours, len(nodes)), workers=-1)
    if ids.ndim == 1:
        ids, distance = ids[:, None], distance[:, None]
    sigma = max(float(np.median(distance[:, -1])), 1e-8)
    weights = np.exp(-(distance / sigma) ** 2)
    weights /= weights.sum(1, keepdims=True)
    row = np.repeat(np.arange(len(vertices)), ids.shape[1])
    blend = coo_matrix((weights.ravel(), (row, ids.ravel())), shape=(len(vertices), len(nodes))).tocsr()

    # Undirected kNN graph gives the ARAP-like translation smoothness term.
    _, near = cKDTree(nodes).query(nodes, k=min(5, len(nodes)), workers=-1)
    edge_set = {(min(i, int(j)), max(i, int(j))) for i, js in enumerate(np.atleast_2d(near))
                for j in np.atleast_1d(js)[1:] if int(j) != i}
    erow, ecol, evals = [], [], []
    for ri, (a, b) in enumerate(sorted(edge_set)):
        erow += [ri, ri]; ecol += [a, b]; evals += [1.0, -1.0]
    graph = coo_matrix((evals, (erow, ecol)), shape=(len(edge_set), len(nodes))).tocsr()
    data_weight = np.sqrt(confidence)
    data = blend.multiply(data_weight[:, None])
    system = vstack([data, np.sqrt(stiffness) * graph, 1e-4 * eye(len(nodes))]).tocsr()
    residual = (target - vertices) * data_weight[:, None]
    rhs = np.vstack([residual, np.zeros((graph.shape[0] + len(nodes), 3))])
    translations = np.column_stack([lsqr(system, rhs[:, axis], atol=1e-9, btol=1e-9)[0]
                                    for axis in range(3)])
    length = np.linalg.norm(translations, axis=1)
    translations *= np.minimum(1.0, max_motion / np.maximum(length, 1e-12))[:, None]
    displacement = blend @ translations
    return LocalAlignmentResult(vertices + displacement, displacement, nodes, translations,
                                {"nodes": len(nodes), "edges": len(edge_set),
                                 "motion_max": float(np.linalg.norm(displacement, axis=1).max()),
                                 "motion_mean": float(np.linalg.norm(displacement, axis=1).mean()),
                                 "stiffness": stiffness, "max_motion": max_motion})
