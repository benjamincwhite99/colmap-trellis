"""Evidence-driven topology allocation at a fixed triangle budget."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AdaptiveMeshResult:
    mesh: object
    parent_face: np.ndarray
    diagnostics: dict


def face_scores(mesh, vertex_confidence: np.ndarray, fitting_residual: np.ndarray,
                projected_sampling: np.ndarray, silhouette_complexity: np.ndarray) -> np.ndarray:
    faces = np.asarray(mesh.faces, int)
    confidence = np.asarray(vertex_confidence, float)[faces].mean(1)
    residual = np.asarray(fitting_residual, float)[faces].mean(1)
    sampling = np.asarray(projected_sampling, float)[faces].mean(1)
    silhouette = np.asarray(silhouette_complexity, float)[faces].mean(1)
    curvature = np.zeros(len(faces))
    if len(mesh.face_adjacency):
        for pair, angle in zip(mesh.face_adjacency, mesh.face_adjacency_angles):
            curvature[pair] = np.maximum(curvature[pair], angle)
    return confidence * (residual + sampling + curvature + silhouette)


def adaptive_subdivide(mesh, scores: np.ndarray, triangle_budget: int,
                       max_rounds: int = 4) -> AdaptiveMeshResult:
    import trimesh
    result = mesh.copy()
    parent = np.arange(len(result.faces), dtype=np.int64)
    rounds = []
    current_scores = np.asarray(scores, float)
    for round_index in range(max_rounds):
        remaining = triangle_budget - len(result.faces)
        if remaining < 3 or not np.any(current_scores > 0):
            break
        # Subdividing one face adds three faces; spend exactly within budget.
        count = min(remaining // 3, max(1, len(result.faces) // 8))
        selected = np.argsort(current_scores)[-count:]
        face_mask = np.zeros(len(result.faces), dtype=bool)
        face_mask[selected] = True
        # Trimesh 4.x returns a dict for return_index while older releases
        # returned an array.  The output contract itself is stable: untouched
        # faces first, followed by four children per selected face in original
        # face order.  Build the provenance array directly from that contract.
        vertices, faces = trimesh.remesh.subdivide(
            result.vertices, result.faces, face_index=selected, return_index=False)
        selected_order = np.flatnonzero(face_mask)
        new_parent = np.r_[parent[~face_mask], np.repeat(parent[selected_order], 4)]
        result = trimesh.Trimesh(vertices, faces, process=False)
        parent = new_parent
        current_scores = np.asarray(scores)[parent]
        rounds.append({"round": round_index, "selected": len(selected), "triangles": len(faces)})
    if len(result.faces) > triangle_budget:
        result = result.simplify_quadric_decimation(face_count=triangle_budget)
        parent = np.full(len(result.faces), -1, dtype=np.int64)  # evidence must be reprojected
    return AdaptiveMeshResult(result, parent, {"rounds": rounds,
                                               "triangle_budget": triangle_budget,
                                               "triangles": len(result.faces),
                                               "evidence_reprojection_required": True})
