"""Route observable surface patches to the cheapest useful depth witness."""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class RouterThresholds:
    minimum_view_support: int = 3
    minimum_mask_confidence: float = 0.5
    da3_confident: float = 0.65
    da3_variance_max: float = 0.01
    disagreement_for_casdiff: float = 0.005
    high_value_quantile: float = 0.75
    minimum_patch_faces: int = 8
    maximum_patches_per_backend: int = 24


def route_faces(view_support: np.ndarray, mask_confidence: np.ndarray,
                da3_confidence: np.ndarray, da3_variance: np.ndarray,
                high_value_score: np.ndarray, estimator_disagreement: np.ndarray,
                thresholds: RouterThresholds = RouterThresholds()) -> np.ndarray:
    arrays = [np.asarray(value) for value in (
        view_support, mask_confidence, da3_confidence, da3_variance,
        high_value_score, estimator_disagreement)]
    if len({value.shape for value in arrays}) != 1 or arrays[0].ndim != 1:
        raise ValueError("uncertainty-router face arrays do not align")
    support, mask, da3_conf, variance, value, disagreement = arrays
    finite = np.isfinite(np.c_[mask, da3_conf, variance, value, disagreement]).all(1)
    observable = finite & (support >= thresholds.minimum_view_support) & \
        (mask >= thresholds.minimum_mask_confidence)
    labels = np.full(len(support), "prior_only", dtype="U16")
    da3_ok = observable & (da3_conf >= thresholds.da3_confident) & \
        (variance <= thresholds.da3_variance_max)
    labels[da3_ok] = "da3"
    value_threshold = (np.quantile(value[observable], thresholds.high_value_quantile)
                       if observable.any() else np.inf)
    cumvs = observable & (value >= value_threshold)
    labels[cumvs] = "cumvs"
    casdiff = observable & (disagreement >= thresholds.disagreement_for_casdiff)
    labels[casdiff] = "casdiff"
    return labels


def connected_patches(mesh, labels: np.ndarray,
                      thresholds: RouterThresholds = RouterThresholds()) -> list[dict]:
    labels = np.asarray(labels).astype(str)
    if labels.shape != (len(mesh.faces),):
        raise ValueError("router labels must align with mesh faces")
    adjacency = np.asarray(mesh.face_adjacency, int)
    result = []
    for backend in ("cumvs", "casdiff"):
        selected = np.flatnonzero(labels == backend)
        if not len(selected):
            continue
        local = {int(face): index for index, face in enumerate(selected)}
        rows, cols = [], []
        for left, right in adjacency:
            if int(left) in local and int(right) in local:
                rows += [local[int(left)], local[int(right)]]
                cols += [local[int(right)], local[int(left)]]
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)),
                           shape=(len(selected), len(selected))).tocsr()
        count, components = connected_components(graph, directed=False)
        patches = []
        for component in range(count):
            faces = selected[components == component]
            if len(faces) < thresholds.minimum_patch_faces:
                continue
            vertices = np.unique(np.asarray(mesh.faces)[faces].ravel())
            patches.append({"backend": backend, "face_ids": faces.tolist(),
                            "vertex_ids": vertices.tolist(), "faces": int(len(faces))})
        patches.sort(key=lambda item: item["faces"], reverse=True)
        result.extend(patches[:thresholds.maximum_patches_per_backend])
    for index, patch in enumerate(result):
        patch["patch_id"] = f"patch_{index:04d}_{patch['backend']}"
    return result


def routing_report(labels: np.ndarray, patches: list[dict],
                   thresholds: RouterThresholds) -> dict:
    labels = np.asarray(labels).astype(str)
    unique, counts = np.unique(labels, return_counts=True)
    return {"face_routes": {str(k): int(v) for k, v in zip(unique, counts)},
            "patches": patches, "thresholds": asdict(thresholds),
            "assumption": ("thresholds are provisional experiment defaults and must be "
                           "calibrated from held-out benchmark geometry")}
