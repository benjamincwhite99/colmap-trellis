"""Per-surface-patch view quality table."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cameras import CameraView
from .rendering import render_mesh


@dataclass
class PatchViewTable:
    patch_ids: np.ndarray
    frame_names: list[str]
    visible_area: np.ndarray
    projected_pixels: np.ndarray
    incidence: np.ndarray
    sharpness: np.ndarray
    compression_quality: np.ndarray
    mask_confidence: np.ndarray
    exposure_stability: np.ndarray

    def reliable_scores(self) -> np.ndarray:
        channels = [self.projected_pixels, self.incidence, self.sharpness,
                    self.compression_quality, self.mask_confidence, self.exposure_stability]
        normalized = []
        for channel in channels:
            value = np.asarray(channel, float)
            scale = np.nanpercentile(value, 95, axis=0, keepdims=True)
            normalized.append(np.clip(np.divide(value, scale, out=np.zeros_like(value),
                                                where=scale > 1e-12), 0, 1))
        return np.asarray(self.visible_area, float) * np.prod(normalized, axis=0) ** (1 / len(normalized))


def spatial_patches(mesh, patch_count: int, seed: int = 0) -> np.ndarray:
    from scipy.cluster.vq import kmeans2
    centers = np.asarray(mesh.triangles_center, float)
    normals = np.asarray(mesh.face_normals, float)
    scale = max(float(np.linalg.norm(mesh.extents)), 1e-12)
    features = np.c_[centers / scale, normals]
    _, labels = kmeans2(features, min(patch_count, len(centers)), minit="++", seed=seed)
    return labels.astype(np.int32)


def build_view_table(mesh, face_patch_ids: np.ndarray, cameras: dict[str, CameraView],
                     frame_quality: dict[str, dict]) -> PatchViewTable:
    face_patch_ids = np.asarray(face_patch_ids, int)
    patch_ids = np.unique(face_patch_ids)
    shape = (len(cameras), len(patch_ids))
    arrays = {name: np.zeros(shape) for name in
              ("visible_area", "projected_pixels", "incidence", "sharpness",
               "compression_quality", "mask_confidence", "exposure_stability")}
    names = sorted(cameras)
    face_area = np.asarray(mesh.area_faces, float)
    for vi, name in enumerate(names):
        camera = cameras[name]
        render = render_mesh(mesh.vertices, mesh.faces, camera, backface_cull=True)
        visible_faces, pixels = np.unique(render.face_id[render.face_id >= 0], return_counts=True)
        quality = frame_quality.get(name, {})
        view = camera.center
        directions = view - np.asarray(mesh.triangles_center)[visible_faces]
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
        cos = np.clip(np.sum(np.asarray(mesh.face_normals)[visible_faces] * directions, axis=1), 0, 1)
        for face, pixel_count, incidence in zip(visible_faces, pixels, cos):
            pi = int(np.searchsorted(patch_ids, face_patch_ids[face]))
            arrays["visible_area"][vi, pi] += face_area[face]
            arrays["projected_pixels"][vi, pi] += pixel_count
            arrays["incidence"][vi, pi] = max(arrays["incidence"][vi, pi], incidence)
        visible = arrays["visible_area"][vi] > 0
        arrays["sharpness"][vi, visible] = quality.get("sharpness", 0)
        arrays["compression_quality"][vi, visible] = 1 / (1 + quality.get("blockiness", 0))
        arrays["mask_confidence"][vi, visible] = quality.get("mask_confidence", 1)
        arrays["exposure_stability"][vi, visible] = quality.get("exposure_stability", 1)
    return PatchViewTable(patch_ids, names, **arrays)
