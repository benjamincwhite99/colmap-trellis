"""Deterministic CPU mesh rasterization for held-out geometry metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cameras import CameraView


@dataclass
class RenderBuffers:
    silhouette: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    face_id: np.ndarray


def _face_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = vertices[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, norm, out=np.zeros_like(n), where=norm > 1e-12)


def render_mesh(vertices: np.ndarray, faces: np.ndarray, camera: CameraView,
                backface_cull: bool = False) -> RenderBuffers:
    """Small dependency-free z-buffer rasterizer.

    It is intended for metric rendering, not beauty rendering.  Pixel centers
    and barycentric interpolation are deterministic across platforms.
    """
    camera.validate()
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    uv, z, valid = camera.project(vertices)
    h, w = camera.height, camera.width
    depth = np.full((h, w), np.inf, dtype=np.float32)
    face_id = np.full((h, w), -1, dtype=np.int32)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    world_normals = _face_normals(vertices, faces)
    cam_normals = world_normals @ camera.world_to_camera[:3, :3].T

    for fi, ids in enumerate(faces):
        if not valid[ids].all():
            continue
        p = uv[ids]
        area = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])
        if abs(area) < 1e-10 or (backface_cull and area >= 0):
            continue
        x0 = max(0, int(np.floor(p[:, 0].min())))
        x1 = min(w - 1, int(np.ceil(p[:, 0].max())))
        y0 = max(0, int(np.floor(p[:, 1].min())))
        y1 = min(h - 1, int(np.ceil(p[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        q = np.stack([xs, ys], axis=-1)
        denom = ((p[1, 1] - p[2, 1]) * (p[0, 0] - p[2, 0]) +
                 (p[2, 0] - p[1, 0]) * (p[0, 1] - p[2, 1]))
        a = ((p[1, 1] - p[2, 1]) * (q[..., 0] - p[2, 0]) +
             (p[2, 0] - p[1, 0]) * (q[..., 1] - p[2, 1])) / denom
        b = ((p[2, 1] - p[0, 1]) * (q[..., 0] - p[2, 0]) +
             (p[0, 0] - p[2, 0]) * (q[..., 1] - p[2, 1])) / denom
        c = 1.0 - a - b
        inside = (a >= -1e-7) & (b >= -1e-7) & (c >= -1e-7)
        if not inside.any():
            continue
        zz = a * z[ids[0]] + b * z[ids[1]] + c * z[ids[2]]
        region = depth[y0:y1 + 1, x0:x1 + 1]
        update = inside & (zz > 0) & (zz < region)
        region[update] = zz[update]
        face_region = face_id[y0:y1 + 1, x0:x1 + 1]
        face_region[update] = fi
        normal_region = normals[y0:y1 + 1, x0:x1 + 1]
        normal_region[update] = cam_normals[fi]
    silhouette = face_id >= 0
    depth[~silhouette] = 0
    return RenderBuffers(silhouette, depth, normals, face_id)


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    try:
        from scipy.ndimage import binary_erosion
        return mask ^ binary_erosion(mask)
    except ImportError:
        inner = mask.copy()
        inner[1:-1, 1:-1] &= (mask[:-2, 1:-1] & mask[2:, 1:-1] &
                              mask[1:-1, :-2] & mask[1:-1, 2:])
        return mask ^ inner
