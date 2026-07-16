"""Camera geometry shared by evaluation, evidence, and view selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CameraView:
    name: str
    width: int
    height: int
    intrinsic: np.ndarray
    world_to_camera: np.ndarray
    image_id: int | None = None

    def validate(self) -> "CameraView":
        self.intrinsic = np.asarray(self.intrinsic, dtype=float)
        self.world_to_camera = np.asarray(self.world_to_camera, dtype=float)
        if self.intrinsic.shape != (3, 3):
            raise ValueError("intrinsic must be 3x3")
        if self.world_to_camera.shape == (3, 4):
            self.world_to_camera = np.vstack([self.world_to_camera, [0, 0, 0, 1]])
        if self.world_to_camera.shape != (4, 4):
            raise ValueError("world_to_camera must be 3x4 or 4x4")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera dimensions must be positive")
        if not np.isfinite(self.intrinsic).all() or not np.isfinite(self.world_to_camera).all():
            raise ValueError("camera contains non-finite values")
        return self

    @property
    def center(self) -> np.ndarray:
        self.validate()
        r, t = self.world_to_camera[:3, :3], self.world_to_camera[:3, 3]
        return -r.T @ t

    @property
    def optical_axis_world(self) -> np.ndarray:
        return self.world_to_camera[:3, :3].T @ np.array([0.0, 0.0, 1.0])

    def project(self, points_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.validate()
        p = np.asarray(points_world, dtype=float)
        cam = p @ self.world_to_camera[:3, :3].T + self.world_to_camera[:3, 3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uvh = cam @ self.intrinsic.T
            uv = uvh[:, :2] / uvh[:, 2:3]
        valid = (z > 1e-8) & np.isfinite(uv).all(axis=1)
        return uv, z, valid

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        self.validate()
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        depth = np.asarray(depth, dtype=float).reshape(-1)
        pix = np.c_[uv, np.ones(len(uv))]
        cam = (pix @ np.linalg.inv(self.intrinsic).T) * depth[:, None]
        return (cam - self.world_to_camera[:3, 3]) @ self.world_to_camera[:3, :3]

    def crop(self, x0: int, y0: int, width: int, height: int) -> "CameraView":
        if x0 < 0 or y0 < 0 or x0 + width > self.width or y0 + height > self.height:
            raise ValueError("crop lies outside the image")
        k = self.intrinsic.copy()
        k[0, 2] -= x0
        k[1, 2] -= y0
        return CameraView(self.name, width, height, k, self.world_to_camera.copy(), self.image_id).validate()

    def rescale(self, width: int, height: int) -> "CameraView":
        sx, sy = width / self.width, height / self.height
        k = self.intrinsic.copy()
        k[0] *= sx
        k[1] *= sy
        k[2] = [0, 0, 1]
        return CameraView(self.name, width, height, k, self.world_to_camera.copy(), self.image_id).validate()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["intrinsic"] = self.intrinsic.tolist()
        d["world_to_camera"] = self.world_to_camera.tolist()
        return d

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "CameraView":
        return cls(**value).validate()


def load_colmap_cameras(model_path: str | Path) -> dict[str, CameraView]:
    """Load a COLMAP model through pycolmap without exposing its API downstream."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(model_path))
    result = {}
    for image in rec.images.values():
        camera = rec.cameras[image.camera_id]
        cfw = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
        matrix = np.eye(4)
        matrix[:3] = cfw.matrix()
        result[image.name] = CameraView(
            image.name, camera.width, camera.height, camera.calibration_matrix(), matrix,
            int(image.image_id) if hasattr(image, "image_id") else None,
        ).validate()
    return result
