"""Explicit mappings between native, normalized, cropped and undistorted images."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ImageTransform:
    source_size: tuple[int, int]
    target_size: tuple[int, int]
    source_to_target: np.ndarray
    method: str

    def validate(self) -> "ImageTransform":
        self.source_to_target = np.asarray(self.source_to_target, float)
        if self.source_to_target.shape != (3, 3) or abs(np.linalg.det(self.source_to_target)) < 1e-12:
            raise ValueError("image transform must be invertible 3x3")
        return self

    def inverse(self) -> "ImageTransform":
        return ImageTransform(self.target_size, self.source_size,
                              np.linalg.inv(self.source_to_target), f"inverse:{self.method}").validate()

    def points(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        h = np.c_[xy, np.ones(len(xy))] @ self.source_to_target.T
        return h[:, :2] / h[:, 2:3]


def resize_transform(source_size: tuple[int, int], target_size: tuple[int, int]) -> ImageTransform:
    sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
    return ImageTransform(source_size, target_size, np.diag([sx, sy, 1.0]), "resize").validate()


def crop_transform(source_size: tuple[int, int], box: tuple[int, int, int, int]) -> ImageTransform:
    x0, y0, x1, y1 = box
    if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > source_size[0] or y1 > source_size[1]:
        raise ValueError("invalid crop box")
    matrix = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    return ImageTransform(source_size, (x1 - x0, y1 - y0), matrix, "crop").validate()


def warp_mask(mask: np.ndarray, transform: ImageTransform, interpolation: int | None = None) -> np.ndarray:
    import cv2
    transform.validate()
    mode = cv2.INTER_NEAREST if interpolation is None else interpolation
    result = cv2.warpPerspective(np.asarray(mask, np.uint8), transform.source_to_target,
                                 transform.target_size, flags=mode)
    return result > 0


def boundary_confidence(mask: np.ndarray, falloff_pixels: float) -> np.ndarray:
    import cv2
    mask = np.asarray(mask, bool)
    distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(distance / max(falloff_pixels, 1e-6), 0, 1)
