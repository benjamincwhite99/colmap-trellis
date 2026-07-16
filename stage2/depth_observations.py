"""Camera-aligned depth observations shared by learned and classical backends.

Depth estimators are not allowed to hand opaque point clouds directly to the
master surface.  This module preserves the camera, depth convention, raw
confidence provenance, estimator, split, and per-pixel variance until samples
are explicitly converted into oriented COLMAP-world observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from .cameras import CameraView


DEPTH_KINDS = {"camera_z"}


def calibrated_confidence(raw: np.ndarray, lower: float = 5.0,
                          upper: float = 95.0) -> np.ndarray:
    """Map an estimator-specific confidence channel to [0, 1].

    The unmodified channel remains in ``raw_confidence``.  Percentile scaling
    is deliberately local and is only a provisional integration weight; the
    benchmark gate is responsible for replacing it with calibrated weights.
    """
    value = np.asarray(raw, np.float32)
    finite = np.isfinite(value)
    result = np.zeros_like(value, np.float32)
    if not finite.any():
        return result
    lo, hi = np.percentile(value[finite], [lower, upper])
    if hi <= lo + 1e-12:
        result[finite] = 1.0 if hi > 0 else 0.0
    else:
        result[finite] = np.clip((value[finite] - lo) / (hi - lo), 0, 1)
    return result


@dataclass
class DepthObservation:
    frame_name: str
    camera: CameraView
    depth: np.ndarray
    confidence: np.ndarray
    estimator_id: str
    split_id: str
    valid_mask: np.ndarray | None = None
    variance: np.ndarray | None = None
    raw_confidence: np.ndarray | None = None
    normal_camera: np.ndarray | None = None
    depth_kind: str = "camera_z"
    frequency_band: str = "mid"
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "DepthObservation":
        self.camera.validate()
        self.depth = np.asarray(self.depth, np.float32)
        if self.depth.ndim != 2:
            raise ValueError("depth must be H x W")
        height, width = self.depth.shape
        if (self.camera.width, self.camera.height) != (width, height):
            raise ValueError("depth dimensions disagree with camera")
        self.confidence = np.asarray(self.confidence, np.float32)
        if self.confidence.shape != self.depth.shape:
            raise ValueError("confidence must align with depth")
        if not np.isfinite(self.confidence).all() or np.any(
                (self.confidence < 0) | (self.confidence > 1)):
            raise ValueError("confidence must be finite and in [0,1]")
        if self.valid_mask is None:
            self.valid_mask = np.isfinite(self.depth) & (self.depth > 0)
        else:
            self.valid_mask = np.asarray(self.valid_mask, bool)
            if self.valid_mask.shape != self.depth.shape:
                raise ValueError("valid mask must align with depth")
            self.valid_mask &= np.isfinite(self.depth) & (self.depth > 0)
        if self.variance is None:
            self.variance = np.zeros_like(self.depth, np.float32)
        else:
            self.variance = np.asarray(self.variance, np.float32)
            if self.variance.shape != self.depth.shape or np.any(self.variance < 0):
                raise ValueError("variance must be non-negative and align with depth")
        if self.raw_confidence is None:
            self.raw_confidence = self.confidence.copy()
        else:
            self.raw_confidence = np.asarray(self.raw_confidence, np.float32)
            if self.raw_confidence.shape != self.depth.shape:
                raise ValueError("raw confidence must align with depth")
        if self.normal_camera is not None:
            self.normal_camera = np.asarray(self.normal_camera, np.float32)
            if self.normal_camera.shape != (*self.depth.shape, 3):
                raise ValueError("normal_camera must be H x W x 3")
        if self.depth_kind not in DEPTH_KINDS:
            raise ValueError(f"unsupported depth convention: {self.depth_kind}")
        if self.frequency_band not in {"low", "mid", "high"}:
            raise ValueError("invalid frequency band")
        if not self.frame_name or not self.estimator_id or not self.split_id:
            raise ValueError("frame, estimator, and split identifiers are required")
        return self

    def _world_maps(self) -> tuple[np.ndarray, np.ndarray]:
        self.validate()
        height, width = self.depth.shape
        yy, xx = np.mgrid[:height, :width]
        uv = np.c_[xx.ravel(), yy.ravel()]
        points = self.camera.unproject(uv, self.depth.ravel()).reshape(height, width, 3)
        if self.normal_camera is None:
            dx = np.gradient(points, axis=1)
            dy = np.gradient(points, axis=0)
            normals = np.cross(dx, dy)
        else:
            normals = self.normal_camera @ self.camera.world_to_camera[:3, :3]
        length = np.linalg.norm(normals, axis=2, keepdims=True)
        normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 1e-12)
        # A visible outward normal must face the observing camera.
        ray = points - self.camera.center
        flip = np.sum(normals * ray, axis=2) > 0
        normals[flip] *= -1
        return points, normals

    def oriented_samples(self, max_samples: int | None = None, seed: int = 0) -> dict[str, np.ndarray]:
        points, normals = self._world_maps()
        valid = self.valid_mask & np.isfinite(normals).all(2) & (np.linalg.norm(normals, axis=2) > 0)
        indices = np.flatnonzero(valid.ravel())
        if max_samples is not None and len(indices) > max_samples:
            indices = np.random.default_rng(seed).choice(indices, max_samples, replace=False)
            indices.sort()
        return {
            "positions": points.reshape(-1, 3)[indices],
            "normals": normals.reshape(-1, 3)[indices],
            "confidence": self.confidence.ravel()[indices],
            "variance": self.variance.ravel()[indices],
            "pixel_indices": indices.astype(np.int64),
        }

    def save(self, path: str | Path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, depth=self.depth, confidence=self.confidence,
            raw_confidence=self.raw_confidence, valid_mask=self.valid_mask,
            variance=self.variance,
            normal_camera=(np.empty((0, 0, 3), np.float32)
                           if self.normal_camera is None else self.normal_camera),
            intrinsic=self.camera.intrinsic,
            world_to_camera=self.camera.world_to_camera,
            camera_size=np.asarray([self.camera.width, self.camera.height], np.int64),
            camera_image_id=np.asarray(-1 if self.camera.image_id is None else self.camera.image_id),
            metadata_json=np.asarray(json.dumps({
                "frame_name": self.frame_name, "estimator_id": self.estimator_id,
                "split_id": self.split_id, "depth_kind": self.depth_kind,
                "frequency_band": self.frequency_band, "metadata": self.metadata,
            }, sort_keys=True)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DepthObservation":
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            width, height = map(int, z["camera_size"])
            image_id = int(z["camera_image_id"])
            normal = z["normal_camera"]
            value = cls(
                frame_name=meta["frame_name"],
                camera=CameraView(meta["frame_name"], width, height, z["intrinsic"],
                                  z["world_to_camera"], None if image_id < 0 else image_id),
                depth=z["depth"], confidence=z["confidence"],
                raw_confidence=z["raw_confidence"], valid_mask=z["valid_mask"],
                variance=z["variance"], normal_camera=None if normal.size == 0 else normal,
                estimator_id=meta["estimator_id"], split_id=meta["split_id"],
                depth_kind=meta["depth_kind"], frequency_band=meta["frequency_band"],
                metadata=meta.get("metadata", {}),
            )
        return value.validate()


def write_index(observations: list[DepthObservation], output_dir: str | Path) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for index, observation in enumerate(observations):
        name = f"{index:05d}_{Path(observation.frame_name).stem}.npz"
        observation.save(output / name)
        records.append({"path": name, "frame": observation.frame_name,
                        "estimator": observation.estimator_id,
                        "split": observation.split_id})
    index_path = output / "index.json"
    index_path.write_text(json.dumps({"schema_version": 1, "observations": records},
                                     indent=2, sort_keys=True))
    return {"index": str(index_path), "observations": len(records), "records": records}


def load_index(path: str | Path) -> list[DepthObservation]:
    path = Path(path)
    value = json.loads(path.read_text())
    if value.get("schema_version") != 1:
        raise ValueError("unsupported depth-observation index")
    return [DepthObservation.load(path.parent / item["path"])
            for item in value["observations"]]
