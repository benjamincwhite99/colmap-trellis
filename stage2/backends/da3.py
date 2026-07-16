"""Pose-conditioned Depth Anything 3 adapter.

The adapter runs overlapping windows in the fixed COLMAP camera frame.  DA3's
own alignment option rescales depth to those supplied extrinsics; repeated
frames are then cross-examined across windows instead of silently selecting one
prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..cameras import CameraView
from ..depth_observations import DepthObservation, calibrated_confidence, write_index


@dataclass(frozen=True)
class DA3Config:
    checkpoint: str = "depth-anything/DA3-BASE"
    process_resolution: int = 504
    window_size: int = 16
    overlap: int = 4
    device: str = "cuda"
    ref_view_strategy: str = "middle"

    def validate(self) -> "DA3Config":
        if self.process_resolution < 224:
            raise ValueError("DA3 process resolution is implausibly small")
        if self.window_size < 2 or not 0 < self.overlap < self.window_size:
            raise ValueError("DA3 windows require 0 < overlap < window size")
        return self


def window_indices(count: int, size: int, overlap: int) -> list[np.ndarray]:
    if count <= 0:
        return []
    if size <= overlap or overlap < 0:
        raise ValueError("invalid window overlap")
    if count <= size:
        return [np.arange(count)]
    starts = list(range(0, count - size + 1, size - overlap))
    if starts[-1] != count - size:
        starts.append(count - size)
    return [np.arange(start, min(count, start + size)) for start in starts]


def _load_model(config: DA3Config):
    try:
        import torch
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError("Depth Anything 3 is not installed") from exc
    model = DepthAnything3.from_pretrained(config.checkpoint)
    return model.to(device=torch.device(config.device)).eval()


def _prediction_arrays(prediction: Any, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = np.asarray(prediction.depth, np.float32)
    raw_confidence = np.asarray(prediction.conf, np.float32)
    intrinsics = np.asarray(prediction.intrinsics, np.float64)
    if depth.ndim == 4 and depth.shape[0] == 1:
        depth = depth[0]
    if raw_confidence.ndim == 4 and raw_confidence.shape[0] == 1:
        raw_confidence = raw_confidence[0]
    if intrinsics.ndim == 4 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics[0]
    if depth.shape[0] != count or raw_confidence.shape != depth.shape:
        raise RuntimeError("DA3 returned misaligned depth/confidence arrays")
    if intrinsics.shape != (count, 3, 3):
        raise RuntimeError("DA3 returned invalid processed intrinsics")
    return depth, raw_confidence, intrinsics


def infer_pose_conditioned(image_paths: list[str | Path], cameras: list[CameraView],
                           output_dir: str | Path, config: DA3Config = DA3Config(),
                           model=None) -> dict:
    config.validate()
    if len(image_paths) != len(cameras) or not image_paths:
        raise ValueError("DA3 requires one fixed camera per image")
    paths = [str(Path(path)) for path in image_paths]
    cameras = [camera.validate() for camera in cameras]
    if [Path(path).name for path in paths] != [camera.name for camera in cameras]:
        raise ValueError("DA3 image order must exactly match camera names")
    model = model or _load_model(config)
    predictions: dict[int, list[dict]] = {i: [] for i in range(len(paths))}
    windows = window_indices(len(paths), config.window_size, config.overlap)
    for split_index, indices in enumerate(windows):
        selected = [cameras[int(i)] for i in indices]
        prediction = model.inference(
            image=[paths[int(i)] for i in indices],
            extrinsics=np.stack([camera.world_to_camera for camera in selected]),
            intrinsics=np.stack([camera.intrinsic for camera in selected]),
            align_to_input_ext_scale=True,
            process_res=config.process_resolution,
            ref_view_strategy=config.ref_view_strategy,
            export_format="mini_npz",
        )
        depth, raw_confidence, intrinsics = _prediction_arrays(prediction, len(indices))
        for local, global_index in enumerate(indices):
            predictions[int(global_index)].append({
                "depth": depth[local], "raw_confidence": raw_confidence[local],
                "intrinsic": intrinsics[local], "window": split_index,
            })

    observations = []
    window_variance = {}
    for index, camera in enumerate(cameras):
        values = predictions[index]
        if not values:
            raise RuntimeError(f"DA3 omitted frame {camera.name}")
        shapes = {item["depth"].shape for item in values}
        if len(shapes) != 1:
            raise RuntimeError("overlapping DA3 windows returned different processed sizes")
        stack = np.stack([item["depth"] for item in values])
        depth = np.median(stack, axis=0).astype(np.float32)
        variance = np.var(stack, axis=0).astype(np.float32)
        raw = np.mean(np.stack([item["raw_confidence"] for item in values]), axis=0)
        height, width = depth.shape
        processed_camera = CameraView(
            camera.name, width, height, values[0]["intrinsic"], camera.world_to_camera,
            camera.image_id,
        ).validate()
        observation = DepthObservation(
            frame_name=camera.name, camera=processed_camera, depth=depth,
            confidence=calibrated_confidence(raw), raw_confidence=raw,
            variance=variance, estimator_id="da3_base_pose_conditioned",
            split_id="overlapping_windows", frequency_band="low",
            metadata={"checkpoint": config.checkpoint,
                      "windows": [item["window"] for item in values],
                      "align_to_input_ext_scale": True},
        ).validate()
        observations.append(observation)
        window_variance[camera.name] = float(np.median(variance[observation.valid_mask]))
    result = write_index(observations, output_dir)
    result.update({"backend": "da3", "checkpoint": config.checkpoint,
                   "windows": len(windows), "frames": len(observations),
                   "median_window_variance": window_variance})
    return result
