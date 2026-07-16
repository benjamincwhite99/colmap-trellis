"""VGGT foreground-envelope adapter for the Stage 2 hybrid stack.

VGGT owns only the low-frequency object envelope.  Its native reconstruction
is registered into COLMAP world coordinates through cameras shared by both
solves; downstream estimators remain responsible for measured relief.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil

import numpy as np

from ..cameras import CameraView
from ..contracts import CoordinateFrame
from ..registration import register_corresponding_points


@dataclass(frozen=True)
class VGGTEnvelopeConfig:
    checkpoint: str = "facebook/VGGT-1B-Commercial"
    max_frames: int = 12
    precision: str = "auto"
    confidence_mode: str = "absolute"
    confidence_threshold: float = 5.0
    min_valid_ratio: float = 0.015
    mask_erode_px: int = 1

    def validate(self) -> "VGGTEnvelopeConfig":
        if "commercial" not in self.checkpoint.lower():
            raise ValueError("Stage 2 VGGT requires the commercially eligible checkpoint")
        if self.max_frames < 3:
            raise ValueError("VGGT envelope registration needs at least three frames")
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"unsupported VGGT precision: {self.precision}")
        if self.confidence_mode not in {"absolute", "percentile"}:
            raise ValueError(f"unsupported VGGT confidence mode: {self.confidence_mode}")
        if self.confidence_threshold < 0 or not 0 <= self.min_valid_ratio <= 1:
            raise ValueError("invalid VGGT confidence settings")
        return self


def _select(paths: list[Path], maximum: int) -> list[Path]:
    if len(paths) <= maximum:
        return list(paths)
    indices = np.linspace(0, len(paths) - 1, maximum).round().astype(int)
    return [paths[index] for index in sorted(set(indices))]


def _native_centers(extrinsics: np.ndarray) -> np.ndarray:
    result = []
    for value in np.asarray(extrinsics, float):
        rotation, translation = value[:3, :3], value[:3, 3]
        result.append(-rotation.T @ translation)
    return np.asarray(result)


def _warped_masks(mask_dir: Path, predictions) -> list[np.ndarray]:
    from PIL import Image
    from vggt_cameras import warp_mask_through_square_pad

    masks = []
    for name, coordinates in zip(predictions.frame_names,
                                 predictions.square_pad_coords):
        path = mask_dir / f"{Path(name).stem}.png"
        if not path.is_file():
            raise FileNotFoundError(f"VGGT envelope mask missing for {name}: {path}")
        value = np.asarray(Image.open(path).convert("L")) > 127
        masks.append(warp_mask_through_square_pad(
            value, coordinates, int(predictions.image_size[0])))
    return masks


def reconstruct(image_paths: list[Path], cameras: dict[str, CameraView],
                mask_dir: Path, output_dir: Path,
                config: VGGTEnvelopeConfig = VGGTEnvelopeConfig()) -> dict:
    """Infer, mask, TSDF-fuse, and camera-register one VGGT envelope."""
    config.validate()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = _select(sorted(Path(value) for value in image_paths), config.max_frames)
    if len(selected) < 3:
        raise RuntimeError("VGGT envelope requires at least three selected images")

    isolated = output_dir / "input_images"
    isolated.mkdir(parents=True, exist_ok=True)
    for source in selected:
        shutil.copy2(source, isolated / source.name)

    from vggt_fusion import integrate_tsdf
    from vggt_infer import infer_from_frame_dir

    predictions = infer_from_frame_dir(
        isolated, output_dir / "predictions", max_frames=None,
        precision=config.precision, checkpoint=config.checkpoint)
    masks = _warped_masks(mask_dir, predictions)
    fusion_config = {
        "confidence_mode": config.confidence_mode,
        "confidence_threshold": config.confidence_threshold,
        "min_valid_ratio": config.min_valid_ratio,
        "erode_px": config.mask_erode_px,
        "use_existing_mask": True,
    }
    native, fusion = integrate_tsdf(
        predictions.depth_maps, predictions.confidence_maps,
        predictions.extrinsics, predictions.intrinsics,
        predictions.image_size, fusion_config, existing_masks=masks)

    import open3d as o3d
    import trimesh

    native_path = output_dir / "native_vggt.ply"
    if not o3d.io.write_triangle_mesh(str(native_path), native):
        raise RuntimeError("failed to write native VGGT envelope")
    source_centers = _native_centers(predictions.extrinsics)
    missing = [name for name in predictions.frame_names if name not in cameras]
    if missing:
        raise RuntimeError(f"VGGT frames missing from COLMAP solve: {missing}")
    target_centers = np.stack([cameras[name].center for name in predictions.frame_names])
    registration = register_corresponding_points(
        source_centers, target_centers,
        CoordinateFrame.VGGT_NATIVE, CoordinateFrame.COLMAP_WORLD)

    aligned = trimesh.load(native_path, force="mesh", process=False)
    aligned.apply_transform(np.asarray(registration.transform.matrix, float))
    pieces = aligned.split(only_watertight=False)
    if pieces:
        aligned = max(pieces, key=lambda value: value.area)
    aligned.remove_unreferenced_vertices()
    aligned_path = output_dir / "aligned_colmap.ply"
    aligned.export(aligned_path)

    fusion_summary = {key: value for key, value in fusion.items()
                      if key != "per_frame"}
    fusion_summary["per_frame"] = fusion.get("per_frame", [])
    report = {
        "status": "succeeded",
        "config": asdict(config),
        "frames": predictions.frame_names,
        "masks_used": len(masks),
        "fusion": fusion_summary,
        "transform": registration.transform.to_dict(),
        "registration": registration.diagnostics,
        "triangles": int(len(aligned.faces)),
        "vertices": int(len(aligned.vertices)),
        "watertight": bool(aligned.is_watertight),
        "native_mesh": str(native_path),
        "aligned_mesh": str(aligned_path),
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report
