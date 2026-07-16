"""CUMVS crop-witness adapter using the upstream FileStorage contract."""

import json
from pathlib import Path

import numpy as np

from ..cameras import CameraView

from .base import run_command


def _opencv_matrix(value: np.ndarray, dt: str) -> dict:
    value = np.asarray(value)
    if value.ndim == 1:
        value = value.reshape(-1, 1)
    return {"type_id": "opencv-matrix", "rows": int(value.shape[0]),
            "cols": int(value.shape[1]), "dt": dt,
            "data": value.reshape(-1).tolist()}


def _write_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    points = np.asarray(points, float).reshape(-1, 3)
    if colors is None:
        colors = np.full((len(points), 3), 127, np.uint8)
    colors = np.asarray(colors, np.uint8).reshape(-1, 3)
    if len(colors) != len(points):
        raise ValueError("sparse point colors do not align")
    header = ["ply", "format ascii 1.0", f"element vertex {len(points)}",
              "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue",
              "end_header"]
    rows = [f"{p[0]:.12g} {p[1]:.12g} {p[2]:.12g} {int(c[0])} {int(c[1])} {int(c[2])}"
            for p, c in zip(points, colors)]
    path.write_text("\n".join(header + rows) + "\n")


def write_input(input_dir: Path, image_paths: list[Path], cameras: list[CameraView],
                view_id_sets: list[list[int]], sparse_points: np.ndarray,
                sparse_colors: np.ndarray | None = None) -> dict:
    """Write the three manifests consumed by upstream app_patch_match_mvs."""
    if len(image_paths) != len(cameras) or not image_paths:
        raise ValueError("CUMVS requires one camera per image")
    cameras = [camera.validate() for camera in cameras]
    count = len(cameras)
    for view_set in view_id_sets:
        if len(view_set) < 3 or len(set(view_set)) != len(view_set):
            raise ValueError("CUMVS view sets require a reference and two unique neighbors")
        if min(view_set) < 0 or max(view_set) >= count:
            raise ValueError("CUMVS view index is out of range")
    points = np.asarray(sparse_points, float).reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("CUMVS requires finite sparse seed points")
    input_dir.mkdir(parents=True, exist_ok=True)
    image_manifest = {
        "num_images": count,
        "input_images": [
            {"id": index, "filename": str(Path(path).resolve()),
             "K": _opencv_matrix(camera.intrinsic, "d")}
            for index, (path, camera) in enumerate(zip(image_paths, cameras))
        ],
    }
    pose_manifest = {
        "num_global_poses": count,
        "global_poses": [
            {"id": index,
             # Upstream names these values R/t, but its ETH3D initializer
             # writes camera-to-world rotation and camera center.  They are
             # consumed as a global camera pose, not a COLMAP extrinsic.
             "R": _opencv_matrix(camera.world_to_camera[:3, :3].T, "d"),
             "t": _opencv_matrix(camera.center, "d")}
            for index, camera in enumerate(cameras)
        ],
    }
    view_manifest = {
        "num_reference_images": len(view_id_sets),
        "view_id_sets": [
            {"id": int(view_set[0]),
             "view_id_set": _opencv_matrix(np.asarray(view_set, np.int32).reshape(1, -1), "i")}
            for view_set in view_id_sets
        ],
    }
    for name, value in (("input_images.json", image_manifest),
                        ("global_poses.json", pose_manifest),
                        ("view_id_sets.json", view_manifest)):
        (input_dir / name).write_text(json.dumps(value, indent=2))
    _write_ply(input_dir / "point_cloud_sparse.ply", points, sparse_colors)
    return {"images": count, "references": len(view_id_sets),
            "sparse_points": len(points), "input": str(input_dir)}


def run(input_dir: Path, output_dir: Path, max_image_size: int,
        executable: str = "app_patch_match_mvs", pm_iterations: int = 3,
        gc_iterations: int = 2, multi_scale: bool = True) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_command([executable, str(input_dir), f"--output-directory={output_dir}",
                 f"--max-image-size={max_image_size}",
                 f"--pm-iterations={pm_iterations}",
                 f"--gc-iterations={gc_iterations}",
                 f"--multi-scale={1 if multi_scale else 0}"])
    cloud = output_dir / "point_cloud_dense.ply"
    if not cloud.is_file():
        raise RuntimeError("CUMVS produced no dense point cloud")
    # Upstream's sample executable exposes depth maps through the C++ API but
    # writes only the fused PLY.  Do not claim normal/cost artifacts that do not
    # exist; a future Stage 2-native executable can add them explicitly.
    return {"output": str(output_dir), "max_image_size": max_image_size,
            "point_cloud": str(cloud), "pm_iterations": pm_iterations,
            "gc_iterations": gc_iterations, "multi_scale": multi_scale,
            "per_view_depth_available": False}
