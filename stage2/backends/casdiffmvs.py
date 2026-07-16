"""CasDiffMVS routed-witness adapter for exact camera crops."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

import numpy as np

from ..cameras import CameraView
from ..depth_observations import DepthObservation, write_index
from .base import run_command


def _camera_text(camera: CameraView, depth_min: float, depth_max: float) -> str:
    if not 0 < depth_min < depth_max:
        raise ValueError("CasDiffMVS requires a positive ordered depth range")
    extrinsic = "\n".join(" ".join(f"{x:.12g}" for x in row)
                           for row in camera.world_to_camera)
    intrinsic = "\n".join(" ".join(f"{x:.12g}" for x in row)
                           for row in camera.intrinsic)
    return f"extrinsic\n{extrinsic}\n\nintrinsic\n{intrinsic}\n\n{depth_min:.12g} {depth_max:.12g}\n"


def write_general_input(input_dir: Path, image_paths: list[Path], cameras: list[CameraView],
                        view_sets: list[list[int]], depth_ranges: list[tuple[float, float]]) -> dict:
    if not (len(image_paths) == len(cameras) == len(depth_ranges)) or not image_paths:
        raise ValueError("CasDiffMVS image/camera/depth arrays do not align")
    count = len(cameras)
    input_dir.mkdir(parents=True, exist_ok=True)
    images_dir, cameras_dir = input_dir / "images", input_dir / "cams"
    images_dir.mkdir(exist_ok=True); cameras_dir.mkdir(exist_ok=True)
    from PIL import Image
    frame_map = {}
    for index, (path, camera, depth_range) in enumerate(zip(image_paths, cameras, depth_ranges)):
        camera.validate()
        destination = images_dir / f"{index:08d}.jpg"
        with Image.open(path) as image:
            image.convert("RGB").save(destination, quality=95, subsampling=0)
        (cameras_dir / f"{index:08d}_cam.txt").write_text(
            _camera_text(camera, *depth_range))
        frame_map[index] = camera.name
    lines = [str(count)]
    by_reference = {int(values[0]): values for values in view_sets}
    for reference in range(count):
        neighbors = [int(x) for x in by_reference.get(reference, [reference])[1:]
                     if int(x) != reference]
        if any(x < 0 or x >= count for x in neighbors):
            raise ValueError("CasDiffMVS view index is out of range")
        lines.append(str(reference))
        lines.append(f"{len(neighbors)} " + " ".join(
            f"{neighbor} {1.0 / (rank + 1):.6f}" for rank, neighbor in enumerate(neighbors)))
    (input_dir / "pair.txt").write_text("\n".join(lines) + "\n")
    (input_dir / "frames.txt").write_text(
        "\n".join(f"{index} {name}" for index, name in frame_map.items()) + "\n")
    return {"input": str(input_dir), "images": count, "references": len(view_sets),
            "frame_map": frame_map}


def _read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        kind = stream.readline().decode().strip()
        if kind not in {"Pf", "PF"}:
            raise ValueError(f"invalid PFM header: {path}")
        width, height = map(int, stream.readline().decode().split())
        scale = float(stream.readline().decode())
        channels = 3 if kind == "PF" else 1
        dtype = ("<" if scale < 0 else ">") + "f4"
        data = np.fromfile(stream, dtype=dtype)
    expected = width * height * channels
    if len(data) != expected:
        raise ValueError(f"truncated PFM: {path}")
    shape = (height, width, channels) if channels == 3 else (height, width)
    return np.flipud(data.reshape(shape)).astype(np.float32)


def _read_output_camera(path: Path, frame_name: str, width: int, height: int) -> CameraView:
    lines = [line.strip() for line in path.read_text().splitlines()]
    extrinsic = np.fromstring(" ".join(lines[1:5]), sep=" ").reshape(4, 4)
    intrinsic = np.fromstring(" ".join(lines[7:10]), sep=" ").reshape(3, 3)
    return CameraView(frame_name, width, height, intrinsic, extrinsic).validate()


def collect_observations(output_dir: Path, frame_names: list[str],
                         destination: Path) -> dict:
    observations = []
    for index, frame_name in enumerate(frame_names):
        stem = f"{index:08d}"
        depth_path = output_dir / "depth_est" / f"{stem}.pfm"
        if not depth_path.is_file():
            continue
        depth = _read_pfm(depth_path)
        confidence_path = next((output_dir / name / f"{stem}.pfm"
                                for name in ("conf2", "conf1", "conf0")
                                if (output_dir / name / f"{stem}.pfm").is_file()), None)
        confidence = (_read_pfm(confidence_path) if confidence_path is not None
                      else np.zeros_like(depth))
        confidence = np.clip(confidence, 0, 1)
        camera_path = output_dir / "cams" / f"{stem}_cam.txt"
        camera = _read_output_camera(camera_path, frame_name, depth.shape[1], depth.shape[0])
        observations.append(DepthObservation(
            frame_name=frame_name, camera=camera, depth=depth,
            confidence=confidence, raw_confidence=confidence,
            variance=1.0 - confidence, estimator_id="casdiffmvs",
            split_id="routed_patch", frequency_band="mid",
            metadata={"confidence_file": None if confidence_path is None else confidence_path.name},
        ).validate())
    if not observations:
        raise RuntimeError("CasDiffMVS produced no readable depth maps")
    result = write_index(observations, destination)
    result["backend"] = "casdiffmvs"
    return result


def run(repository: Path, input_dir: Path, output_dir: Path, checkpoint: Path,
        checkpoint_license: str | None, python: str = sys.executable,
        num_views: int = 7, num_depth: int = 384) -> dict:
    if not checkpoint_license:
        raise RuntimeError("CasDiffMVS checkpoint license is unresolved")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python, str(repository / "test.py"), "--dataset=general", "--batch_size=1",
        f"--num_view={num_views}", "--method=casdiffmvs", "--save_depth",
        f"--testpath={input_dir}", "--numdepth_initial=48", f"--numdepth={num_depth}",
        f"--loadckpt={checkpoint}", f"--outdir={output_dir}",
        "--scale", "0.0", "0.125", "0.025", "--sampling_timesteps", "0", "1", "1",
        "--ddim_eta", "0", "1", "1", "--stage_iters", "1", "3", "3",
        "--cost_dim_stage", "4", "4", "4", "--CostNum", "0", "4", "4",
        "--hidden_dim", "0", "32", "20", "--context_dim", "32", "32", "16",
        "--unet_dim", "0", "16", "8", "--min_radius=0.125", "--max_radius=8",
        "--geo_pixel_thres=0.125", "--geo_depth_thres=0.01", "--geo_mask_thres=2",
        "--photo_thres", "0.3", "0.5", "0.5",
    ]
    result = run_command(command, cwd=repository)
    return {"output": str(output_dir), "checkpoint": str(checkpoint),
            "checkpoint_license": checkpoint_license, "num_views": num_views,
            "num_depth": num_depth, "stdout_tail": result.stdout[-2000:]}
