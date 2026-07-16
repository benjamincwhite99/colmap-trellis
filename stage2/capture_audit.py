"""Lossless frame archive and codec/capture telemetry."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np


def probe_video(path: str | Path) -> dict:
    command = ["ffprobe", "-v", "error", "-flags2", "+export_mvs", "-print_format", "json",
               "-show_format", "-show_streams", "-show_frames", str(path)]
    proc = subprocess.run(command, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    data = json.loads(proc.stdout)
    frames = []
    for frame in data.get("frames", []):
        if frame.get("media_type") != "video":
            continue
        side_data = frame.get("side_data_list", [])
        frames.append({
            "pts_time": _float(frame.get("best_effort_timestamp_time")),
            "pkt_dts_time": _float(frame.get("pkt_dts_time")),
            "width": frame.get("width"), "height": frame.get("height"),
            "picture_type": frame.get("pict_type"),
            "key_frame": bool(int(frame.get("key_frame", 0))),
            "color_range": frame.get("color_range"),
            "color_space": frame.get("color_space"),
            "side_data_types": [item.get("side_data_type") for item in side_data],
            "codec_motion_vector_count": sum(len(item.get("motion_vectors", [])) for item in side_data),
        })
    return {"format": data.get("format", {}), "streams": data.get("streams", []), "frames": frames}


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def lossless_decode_command(video: str | Path, output_dir: str | Path, fps: float) -> list[str]:
    """PNG is lossless relative to the already-compressed decoded video."""
    return ["ffmpeg", "-y", "-flags2", "+export_mvs", "-i", str(video),
            "-vf", f"fps={fps:.8g}", "-vsync", "0", "-compression_level", "3",
            str(Path(output_dir) / "f_%06d.png")]


def run_lossless_decode(video: str | Path, output_dir: str | Path, fps: float) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(lossless_decode_command(video, output, fps), capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-3000:])
    files = sorted(output.glob("f_*.png"))
    return {"format": "png", "lossless_after_decode": True, "fps": fps,
            "frames": [p.name for p in files]}


def score_frame(image_bgr: np.ndarray, object_mask: np.ndarray | None = None) -> dict:
    import cv2
    image = np.asarray(image_bgr)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.ones(gray.shape, bool) if object_mask is None else np.asarray(object_mask, bool)
    if mask.shape != gray.shape or not mask.any():
        raise ValueError("object mask does not cover any image pixels")
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    local = gray[mask]
    # Blockiness: discontinuity at 8-pixel codec-block boundaries relative to neighbours.
    vertical = np.abs(gray[:, 8::8].astype(float) - gray[:, 7:-1:8].astype(float)).mean() if gray.shape[1] > 8 else 0
    horizontal = np.abs(gray[8::8].astype(float) - gray[7:-1:8].astype(float)).mean() if gray.shape[0] > 8 else 0
    return {
        "sharpness": float(np.var(lap[mask])),
        "contrast": float(np.var(local)),
        "clip_high": float(np.mean(local >= 250)),
        "clip_low": float(np.mean(local <= 5)),
        "blockiness": float((vertical + horizontal) / 2),
        "object_coverage": float(mask.mean()),
    }


def timestamp_audit(frames: list[dict]) -> dict:
    timestamps = np.asarray([f["pts_time"] for f in frames if f.get("pts_time") is not None], float)
    if len(timestamps) < 2:
        return {"timestamp_count": len(timestamps), "discontinuities": [], "variable_frame_rate": None}
    delta = np.diff(timestamps)
    med = float(np.median(delta))
    discontinuities = np.flatnonzero((delta <= 0) | (delta > 2.5 * med)).tolist()
    return {"timestamp_count": len(timestamps), "median_delta_s": med,
            "variable_frame_rate": bool(np.std(delta) > 0.05 * med),
            "discontinuities": discontinuities}
