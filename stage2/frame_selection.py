"""Shared deterministic pose/coverage-aware frame selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _linspace(paths: list[Path], n: int):
    idx = np.linspace(0, len(paths) - 1, min(n, len(paths))).round().astype(int)
    return [paths[i] for i in sorted(set(idx))], "linspace"


def _camera_centers(images_txt: Path, paths: list[Path]):
    by_name = {p.name: p for p in paths}
    names, centers = [], []
    for line in images_txt.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 10 or fields[9] not in by_name:
            continue
        qw, qx, qy, qz = (float(x) for x in fields[1:5])
        t = np.asarray([float(x) for x in fields[5:8]])
        r = np.array([
            [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw), 2 * (qx*qz + qy*qw)],
            [2 * (qx*qy + qz*qw), 1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
            [2 * (qx*qz - qy*qw), 2 * (qy*qz + qx*qw), 1 - 2 * (qx*qx + qy*qy)],
        ])
        names.append(fields[9])
        centers.append(-r.T @ t)
    return names, np.asarray(centers)


def reserve_held_out(job_dir: Path, paths: list[Path], count: int = 4,
                     minimum: int = 2) -> list[Path]:
    desired = min(count, max(minimum, len(paths) // 10), len(paths))
    selected, _ = select_frames_pose_aware(job_dir, paths, desired)
    return selected


def select_frames_pose_aware(job_dir: Path, paths: list[Path], n: int,
                             excluded: set[str] | None = None) -> tuple[list[Path], str]:
    paths = [p for p in paths if p.name not in (excluded or set())]
    if not paths:
        return [], "empty"
    txt = job_dir / "sfm" / "sparse" / "0_txt" / "images.txt"
    if not txt.exists():
        return _linspace(paths, n)
    names, centers = _camera_centers(txt, paths)
    if len(centers) < min(n, len(paths)):
        return _linspace(paths, n)
    selected = [int(np.argmax(np.linalg.norm(centers - centers.mean(0), axis=1)))]
    distance = np.linalg.norm(centers - centers[selected[0]], axis=1)
    while len(selected) < min(n, len(centers)):
        idx = int(np.argmax(distance))
        selected.append(idx)
        distance = np.minimum(distance, np.linalg.norm(centers - centers[idx], axis=1))
    by_name = {p.name: p for p in paths}
    return sorted((by_name[names[i]] for i in selected), key=lambda p: p.name), "pose_fps"


def select_by_patch_coverage(paths: list[Path], patch_scores: dict[str, np.ndarray], n: int,
                             excluded: set[str] | None = None) -> tuple[list[Path], str]:
    candidates = [p for p in paths if p.name not in (excluded or set()) and p.name in patch_scores]
    covered = np.zeros_like(next(iter(patch_scores.values())), dtype=float)
    selected = []
    while candidates and len(selected) < n:
        gains = [float(np.maximum(np.asarray(patch_scores[p.name]) - covered, 0).sum()) for p in candidates]
        winner = candidates.pop(int(np.argmax(gains)))
        selected.append(winner)
        covered = np.maximum(covered, np.asarray(patch_scores[winner.name]))
    return sorted(selected, key=lambda p: p.name), "patch_coverage"
