"""Read COLMAP dense maps and geometric consistency graphs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cameras import CameraView


def _read_header(stream) -> tuple[int, int, int]:
    data, separators = bytearray(), 0
    while separators < 3:
        value = stream.read(1)
        if not value:
            raise ValueError("truncated COLMAP dense header")
        data += value
        separators += value == b"&"
        if len(data) > 128:
            raise ValueError("invalid COLMAP dense header")
    width, height, channels = (int(x) for x in bytes(data).decode("ascii").split("&")[:3])
    if width <= 0 or height <= 0 or channels <= 0:
        raise ValueError("invalid COLMAP dense dimensions")
    return width, height, channels


def read_dense_array(path: str | Path) -> np.ndarray:
    with Path(path).open("rb") as f:
        width, height, channels = _read_header(f)
        data = np.fromfile(f, dtype="<f4")
    expected = width * height * channels
    if data.size != expected:
        raise ValueError(f"dense payload has {data.size} values, expected {expected}")
    array = np.transpose(data.reshape((width, height, channels), order="F"), (1, 0, 2))
    # Preserve image axes even for one-row/one-column fixtures; only the
    # channel axis is semantically optional in COLMAP's format.
    return array[:, :, 0] if channels == 1 else array


@dataclass
class ConsistencyGraph:
    width: int
    height: int
    channels: int
    rows: np.ndarray
    cols: np.ndarray
    offsets: np.ndarray
    image_indices: np.ndarray

    @property
    def support_count(self) -> np.ndarray:
        return np.diff(self.offsets)

    def validate(self) -> "ConsistencyGraph":
        if self.rows.shape != self.cols.shape or self.offsets.shape != (len(self.rows) + 1,):
            raise ValueError("invalid consistency graph shapes")
        if self.offsets[0] != 0 or self.offsets[-1] != len(self.image_indices):
            raise ValueError("invalid consistency graph offsets")
        if np.any(self.rows < 0) or np.any(self.rows >= self.height) or np.any(self.cols < 0) or np.any(self.cols >= self.width):
            raise ValueError("consistency pixel lies outside the image")
        return self


def read_consistency_graph(path: str | Path) -> ConsistencyGraph:
    with Path(path).open("rb") as f:
        width, height, channels = _read_header(f)
        values = np.fromfile(f, dtype="<i4")
    rows, cols, offsets, image_ids = [], [], [0], []
    cursor = 0
    while cursor < len(values):
        if cursor + 3 > len(values):
            raise ValueError("truncated consistency record")
        row, col, count = (int(x) for x in values[cursor:cursor + 3])
        cursor += 3
        if count < 0 or cursor + count > len(values):
            raise ValueError("invalid consistency support count")
        rows.append(row)
        cols.append(col)
        image_ids.extend(int(x) for x in values[cursor:cursor + count])
        cursor += count
        offsets.append(len(image_ids))
    return ConsistencyGraph(width, height, channels, np.asarray(rows, np.int32),
                            np.asarray(cols, np.int32), np.asarray(offsets, np.int64),
                            np.asarray(image_ids, np.int32)).validate()


@dataclass
class DenseViewEvidence:
    camera: CameraView
    depth: np.ndarray
    normals_camera: np.ndarray
    graph: ConsistencyGraph
    image_order: list[str]

    def backproject_supported(self) -> dict[str, np.ndarray]:
        row, col = self.graph.rows, self.graph.cols
        depth = np.asarray(self.depth)[row, col]
        valid = np.isfinite(depth) & (depth > 0)
        uv = np.c_[col[valid] + 0.5, row[valid] + 0.5]
        positions = self.camera.unproject(uv, depth[valid])
        normals_cam = np.asarray(self.normals_camera)[row[valid], col[valid]]
        normals_world = normals_cam @ self.camera.world_to_camera[:3, :3]
        offsets = [0]
        views = []
        valid_idx = np.flatnonzero(valid)
        for idx in valid_idx:
            ids = self.graph.image_indices[self.graph.offsets[idx]:self.graph.offsets[idx + 1]]
            views.extend(ids.tolist())
            offsets.append(len(views))
        return {
            "positions": positions, "normals": normals_world,
            "support_count": np.diff(offsets), "support_view_offsets": np.asarray(offsets),
            "support_view_ids": np.asarray(views, dtype=np.int32),
            "pixels": np.c_[row[valid], col[valid]],
        }
