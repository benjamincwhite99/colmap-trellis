"""Scale-aware mesh and slicer checks used by evaluation and benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

from .contracts import ScaleMethod, ScaleRecord


@dataclass
class SlicerResult:
    attempted: bool
    accepted: bool | None
    executable: str | None
    returncode: int | None
    stdout_tail: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def topology_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3 or np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("faces must be valid triangle indices")
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * 0.5
    return {
        "vertices": int(len(vertices)), "triangles": int(len(faces)),
        "degenerate_faces": int(np.count_nonzero(area <= 1e-14)),
        "boundary_edges": int(np.count_nonzero(counts == 1)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "edge_manifold": bool(np.all(counts <= 2)),
        "watertight_by_edges": bool(len(counts) > 0 and np.all(counts == 2)),
    }


def scale_aware_thresholds(scale: ScaleRecord, minimum_wall_mm: float | None = None,
                           minimum_feature_mm: float | None = None) -> dict[str, Any]:
    scale.validate()
    known = scale.method != ScaleMethod.NORMALIZED_UNKNOWN
    return {
        "physical_scale_known": known,
        "minimum_wall_mm": minimum_wall_mm if known else None,
        "minimum_feature_mm": minimum_feature_mm if known else None,
        "disabled": ([] if known else ["minimum_wall_mm", "minimum_feature_mm"]),
    }


def run_slicer(mesh_path: str | Path, executable: str | None = None,
               timeout_s: int = 180) -> SlicerResult:
    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(mesh_path)
    exe = executable or shutil.which("PrusaSlicer") or shutil.which("CuraEngine")
    if not exe:
        return SlicerResult(False, None, None, None, "", ["no supported slicer executable found"])
    with tempfile.TemporaryDirectory(prefix="stage2-slicer-") as tmp:
        output = Path(tmp) / "validation.gcode"
        name = Path(exe).name.lower()
        command = ([exe, "--export-gcode", "--output", str(output), str(mesh_path)]
                   if "prusa" in name else [exe, "slice", "-l", str(mesh_path), "-o", str(output)])
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout_s)
        text = (proc.stdout + "\n" + proc.stderr).strip()
        return SlicerResult(True, proc.returncode == 0 and output.is_file(), exe,
                            proc.returncode, text[-4000:], [])
