"""Metric-scale calibration shared by the learned and classical paths.

Physical millimetres are produced only from a known distance between two
picked mesh points. Without that evidence the result is explicitly normalized
and its physical scale remains unknown.

    scale_factor = known_real_world_distance / reconstructed_distance

New records use ``known_dimension`` or ``normalized_unknown``. Legacy
``two_point`` and ``arbitrary_target_size`` records remain readable so old jobs
can be replayed, but new unknown-scale records never claim millimetres.
"""

import json
from pathlib import Path

import numpy as np


def compute_scale(point_a, point_b, known_distance_mm: float) -> float:
    """scale_factor = known_real_world_distance / reconstructed_distance."""
    reconstructed_distance = float(np.linalg.norm(np.asarray(point_a, dtype=float)
                                                  - np.asarray(point_b, dtype=float)))
    if reconstructed_distance <= 0:
        raise ValueError("point_a and point_b must be distinct points")
    return known_distance_mm / reconstructed_distance


def write_scale_calibration_two_point(job_dir: Path, point_a, point_b, known_distance_mm: float) -> dict:
    point_a, point_b = np.asarray(point_a, dtype=float), np.asarray(point_b, dtype=float)
    reconstructed_distance = float(np.linalg.norm(point_a - point_b))
    scale_factor = compute_scale(point_a, point_b, known_distance_mm)
    record = {
        "method": "known_dimension",
        "point_a": point_a.tolist(),
        "point_b": point_b.tolist(),
        "known_distance_mm": known_distance_mm,
        "reconstructed_distance": reconstructed_distance,
        "scale_factor": scale_factor,
    }
    _write_record(job_dir, record)
    return record


def write_scale_calibration_unknown(job_dir: Path) -> dict:
    """Record that physical scale is unobservable and normalize to one unit."""
    record = {"method": "normalized_unknown", "physical_scale_known": False,
              "normalization_longest_dimension": 1.0, "uncertainty_mm": None}
    _write_record(job_dir, record)
    return record


def write_scale_calibration_arbitrary(job_dir: Path, target_size_mm: float = 100.0) -> dict:
    """Backward-compatible name; the target is no longer treated as millimetres."""
    return write_scale_calibration_unknown(job_dir)


def _write_record(job_dir: Path, record: dict) -> None:
    path = job_dir / "metadata" / "scale_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def apply_scale_calibration(mesh, calibration: dict) -> float:
    """Apply a scale_calibration.json record to `mesh` (trimesh.Trimesh or
    open3d.geometry.TriangleMesh — both are handled, since this runs right
    after Phase 4's TSDF extraction, before that mesh has necessarily been
    converted to trimesh by Phase 5's cleanup). Returns the calibrated longest
    dimension for the next placement step:

    - "known_dimension"/legacy "two_point": scales `mesh` in place,
      then returns the mesh's own new longest dimension (now genuinely in
      mm).
    - "normalized_unknown": leaves physical units unknown and returns one.
    - Legacy "arbitrary_target_size" records remain replayable as historical
      metadata; no new record uses that mode.
    """
    method = calibration["method"]
    if method in {"known_dimension", "two_point"}:  # legacy two_point remains replayable
        s = calibration["scale_factor"]
        if hasattr(mesh, "apply_scale"):  # trimesh
            mesh.apply_scale(s)
            extents = mesh.extents
        else:  # open3d.geometry.TriangleMesh
            mesh.scale(s, center=np.zeros(3))
            v = np.asarray(mesh.vertices)
            extents = v.max(axis=0) - v.min(axis=0)
        return float(max(extents))
    if method == "normalized_unknown":
        return float(calibration.get("normalization_longest_dimension", 1.0))
    if method == "arbitrary_target_size":  # legacy records remain replayable
        return float(calibration["target_size_mm"])
    raise ValueError(f"unknown scale calibration method: {method!r}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--point-a", required=True, help="x,y,z in the job's TSDF/VGGT world units")
    ap.add_argument("--point-b", required=True, help="x,y,z in the job's TSDF/VGGT world units")
    ap.add_argument("--distance-mm", type=float, required=True,
                    help="known real-world distance between point-a and point-b, in mm")
    a = ap.parse_args()
    pa = [float(x) for x in a.point_a.split(",")]
    pb = [float(x) for x in a.point_b.split(",")]
    result = write_scale_calibration_two_point(a.job_dir, pa, pb, a.distance_mm)
    print(json.dumps(result, indent=2))
