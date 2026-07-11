"""VGGT-track scale calibration — Phase 6 of VGGT-RECONSTRUCTION-PLAN.md.

Confirmed via repo inspection: no metric-scale-calibration logic exists
anywhere in this codebase today. reconstruction_pipeline.py's
_print_transform only rescales the arbitrary SfM/TSDF units so the mesh's
longest bbox dimension equals a guessed params["target_size_mm"] (default
100mm) — its own comment calls this "not metric scale... a roadmap item."
This module is the first real implementation, not a refinement of one.

    scale_factor = known_real_world_distance / reconstructed_distance

Two methods, tagged in metadata/scale_calibration.json so every downstream
report can tell a *measured* STL from a *guessed* one:
  "two_point"            — Method A: two picked 3D points + a known real
                            distance between them (e.g. a ruler laid in the
                            capture, or a known dimension of the object).
  "arbitrary_target_size" — Method B (current COLMAP-path behavior, unchanged):
                            no measurement supplied, longest dimension is
                            normalized to a guessed size.

Integration point (Phase 6.3) — no change needed to _print_transform (which
this module deliberately never imports or touches, consistent with "do not
modify reconstruction_pipeline.py"): apply_scale_calibration() either scales
the mesh in place and returns its new true longest-dimension-in-mm (for
"two_point"), or returns the guessed target unchanged (for
"arbitrary_target_size"). The caller (vggt_worker.py) passes that returned
value as params["target_size_mm"] into whatever print-transform step it
uses — the rescale there becomes a no-op (scale ~= 1.0) when a real
measurement was already applied.

Method C (ArUco/fiducial marker, documented not built): no capture on disk
today includes a marker in frame, so there's nothing to test it against yet.
Revisit once a capture guideline asks users to include one.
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
        "method": "two_point",
        "point_a": point_a.tolist(),
        "point_b": point_b.tolist(),
        "known_distance_mm": known_distance_mm,
        "reconstructed_distance": reconstructed_distance,
        "scale_factor": scale_factor,
    }
    _write_record(job_dir, record)
    return record


def write_scale_calibration_arbitrary(job_dir: Path, target_size_mm: float = 100.0) -> dict:
    record = {"method": "arbitrary_target_size", "target_size_mm": target_size_mm}
    _write_record(job_dir, record)
    return record


def _write_record(job_dir: Path, record: dict) -> None:
    path = job_dir / "metadata" / "scale_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))


def apply_scale_calibration(mesh, calibration: dict) -> float:
    """Apply a scale_calibration.json record to `mesh` (trimesh.Trimesh or
    open3d.geometry.TriangleMesh — both are handled, since this runs right
    after Phase 4's TSDF extraction, before that mesh has necessarily been
    converted to trimesh by Phase 5's cleanup). Returns the value the caller
    should pass as params["target_size_mm"] into its print-transform step:

    - "two_point": scales `mesh` in place by calibration["scale_factor"],
      then returns the mesh's own new longest dimension (now genuinely in
      mm) — a print-transform's own rescale-to-target becomes a no-op.
    - "arbitrary_target_size": does not touch `mesh`; returns the recorded
      guessed target unchanged, exactly today's COLMAP-path behavior.
    """
    method = calibration["method"]
    if method == "two_point":
        s = calibration["scale_factor"]
        if hasattr(mesh, "apply_scale"):  # trimesh
            mesh.apply_scale(s)
            extents = mesh.extents
        else:  # open3d.geometry.TriangleMesh
            mesh.scale(s, center=np.zeros(3))
            v = np.asarray(mesh.vertices)
            extents = v.max(axis=0) - v.min(axis=0)
        return float(max(extents))
    if method == "arbitrary_target_size":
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
