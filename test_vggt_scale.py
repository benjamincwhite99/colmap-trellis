"""Local, no-GPU tests for vggt_scale.py (Phase 6). Run: python test_vggt_scale.py"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from vggt_scale import (
    apply_scale_calibration, compute_scale, write_scale_calibration_arbitrary,
    write_scale_calibration_two_point,
)


def test_compute_scale_basic():
    a, b = np.array([0.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])
    assert abs(compute_scale(a, b, known_distance_mm=100.0) - 50.0) < 1e-9


def test_compute_scale_rejects_identical_points():
    a = np.array([1.0, 1.0, 1.0])
    try:
        compute_scale(a, a, known_distance_mm=50.0)
        raise AssertionError("expected ValueError for identical points")
    except ValueError:
        pass


def test_two_point_undoes_arbitrary_scale_on_a_known_box():
    # A box with TRUE real-world dimensions 100 x 50 x 25 mm, reconstructed at
    # some arbitrary SfM/TSDF-like scale (0.037x, standing in for "whatever
    # unit VGGT's own arbitrary scale happens to solve to").
    true_extents_mm = np.array([100.0, 50.0, 25.0])
    arbitrary_factor = 0.037
    m = trimesh.creation.box(extents=true_extents_mm * arbitrary_factor)

    # Two opposite corners along the box's longest (local X) axis, in the
    # arbitrary reconstructed units — exactly what a user would pick from a
    # debug point-cloud viewer.
    lo, hi = m.bounds
    point_a = np.array([lo[0], 0.0, 0.0])
    point_b = np.array([hi[0], 0.0, 0.0])
    known_true_distance_mm = true_extents_mm[0]  # the box's known real length

    job = Path(tempfile.mkdtemp(prefix="vggt_scale_test_"))
    try:
        record = write_scale_calibration_two_point(job, point_a, point_b, known_true_distance_mm)
        assert record["method"] == "two_point"
        # Recovered scale factor must undo the arbitrary scaling exactly.
        assert abs(record["scale_factor"] - 1.0 / arbitrary_factor) < 1e-6, record

        loaded = json.loads((job / "metadata" / "scale_calibration.json").read_text())
        assert loaded == record

        target_size_mm = apply_scale_calibration(m, record)
        # After scaling, the box's own longest dimension must equal its true
        # known length, and the returned target_size_mm must equal that too
        # (the "pass this into print-transform as a no-op" contract).
        assert abs(max(m.extents) - true_extents_mm.max()) < 1e-6, m.extents
        assert abs(target_size_mm - true_extents_mm.max()) < 1e-6, target_size_mm
        # Full shape (not just the longest axis) must also be recovered.
        assert np.allclose(sorted(m.extents), sorted(true_extents_mm), atol=1e-4), m.extents
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_arbitrary_method_does_not_mutate_mesh():
    m = trimesh.creation.box(extents=[3.0, 2.0, 1.0])
    original_extents = m.extents.copy()
    job = Path(tempfile.mkdtemp(prefix="vggt_scale_arb_"))
    try:
        record = write_scale_calibration_arbitrary(job, target_size_mm=120.0)
        assert record["method"] == "arbitrary_target_size"
        target_size_mm = apply_scale_calibration(m, record)
        assert target_size_mm == 120.0
        assert np.allclose(m.extents, original_extents), "arbitrary method must not touch the mesh"
    finally:
        shutil.rmtree(job, ignore_errors=True)


def test_apply_scale_calibration_on_open3d_mesh():
    import open3d as o3d

    tm = trimesh.creation.box(extents=[1.0, 1.0, 1.0])  # 1x1x1 "arbitrary units"
    o3d_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm.vertices),
                                         o3d.utility.Vector3iVector(tm.faces))
    calibration = {"method": "two_point", "scale_factor": 50.0}  # 1 unit -> 50mm
    target = apply_scale_calibration(o3d_mesh, calibration)
    assert abs(target - 50.0) < 1e-6, target
    v = np.asarray(o3d_mesh.vertices)
    assert np.allclose(v.max(0) - v.min(0), [50.0, 50.0, 50.0], atol=1e-6)


def test_unknown_method_raises():
    try:
        apply_scale_calibration(trimesh.creation.box(), {"method": "not_a_real_method"})
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    for fn in (test_compute_scale_basic, test_compute_scale_rejects_identical_points,
               test_two_point_undoes_arbitrary_scale_on_a_known_box,
               test_arbitrary_method_does_not_mutate_mesh,
               test_apply_scale_calibration_on_open3d_mesh, test_unknown_method_raises):
        fn()
        print(f"ok  {fn.__name__}")
    print("all vggt_scale tests passed")
