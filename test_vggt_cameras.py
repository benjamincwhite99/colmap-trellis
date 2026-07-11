"""Local, no-GPU tests for vggt_cameras.py (Phase 2 of VGGT-RECONSTRUCTION-PLAN.md).

Mirrors test_gates.py's style: plain asserts, `if __name__ == "__main__":`
runner, no pytest dependency. Run: python test_vggt_cameras.py
"""
import numpy as np

from vggt_cameras import (
    _ring_fit_residual, original_image_intrinsic_from_square_pad, pose_validation,
    reproject_points, resize_depth_and_rescale_intrinsics, unproject_depth_map,
    vggt_intrinsics_to_o3d, warp_mask_through_square_pad, world_to_camera_for_open3d,
)


def _identity_extrinsic():
    return np.eye(4)


def test_unproject_recovers_known_plane():
    # Camera at origin looking down +Z, a fronto-parallel plane at z=2.0.
    h, w = 64, 64
    K = np.array([[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]])
    depth = np.full((h, w), 2.0, dtype=np.float32)
    pts = unproject_depth_map(depth, _identity_extrinsic(), K)
    assert pts.shape == (h, w, 3)
    assert np.allclose(pts[..., 2], 2.0, atol=1e-4), "all recovered z must equal the known plane depth"
    # Center pixel should land near (0, 0, 2) — principal point maps to the optical axis.
    center = pts[32, 32]
    assert np.linalg.norm(center - np.array([0, 0, 2.0])) < 0.2, center


def test_unproject_reproject_roundtrip():
    # Non-identity, non-trivial pose: verify unproject -> reproject recovers
    # the original pixel grid (u, v) and depth, within floating-point tolerance.
    rng = np.random.default_rng(0)
    h, w = 40, 40
    K = np.array([[60.0, 0, 20], [0, 60.0, 20], [0, 0, 1]])
    # A real rotation: 15 degrees about Y, plus a translation.
    theta = np.radians(15)
    R = np.array([[np.cos(theta), 0, np.sin(theta)],
                  [0, 1, 0],
                  [-np.sin(theta), 0, np.cos(theta)]])
    t = np.array([0.1, -0.2, 0.05])
    ext = np.eye(4)
    ext[:3, :3], ext[:3, 3] = R, t

    depth = rng.uniform(1.0, 3.0, size=(h, w)).astype(np.float32)
    world_pts = unproject_depth_map(depth, ext, K).reshape(-1, 3)
    proj = reproject_points(world_pts, ext, K)

    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    assert np.allclose(proj["u"], us.ravel(), atol=1e-3), "roundtrip must recover original u"
    assert np.allclose(proj["v"], vs.ravel(), atol=1e-3), "roundtrip must recover original v"
    assert np.allclose(proj["z"], depth.ravel(), atol=1e-3), "roundtrip must recover original depth"
    assert proj["in_front"].all()


def test_world_to_camera_for_open3d_shape():
    ext3x4 = np.hstack([np.eye(3), np.array([[1.0], [2.0], [3.0]])])
    ext4x4 = world_to_camera_for_open3d(ext3x4)
    assert ext4x4.shape == (4, 4)
    assert np.allclose(ext4x4[3], [0, 0, 0, 1])
    assert np.allclose(ext4x4[:3, :4], ext3x4)


def test_resize_depth_and_rescale_intrinsics_no_pad():
    K = np.array([[100.0, 0, 50], [0, 100.0, 40], [0, 0, 1]])
    depth = np.random.default_rng(1).uniform(0, 5, size=(80, 100)).astype(np.float32)
    conf = np.ones((80, 100), dtype=np.float32)
    depth_r, conf_r, K2 = resize_depth_and_rescale_intrinsics(
        depth, conf, K, from_hw=(80, 100), to_hw=(40, 50), pad_offset=(0.0, 0.0))
    assert depth_r.shape == (40, 50) and conf_r.shape == (40, 50)
    assert np.isclose(K2[0, 0], 50.0) and np.isclose(K2[1, 1], 50.0)  # sx=sy=0.5
    assert np.isclose(K2[0, 2], 25.0) and np.isclose(K2[1, 2], 20.0)


def test_resize_depth_and_rescale_intrinsics_with_pad():
    # A 100x200 source letterboxed into a 200x200 square (pad_offset=(0,50) in
    # the padded frame's own coordinate system means the *source* started at
    # v0=50 within that padded square) then downsized to 100x100.
    K = np.array([[80.0, 0, 100], [0, 80.0, 150], [0, 0, 1]])  # cx,cy in the padded 200x200 frame
    depth = np.zeros((200, 200), dtype=np.float32)
    conf = np.zeros((200, 200), dtype=np.float32)
    _, _, K2 = resize_depth_and_rescale_intrinsics(
        depth, conf, K, from_hw=(200, 200), to_hw=(100, 100), pad_offset=(0.0, 50.0))
    # sx=sy=0.5; cx'=0.5*(100-0)=50; cy'=0.5*(150-50)=50
    assert np.isclose(K2[0, 2], 50.0) and np.isclose(K2[1, 2], 50.0)


def test_pose_validation_clean_ring():
    # 8 cameras evenly spaced on a circle of radius 1 in the XY plane, all
    # looking inward — a clean, unscrambled orbit.
    n = 8
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    extrinsics = []
    for a in angles:
        cam_pos = np.array([np.cos(a), np.sin(a), 0.0])
        z_axis = -cam_pos / np.linalg.norm(cam_pos)          # looking at origin
        x_axis = np.array([-np.sin(a), np.cos(a), 0.0])
        y_axis = np.cross(z_axis, x_axis)
        R = np.stack([x_axis, y_axis, z_axis])                # world-to-camera rotation
        t = -R @ cam_pos
        extrinsics.append(np.hstack([R, t[:, None]]))
    extrinsics = np.stack(extrinsics)

    result = pose_validation(extrinsics)
    assert result["n_cameras"] == n
    assert result["max_orthonormality_error"] < 1e-9, result
    assert abs(result["min_det"] - 1.0) < 1e-9, result
    assert result["ring_fit_residual_frac_diag"] < 1e-6, result
    assert result["min_pairwise_center_dist_frac_diag"] > 0.1, result


def test_pose_validation_detects_duplicate_centers():
    # Two identical poses among otherwise-distinct ones — a scrambled/failed
    # solve signature — must show up as a near-zero pairwise distance.
    n = 6
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    extrinsics = []
    for a in angles:
        cam_pos = np.array([np.cos(a), np.sin(a), 0.0])
        R = np.eye(3)
        t = -R @ cam_pos
        extrinsics.append(np.hstack([R, t[:, None]]))
    extrinsics = np.stack(extrinsics)
    extrinsics[1] = extrinsics[0]  # duplicate a camera center
    result = pose_validation(extrinsics)
    assert result["min_pairwise_center_dist_frac_diag"] < 1e-9, result


def test_original_image_intrinsic_from_square_pad_roundtrip():
    # A non-square original image, e.g. a 1920x1080 phone-video frame.
    orig_w, orig_h = 1920.0, 1080.0
    K_orig = np.array([[1400.0, 0, 960.0], [0, 1400.0, 540.0], [0, 0, 1.0]])
    target_size, model_res = 1024, 518

    # Forward: replicate load_and_preprocess_images_square's own composition
    # (scale to fit, then center-pad into a target_size square), then
    # run_VGGT's own second resize down to model_res — independently of the
    # function under test, so this is a real check, not a tautology.
    s0 = target_size / max(orig_w, orig_h)
    new_w, new_h = orig_w * s0, orig_h * s0
    x1, y1 = (target_size - new_w) / 2, (target_size - new_h) / 2
    coords_row = np.array([x1, y1, x1 + new_w, y1 + new_h, orig_w, orig_h])

    r = model_res / target_size
    K_canvas = np.array([[s0 * K_orig[0, 0], 0, s0 * K_orig[0, 2] + x1],
                         [0, s0 * K_orig[1, 1], s0 * K_orig[1, 2] + y1],
                         [0, 0, 1.0]])
    K_model = np.array([[r * K_canvas[0, 0], 0, r * K_canvas[0, 2]],
                        [0, r * K_canvas[1, 1], r * K_canvas[1, 2]],
                        [0, 0, 1.0]])

    K_recovered = original_image_intrinsic_from_square_pad(K_model, coords_row, model_res, target_size)
    assert np.allclose(K_recovered, K_orig, atol=1e-6), (K_recovered, K_orig)


def test_warp_mask_through_square_pad_places_object_correctly():
    # Same non-square original frame + forward composition as the intrinsic
    # roundtrip test above, but this time warp an actual raster mask and
    # check where a known rectangular "object" region actually lands.
    orig_w, orig_h = 900.0, 1600.0
    target_size, model_res = 1024, 518
    s0 = target_size / max(orig_w, orig_h)
    new_w, new_h = orig_w * s0, orig_h * s0
    x1, y1 = (target_size - new_w) / 2, (target_size - new_h) / 2
    coords_row = np.array([x1, y1, x1 + new_w, y1 + new_h, orig_w, orig_h])
    r = model_res / target_size
    combined_scale = r * s0

    mask = np.zeros((int(orig_h), int(orig_w)), dtype=bool)
    u0, u1, v0, v1 = 300, 600, 700, 1000  # a known "object" rectangle, original pixels
    mask[v0:v1, u0:u1] = True

    warped = warp_mask_through_square_pad(mask, coords_row, model_res, target_size)
    assert warped.shape == (model_res, model_res)
    ys, xs = np.where(warped)
    assert len(xs) > 0, "warped mask must not be empty"

    expected_u0 = combined_scale * u0 + r * x1
    expected_u1 = combined_scale * u1 + r * x1
    expected_v0 = combined_scale * v0 + r * y1
    expected_v1 = combined_scale * v1 + r * y1
    tol = 3  # pixels, rounding slack from two chained nearest-neighbor resizes
    assert abs(xs.min() - expected_u0) <= tol, (xs.min(), expected_u0)
    assert abs(xs.max() - expected_u1) <= tol, (xs.max(), expected_u1)
    assert abs(ys.min() - expected_v0) <= tol, (ys.min(), expected_v0)
    assert abs(ys.max() - expected_v1) <= tol, (ys.max(), expected_v1)


def test_vggt_intrinsics_to_o3d():
    K = np.array([[123.0, 0, 64], [0, 123.0, 48], [0, 0, 1]])
    intr = vggt_intrinsics_to_o3d(K, width=128, height=96)
    assert intr.width == 128 and intr.height == 96
    fx, fy, cx, cy = intr.get_focal_length()[0], intr.get_focal_length()[1], \
        intr.get_principal_point()[0], intr.get_principal_point()[1]
    assert np.isclose(fx, 123.0) and np.isclose(fy, 123.0)
    assert np.isclose(cx, 64) and np.isclose(cy, 48)


if __name__ == "__main__":
    for fn in (test_unproject_recovers_known_plane, test_unproject_reproject_roundtrip,
               test_world_to_camera_for_open3d_shape,
               test_resize_depth_and_rescale_intrinsics_no_pad,
               test_resize_depth_and_rescale_intrinsics_with_pad,
               test_pose_validation_clean_ring, test_pose_validation_detects_duplicate_centers,
               test_original_image_intrinsic_from_square_pad_roundtrip,
               test_warp_mask_through_square_pad_places_object_correctly,
               test_vggt_intrinsics_to_o3d):
        fn()
        print(f"ok  {fn.__name__}")
    print("all vggt_cameras tests passed")
