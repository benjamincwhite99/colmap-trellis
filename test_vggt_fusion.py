"""Local, no-GPU test for vggt_fusion.py (Phase 4): a synthetic multi-camera
orbit around an analytic sphere, fully independent of any real VGGT model —
this validates the TSDF wiring (camera conventions + Open3D integration +
auto voxel/trunc sizing) end-to-end with ground truth we control exactly.
Run: python test_vggt_fusion.py
"""
import numpy as np

from vggt_fusion import VGGT_DEFAULTS, integrate_tsdf


def _look_at_camera(cam_pos: np.ndarray, target: np.ndarray = np.zeros(3)):
    """World-to-camera (R, t) for a camera at cam_pos looking at target,
    OpenCV convention (X right, Y down, Z forward) — same construction style
    as test_vggt_cameras.py's ring test, extended to a 'down' axis instead of
    an implicit world-Z-up so cameras above/below the equator are well-formed."""
    z_axis = (target - cam_pos)
    z_axis /= np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_axis, world_up)) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(z_axis, world_up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # already unit: z_axis, x_axis orthonormal
    R = np.stack([x_axis, y_axis, z_axis])
    t = -R @ cam_pos
    return R, t


def _sphere_depth_map(R, t, K, h, w, radius=1.0, center=np.zeros(3)):
    """Analytic ray-sphere z-depth for every pixel; 0.0 where the ray misses."""
    cam_pos = -R.T @ t
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    raw = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us, dtype=np.float64)], axis=-1)
    norms = np.linalg.norm(raw, axis=-1, keepdims=True)
    dir_cam_unit = raw / norms
    dir_world = dir_cam_unit @ R  # R^T applied to each unit dir (row vectors)

    oc = cam_pos - center
    b = 2 * np.einsum("hwi,i->hw", dir_world, oc)
    c = np.dot(oc, oc) - radius ** 2
    disc = b ** 2 - 4 * c
    depth = np.zeros((h, w), dtype=np.float32)
    hit = disc >= 0
    s = np.where(hit, (-b - np.sqrt(np.clip(disc, 0, None))) / 2.0, 0.0)
    hit &= s > 0
    depth[hit] = (s * dir_cam_unit[..., 2])[hit]
    return depth.astype(np.float32)


def _synthetic_orbit(n_azimuth=12, elevations=(-0.3, 0.0, 0.3), dist=3.0, h=64, w=64, radius=1.0):
    K = np.array([[60.0, 0, w / 2], [0, 60.0, h / 2], [0, 0, 1]])
    depths, confidences, extrinsics, intrinsics = [], [], [], []
    for elev in elevations:
        for a in np.linspace(0, 2 * np.pi, n_azimuth, endpoint=False):
            cam_pos = dist * np.array([np.cos(a) * np.cos(elev), np.sin(a) * np.cos(elev), np.sin(elev)])
            R, t = _look_at_camera(cam_pos)
            depth = _sphere_depth_map(R, t, K, h, w, radius=radius)
            depths.append(depth)
            confidences.append(np.where(depth > 0, 10.0, 1.0).astype(np.float32))
            extrinsics.append(np.hstack([R, t[:, None]]))
            intrinsics.append(K)
    return (np.stack(depths), np.stack(confidences), np.stack(extrinsics), np.stack(intrinsics), (h, w))


def test_integrate_tsdf_recovers_sphere_radius():
    depths, confidences, extrinsics, intrinsics, hw = _synthetic_orbit(radius=1.0, dist=3.0)
    cfg = dict(VGGT_DEFAULTS, confidence_mode="absolute", min_valid_ratio=0.05)
    cfg["confidence_percentile"] = 60.0  # unused in absolute mode, present for completeness
    mesh, stats = integrate_tsdf(depths, confidences, extrinsics, intrinsics, hw, cfg=cfg)

    assert stats["n_integrated"] == stats["n_total"], stats
    assert len(mesh.triangles) > 0

    verts = np.asarray(mesh.vertices)
    dists = np.linalg.norm(verts, axis=1)
    # Multi-view TSDF at a coarse voxel size won't recover R=1.0 exactly, but
    # the reconstructed shell must be tightly centered on the true radius —
    # this is what would catch a camera-convention bug (verts landing at the
    # wrong distance/side entirely) or a units bug (e.g. off by the
    # depth_scale default of 1000 if that had been left in place).
    assert abs(np.median(dists) - 1.0) < 0.15, (np.median(dists), stats)
    assert np.percentile(np.abs(dists - 1.0), 90) < 0.25, np.percentile(dists, [5, 50, 95])


def test_rejects_when_all_frames_low_confidence():
    depths, confidences, extrinsics, intrinsics, hw = _synthetic_orbit()
    confidences = np.full_like(confidences, 1.0)  # uniformly below any reasonable threshold
    cfg = dict(VGGT_DEFAULTS, confidence_mode="absolute", min_valid_ratio=0.05)
    try:
        integrate_tsdf(depths, confidences, extrinsics, intrinsics, hw, cfg=cfg)
        raise AssertionError("expected RuntimeError when every frame is confidence-rejected")
    except RuntimeError:
        pass


def test_auto_voxel_and_trunc_are_positive_and_scaled_to_scene():
    depths, confidences, extrinsics, intrinsics, hw = _synthetic_orbit(radius=1.0, dist=3.0)
    cfg = dict(VGGT_DEFAULTS, confidence_mode="absolute", min_valid_ratio=0.05)
    _, stats = integrate_tsdf(depths, confidences, extrinsics, intrinsics, hw, cfg=cfg)
    assert stats["voxel_length"] > 0
    assert stats["sdf_trunc"] == stats["voxel_length"] * VGGT_DEFAULTS["sdf_trunc_multiplier"]
    assert stats["estimated_scene_diag"] is not None
    # Scene diag should be in the right ballpark for a radius-1 sphere (diag ~2).
    assert 1.0 < stats["estimated_scene_diag"] < 4.0, stats["estimated_scene_diag"]
    assert stats["depth_trunc"] > 0


if __name__ == "__main__":
    for fn in (test_integrate_tsdf_recovers_sphere_radius, test_rejects_when_all_frames_low_confidence,
               test_auto_voxel_and_trunc_are_positive_and_scaled_to_scene):
        fn()
        print(f"ok  {fn.__name__}")
    print("all vggt_fusion tests passed")
