"""VGGT-track camera/depth normalization — Phase 2 of VGGT-RECONSTRUCTION-PLAN.md.

Pure numpy (+ cv2/open3d for two small helpers). No torch, no vggt package, no
Modal import — runnable and testable on CPU with only the deps this repo
already pins for the COLMAP worker (open3d==0.18.0, opencv-python-headless).

Coordinate convention (confirmed against the live facebookresearch/vggt README,
not assumed): VGGT extrinsics follow "OpenCV convention (camera from world)" —
world-to-camera, X-right/Y-down/Z-forward. That is exactly pycolmap's
`image.cam_from_world().matrix()` convention already used elsewhere in this
codebase's sibling module reconstruction_pipeline.py (_mask_carve,
_carve_fringe_faces), and exactly what Open3D's
`ScalableTSDFVolume.integrate(depth, intrinsic, extrinsic)` expects for its
`extrinsic` argument. world_to_camera_for_open3d() below therefore does NOT
apply any OpenGL-style axis flip. reproject_points() mirrors the same
projection formula already proven in reconstruction_pipeline.py:582-584
(rewritten standalone here rather than imported, since that formula lives
inside a ctx/pycolmap-coupled function, not a reusable one) — the two must
independently agree on any real frame, which is exactly the reprojection
sanity check this module ships for.
"""

from pathlib import Path

import numpy as np


def vggt_intrinsics_to_o3d(K: np.ndarray, width: int, height: int):
    """(3,3) VGGT intrinsic matrix -> o3d.camera.PinholeCameraIntrinsic.
    VGGT's demo_colmap.py defaults to camera_type=SIMPLE_PINHOLE (one shared
    focal length) — K[0,0] and K[1,1] may come back numerically identical;
    that's expected, not a bug."""
    import open3d as o3d

    intr = o3d.camera.PinholeCameraIntrinsic()
    intr.set_intrinsics(int(width), int(height),
                        float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    return intr


def world_to_camera_for_open3d(extrinsic_3x4: np.ndarray) -> np.ndarray:
    """(3,4) world-to-camera -> (4,4), Open3D's expected `extrinsic` shape for
    TSDFVolume.integrate(). No convention change — see module docstring."""
    ext = np.eye(4, dtype=np.float64)
    ext[:3, :4] = extrinsic_3x4
    return ext


def resize_depth_and_rescale_intrinsics(depth: np.ndarray, conf: np.ndarray, K: np.ndarray,
                                         from_hw: tuple, to_hw: tuple,
                                         pad_offset: tuple = (0.0, 0.0)):
    """Resize depth/confidence to a new resolution and rescale K to match,
    using the crop+resize formula (fx'=sx*fx, fy'=sy*fy, cx'=sx*(cx-u0),
    cy'=sy*(cy-v0)) that any square-pad-then-resize preprocessing requires.
    Nearest-neighbor interpolation on purpose — linear interpolation invents
    fractional depth values across object-silhouette edges, exactly where
    confidence filtering (vggt_confidence.py) needs a clean boundary.

    pad_offset=(u0, v0): the top-left corner, in *source* pixels, of a region
    that was cropped out and then resized to `to_hw` — i.e. this function
    implements a crop-then-scale composition (cx' = sx*(cx-u0)). That is NOT
    what VGGT's own preprocessing does (confirmed against the real
    vggt/utils/load_fn.py: it *scales first, then pads* to a square — the
    opposite composition order). Don't use this function for VGGT's own
    518x518 working resolution; use
    original_image_intrinsic_from_square_pad() below for that. This one
    exists for a genuine crop-then-resize case (e.g. a future object-bbox
    crop before re-running inference at higher effective resolution).
    """
    import cv2

    fh, fw = from_hw
    th, tw = to_hw
    sx, sy = tw / fw, th / fh
    u0, v0 = pad_offset
    depth_r = cv2.resize(depth.astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST)
    conf_r = cv2.resize(conf.astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST)
    K2 = K.astype(np.float64).copy()
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = sx * (K[0, 2] - u0)
    K2[1, 2] = sy * (K[1, 2] - v0)
    return depth_r, conf_r, K2


def warp_mask_through_square_pad(mask: np.ndarray, coords_row: np.ndarray,
                                  model_res: int, target_size: int = 1024) -> np.ndarray:
    """Forward-warp a foreground mask (in the ORIGINAL frame's own pixel
    space) through VGGT's actual preprocessing composition — scale-to-fit
    then center-pad to target_size, then resize to model_res — so it lands
    on the exact same pixel grid as depth_maps/confidence_maps for that same
    frame. This is the forward direction of the same transform
    original_image_intrinsic_from_square_pad() inverts above; see that
    function's docstring for the verified composition this mirrors.

    Needed because: reconstruction_pipeline.py's own masks/ directory (rembg
    output) is in a DIFFERENT pixel space (COLMAP's undistorted crop, not
    this frame set) — confirmed to silently misalign if reused directly
    (see vggt_worker.py's history). A mask computed fresh on the same
    selected_frames/normalized/ image must still go through this same
    warp to align with VGGT's 518x518 output; a plain resize does not
    (that's the crop-vs-pad composition-mismatch bug from Phase 1/2).

    mask: (height, width) bool/uint8 in the original frame's own pixel space
    (height, width must match coords_row's own width/height fields).
    """
    import cv2

    x1, y1, x2, y2, width, height = (float(v) for v in coords_row)
    new_w, new_h = max(int(round(x2 - x1)), 1), max(int(round(y2 - y1)), 1)
    resized = cv2.resize(mask.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    x0i, y0i = int(round(x1)), int(round(y1))
    canvas[y0i:y0i + new_h, x0i:x0i + new_w] = resized
    final = cv2.resize(canvas, (model_res, model_res), interpolation=cv2.INTER_NEAREST)
    return final > 0


def original_image_intrinsic_from_square_pad(K_model: np.ndarray, coords_row: np.ndarray,
                                              model_res: int, target_size: int = 1024) -> np.ndarray:
    """Invert VGGT's actual preprocessing chain to express a model-space
    (e.g. 518x518) intrinsic in the *original* image's own pixel space.

    Verified against the real vggt/utils/load_fn.py and demo_colmap.py's
    run_VGGT (not assumed): `load_and_preprocess_images_square(paths,
    target_size=1024)` uniformly scales each original image by
    s0 = (x2-x1)/width (aspect preserved) and centers it in a
    target_size x target_size square with black padding at canvas offset
    (x1, y1); run_VGGT then does one more plain bilinear resize of that
    square down to model_res x model_res (a second uniform scale, no
    further offset). The composed forward map is therefore

        X_model = (model_res/target_size) * (s0 * X_orig + (x1, y1))

    i.e. scale-then-translate — NOT the crop-then-scale composition
    resize_depth_and_rescale_intrinsics() implements above (that helper is
    for an unrelated case: cropping a sub-region and then resizing the
    crop). Do not substitute one for the other; they model different
    physical operations and will silently misplace every camera if swapped.

    coords_row: one row of load_and_preprocess_images_square's second
    return value, [x1, y1, x2, y2, width, height] — x1,y1,x2,y2 in
    target_size-canvas pixels, width/height the original image's own pixels.
    """
    x1, y1, x2, y2, width, height = (float(v) for v in coords_row)
    s0 = (x2 - x1) / width
    combined_scale = (model_res / target_size) * s0
    fx = K_model[0, 0] / combined_scale
    fy = K_model[1, 1] / combined_scale
    cx = K_model[0, 2] / combined_scale - x1 / s0
    cy = K_model[1, 2] / combined_scale - y1 / s0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def _ring_fit_residual(centers: np.ndarray):
    """RMS distance of camera centers from their own best-fit circle (fit in
    their own best-fit plane via PCA + a Kasa algebraic circle fit), as a
    fraction of the centers' own bounding diagonal. A scrambled orbit order or
    a badly-solved pose shows up here as a large residual; a clean orbit
    capture should be small. Diagnostic only — no pass/fail threshold is
    baked in, decide one after looking at real data (test 9 in Phase 9)."""
    diag = float(np.linalg.norm(centers.max(0) - centers.min(0)))
    if diag <= 0 or len(centers) < 3:
        return None
    c = centers - centers.mean(0)
    _, _, vt = np.linalg.svd(c)
    a, b = vt[0], vt[1]
    x, y = c @ a, c @ b
    A = np.column_stack([x, y, np.ones_like(x)])
    rhs = x ** 2 + y ** 2
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 0.0))
    resid = np.sqrt(np.mean((np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r) ** 2))
    return float(resid / diag)


def pose_validation(extrinsics: np.ndarray) -> dict:
    """(N,3,4) world-to-camera -> sanity-check dict. No ground truth needed:
    checks rotation orthonormality/determinant, duplicate-ish camera centers
    (a sign the orbit order got scrambled or two frames solved to the same
    pose), and how well the centers describe a ring (see _ring_fit_residual).
    """
    R = extrinsics[:, :, :3]
    t = extrinsics[:, :, 3]
    orth_err = np.array([np.linalg.norm(Ri @ Ri.T - np.eye(3)) for Ri in R])
    dets = np.array([np.linalg.det(Ri) for Ri in R])
    # center = -R^T @ t; einsum("nij,ni->nj", R, -t)[n,j] = sum_i R[n,i,j]*(-t[n,i])
    #        = -sum_i R^T[n,j,i]*t[n,i] = (-R^T @ t)[n,j] — do NOT also transpose R
    # first, that cancels back to -R @ t (silently wrong for any non-identity R).
    centers = np.einsum("nij,ni->nj", R, -t)

    min_pair_dist_frac = None
    if len(centers) > 1:
        from scipy.spatial import cKDTree
        d, _ = cKDTree(centers).query(centers, k=2)
        diag = float(np.linalg.norm(centers.max(0) - centers.min(0)))
        min_pair_dist_frac = float(d[:, 1].min() / diag) if diag > 0 else None

    return {
        "n_cameras": int(len(extrinsics)),
        "max_orthonormality_error": float(orth_err.max()) if len(orth_err) else None,
        "min_det": float(dets.min()) if len(dets) else None,
        "max_det": float(dets.max()) if len(dets) else None,
        "min_pairwise_center_dist_frac_diag": min_pair_dist_frac,
        "ring_fit_residual_frac_diag": _ring_fit_residual(centers),
    }


def unproject_depth_map(depth: np.ndarray, extrinsic_w2c_4x4: np.ndarray,
                        intrinsic: np.ndarray) -> np.ndarray:
    """(H,W) depth + (4,4) world-to-camera + (3,3) intrinsic -> (H,W,3) world
    points. Standard pinhole back-projection, written standalone here so this
    module has zero torch/vggt dependency for local testing (Phase 2 is
    explicitly pure-numpy). The production TSDF/debug-volume-bounds path
    (vggt_fusion.py, Phase 4) should prefer calling VGGT's own
    `vggt.utils.geometry.unproject_depth_map_to_point_map` directly on its own
    tensors instead of this copy, for guaranteed consistency with whatever
    that package's actual pixel-center convention is (this function assumes
    integer pixel centers at (u, v), i.e. no -0.5 offset — confirm that
    matches VGGT's own convention before trusting exact values, not just the
    plane-recovery test below, which only checks direction/scale, not
    sub-pixel alignment)."""
    h, w = depth.shape
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    us, vs = np.meshgrid(np.arange(w), np.arange(h))
    z = depth
    x = (us - cx) / fx * z
    y = (vs - cy) / fy * z
    pts_cam = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    R, t = extrinsic_w2c_4x4[:3, :3], extrinsic_w2c_4x4[:3, 3]
    pts_world = (pts_cam - t) @ R  # Xw = R^T (Xc - t); R orthonormal so R^T == R.T, and (a) @ R == R.T @ a^T transposed
    return pts_world.reshape(h, w, 3)


def reproject_points(points_world: np.ndarray, extrinsic_w2c_4x4: np.ndarray,
                      intrinsic: np.ndarray) -> dict:
    """(N,3) world points -> pixel (u, v), depth z, and an in-front-of-camera
    mask. Mirrors the exact projection math already proven in
    reconstruction_pipeline.py's _mask_carve (:576-584) — same formula,
    rewritten standalone since that one is coupled to a pycolmap Image
    object. Used by the real-data reprojection check (reproject_check_cli)
    to cross-validate against COLMAP's own solved camera for the same frame.
    """
    R, t = extrinsic_w2c_4x4[:3, :3], extrinsic_w2c_4x4[:3, 3]
    Xc = points_world @ R.T + t
    z = Xc[:, 2]
    fx, fy, cx, cy = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
    return {"u": u, "v": v, "z": z, "in_front": z > 1e-6}


def reproject_check_cli(job_dir: Path, frame_name: str, vggt_cameras_json: Path,
                        n_sample_points: int = 200) -> dict:
    """Phase 2.5's real-data check: project a sample of an existing job's own
    COLMAP dense/fused.ply points into `frame_name` using (a) VGGT's
    extrinsic/intrinsic for that frame (from a prior vggt_infer.py run's
    cameras.json) and (b) COLMAP's own solved camera for the same frame
    (dense/workspace/sparse, produced by run_dense_reconstruction's
    image_undistorter). Returns both projections plus their pixel-space
    spread, for a human to judge — the two reconstructions have independently
    solved, differently-scaled coordinate frames, so don't expect exact pixel
    match, expect consistent ordering/rough alignment. This function requires
    pycolmap (not a Phase-2 pure-numpy dependency) and real job artifacts, so
    it's not part of the unit-test suite — run it once, by hand, against a
    real job before trusting the rest of this plan (see Phase 10, task 5)."""
    import json

    import open3d as o3d
    import pycolmap

    rec = pycolmap.Reconstruction(str(job_dir / "dense" / "workspace" / "sparse"))
    img = next(i for i in rec.images.values() if Path(i.name).stem == Path(frame_name).stem)
    cam = rec.cameras[img.camera_id]
    colmap_K = np.array(cam.calibration_matrix())
    colmap_ext = np.eye(4)
    colmap_ext[:3, :4] = img.cam_from_world().matrix()

    pcd = o3d.io.read_point_cloud(str(job_dir / "dense" / "fused.ply"))
    pts = np.asarray(pcd.points)
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(n_sample_points, len(pts)), replace=False)]

    vggt_cams = json.loads(vggt_cameras_json.read_text())
    idx = vggt_cams["frame_names"].index(Path(frame_name).name)
    vggt_K = np.array(vggt_cams["intrinsics"][idx])
    vggt_ext = world_to_camera_for_open3d(np.array(vggt_cams["extrinsics"][idx]))

    colmap_proj = reproject_points(sample, colmap_ext, colmap_K)
    vggt_proj = reproject_points(sample, vggt_ext, vggt_K)
    return {
        "frame": frame_name,
        "colmap_u_range": [float(colmap_proj["u"].min()), float(colmap_proj["u"].max())],
        "colmap_v_range": [float(colmap_proj["v"].min()), float(colmap_proj["v"].max())],
        "vggt_u_range": [float(vggt_proj["u"].min()), float(vggt_proj["u"].max())],
        "vggt_v_range": [float(vggt_proj["v"].min()), float(vggt_proj["v"].max())],
        "colmap_in_front_frac": float(colmap_proj["in_front"].mean()),
        "vggt_in_front_frac": float(vggt_proj["in_front"].mean()),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--vggt-cameras-json", type=Path, required=True)
    a = ap.parse_args()
    result = reproject_check_cli(a.job_dir, a.frame, a.vggt_cameras_json)
    import json
    print(json.dumps(result, indent=2))
