"""One-off experiment: transfer real, measured surface detail from an existing
COLMAP high-poly mesh onto a ReconViaGen (VGGT+TRELLIS) generated mesh —
the "constrained hybrid" from colmap-trellis/README.md: protect/pull toward
measured regions, let the generative mesh's clean topology and completeness
stand where COLMAP has no data.

Reuses reconstruction_pipeline.py's existing, already-tested
_transfer_highpoly_detail() / _smooth_offsets() (read-only import, no edits
to that file) — the exact mechanism decimate_mesh() already uses to recover
Poisson-smoothed detail from a high-poly COLMAP source. That function
requires both meshes in the SAME coordinate frame/scale (its correspondence
cap is relative to the target's own bbox diagonal), and COLMAP's mesh and
ReconViaGen's mesh have unrelated arbitrary coordinate frames — so this
script's real job is registration: normalize both to a canonical frame
(center + unit bbox diagonal), coarse-align via PCA principal axes (trying
sign flips, since eigenvectors have arbitrary sign), then refine with ICP.

Usage:
  python colmap_detail_transfer.py <reconviagen_mesh> <colmap_highpoly_mesh> <out_stl>
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from reconstruction_pipeline import _nearest_on_mesh, _smooth_offsets


def _transfer_highpoly_detail_wide(mesh, src, cap_frac: float = 0.005, dist_mult: float = 2.0) -> dict:
    """Standalone, parameterized copy of reconstruction_pipeline.py's
    _transfer_highpoly_detail — same algorithm verbatim, cap_frac/dist_mult
    exposed instead of hardcoded (0.005, 2.0) there. Not editing that file;
    this is a deliberate, renamed copy for this experiment, same pattern as
    vggt_mesh_export.py's standalone copies elsewhere in this repo. Widening
    cap_frac lets more vertices qualify for a real detail nudge, at the cost
    of accepting weaker (more distant) correspondences as "real"."""
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
    cap = cap_frac * diag
    delta = _nearest_on_mesh(src, v) - v
    s = np.einsum("ij,ij->i", delta, n)
    dist = np.linalg.norm(delta, axis=1)
    s = np.where((np.abs(s) <= cap) & (dist <= dist_mult * cap), s, 0.0)
    s = _smooth_offsets(s, np.asarray(mesh.triangles))
    mesh.vertices = o3d.utility.Vector3dVector(v + s[:, None] * n)
    return {"detail_moved_frac": round(float((s != 0).mean()), 4),
            "detail_mean_offset_frac": float(np.abs(s).mean() / diag),
            "detail_p95_offset_frac": float(np.quantile(np.abs(s), 0.95) / diag),
            "cap_frac": cap_frac, "dist_mult": dist_mult}


def _load_o3d(path) -> o3d.geometry.TriangleMesh:
    tm = trimesh.load(path, force="mesh", process=False)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm.vertices),
                                  o3d.utility.Vector3iVector(tm.faces))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    return m


def _normalize(m: o3d.geometry.TriangleMesh) -> tuple:
    """Center at centroid, scale to unit bbox diagonal. Returns (normalized copy, scale, center)."""
    v = np.asarray(m.vertices)
    center = v.mean(axis=0)
    diag = float(np.linalg.norm(m.get_max_bound() - m.get_min_bound()))
    scale = 1.0 / diag if diag > 0 else 1.0
    out = o3d.geometry.TriangleMesh(m)
    out.translate(-center)
    out.scale(scale, center=np.zeros(3))
    return out, scale, center


def _pca_axes(pts: np.ndarray) -> np.ndarray:
    cov = np.cov((pts - pts.mean(0)).T)
    _, vecs = np.linalg.eigh(cov)  # ascending eigenvalue order
    return vecs[:, ::-1]  # descending: largest-variance axis first


def _coarse_align_pca(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """4x4 transform mapping src (COLMAP, normalized) onto tgt (ReconViaGen,
    normalized) principal axes. Tries all 4 sign-flip combos that keep a
    proper rotation (det=+1) — eigenvector sign/handedness is arbitrary, this
    is the standard fix — and returns the one with lowest nearest-neighbor
    RMS on a subsample, not just the first."""
    from scipy.spatial import cKDTree

    src_axes, tgt_axes = _pca_axes(src_pts), _pca_axes(tgt_pts)
    rng = np.random.default_rng(0)
    sample = src_pts[rng.choice(len(src_pts), min(3000, len(src_pts)), replace=False)]
    tgt_tree = cKDTree(tgt_pts)

    best_rms, best_T = np.inf, None
    for sx in (1, -1):
        for sy in (1, -1):
            sz = sx * sy  # keep det(R) = +1 (proper rotation, no mirroring)
            flip = np.diag([sx, sy, sz]).astype(float)
            R = tgt_axes @ flip @ src_axes.T
            T = np.eye(4)
            T[:3, :3] = R
            transformed = sample @ R.T
            d, _ = tgt_tree.query(transformed, workers=-1)
            rms = float(np.sqrt((d ** 2).mean()))
            if rms < best_rms:
                best_rms, best_T = rms, T
    return best_T, best_rms


def align_and_transfer(reconviagen_path: Path, colmap_path: Path, out_path: Path,
                       taubin_smooth_iters: int = 0, cap_frac: float = 0.005,
                       dist_mult: float = 2.0) -> dict:
    target = _load_o3d(reconviagen_path)   # ReconViaGen mesh — stays in its own frame
    source = _load_o3d(colmap_path)        # COLMAP high-poly — will be transformed onto target's frame

    target_norm, t_scale, t_center = _normalize(target)
    source_norm, s_scale, s_center = _normalize(source)

    coarse_T, coarse_rms = _coarse_align_pca(
        np.asarray(source_norm.vertices), np.asarray(target_norm.vertices))

    source_coarse = o3d.geometry.TriangleMesh(source_norm)
    source_coarse.transform(coarse_T)

    source_pcd = o3d.geometry.PointCloud(source_coarse.vertices)
    target_pcd = o3d.geometry.PointCloud(target_norm.vertices)
    icp = o3d.pipelines.registration.registration_icp(
        source_pcd, target_pcd, max_correspondence_distance=0.05,
        init=np.eye(4),
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=200),
    )

    # Full transform: COLMAP-normalized -> coarse PCA align -> ICP refine ->
    # back into the ReconViaGen mesh's own (un-normalized) coordinate frame.
    source_aligned_norm = o3d.geometry.TriangleMesh(source_coarse)
    source_aligned_norm.transform(icp.transformation)
    source_final = o3d.geometry.TriangleMesh(source_aligned_norm)
    source_final.scale(1.0 / t_scale, center=np.zeros(3))
    source_final.translate(t_center)

    result = o3d.geometry.TriangleMesh(target)  # mutated in place by _transfer_highpoly_detail_wide
    stats = _transfer_highpoly_detail_wide(result, source_final, cap_frac=cap_frac, dist_mult=dist_mult)
    stats.update({"coarse_pca_rms": coarse_rms, "icp_fitness": icp.fitness,
                 "icp_inlier_rmse": icp.inlier_rmse})

    if taubin_smooth_iters > 0:
        import trimesh as _tm
        tm_result = _tm.Trimesh(np.asarray(result.vertices), np.asarray(result.triangles), process=False)
        _tm.smoothing.filter_taubin(tm_result, lamb=0.5, nu=0.53, iterations=taubin_smooth_iters)
        result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm_result.vertices),
                                           o3d.utility.Vector3iVector(tm_result.faces))

    o3d.io.write_triangle_mesh(str(out_path), result)
    # Debug: the aligned COLMAP source, in ReconViaGen's frame, for visual QA
    # of the registration itself independent of the detail-transfer result.
    o3d.io.write_triangle_mesh(str(out_path.with_name(out_path.stem + "_colmap_aligned.ply")), source_final)
    return stats


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reconviagen_mesh", type=Path)
    ap.add_argument("colmap_mesh", type=Path)
    ap.add_argument("out_stl", type=Path)
    ap.add_argument("--cap-frac", type=float, default=0.005)
    ap.add_argument("--dist-mult", type=float, default=2.0)
    a = ap.parse_args()
    result_stats = align_and_transfer(a.reconviagen_mesh, a.colmap_mesh, a.out_stl,
                                      cap_frac=a.cap_frac, dist_mult=a.dist_mult)
    print(json.dumps(result_stats, indent=2, default=float))
