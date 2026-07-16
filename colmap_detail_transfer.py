"""Hybrid detail transfer: register a measured COLMAP mesh onto a ReconViaGen
(VGGT+TRELLIS) generated mesh and transfer real measured surface detail —
the "constrained hybrid" from colmap-trellis/README.md: pull toward measured
regions, let the generative mesh's clean topology and completeness stand
where COLMAP has no data.

Upgraded 2026-07-14 (see SESSION-2026-07-14-TRANSFER-UPGRADES.md). The
original one-off wasted measured detail in four places; each fix below maps
to one of them:

  1. Registration quality (the correspondence cap is 0.5% of bbox diagonal —
     any residual alignment error is indistinguishable from detail and is
     subtracted from that budget):
       * PCA + ICP now run on area-uniform surface samples, not raw vertices
         (COLMAP vertices cluster where MVS was dense, biasing both).
       * ICP is a coarse-to-fine ladder: point-to-point WITH scale estimation
         first — bbox-diagonal normalization is not a scale match, and the
         generative mesh's bbox is not the measured bbox; a 1% residual scale
         error alone eats the entire cap at the extremities — then
         point-to-plane at decreasing correspondence distances.
  2. --align-mesh decouples the registration source from the detail source:
     register with the clean decimated export (robust PCA — the debris
     lesson), pull detail from the full-resolution object_highpoly.ply (same
     COLMAP frame). Registration needs cleanliness; transfer needs
     resolution; forcing one mesh into both roles left most of the measured
     surface on the floor.
  3. --subdivide midpoint-subdivides the ReconViaGen mesh before transfer:
     its own vertex density is a hard Nyquist ceiling on transferable detail
     that no amount of source density can push through.
  4. Correspondence gating: a source-normal compatibility test (rejects
     grazing and far-side matches at thin parts) plus 1-ring MEDIAN filtering
     of the offsets — kills lone spike artifacts (the cap_frac=0.03 foot
     spike) without the production path's blanket 1-ring averaging, which
     low-passes exactly the high frequencies the transfer just recovered.
     The averaging is still available as --smooth-passes for A/B.

Output is optionally sealed watertight (fill_holes -> guarded pymeshfix, NO
Taubin — smoothing here would delete transferred detail) via the proven
ladder in vggt_mesh_export._seal_mesh_vggt.

Usage:
  python colmap_detail_transfer.py <reconviagen_mesh> <colmap_detail_mesh> <out_stl> \
      [--align-mesh <clean_colmap_mesh>] [--subdivide 1] [--cap-frac 0.005] \
      [--dist-mult 2.0] [--normal-cos 0.5] [--median-passes 1] \
      [--smooth-passes 0] [--no-seal]

Both COLMAP meshes must be in the same coordinate frame (they are, for any
mesh/*.ply pair from one job — exports/model.stl is NOT, it went through
_print_transform).
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
import trimesh

from reconstruction_pipeline import _smooth_offsets


# --------------------------------------------------------------------------- #
# Offset filtering
# --------------------------------------------------------------------------- #

def _median_filter_offsets(s, tris, n_pass: int = 1):
    """1-ring median filter (self included) over the signed offsets. Spatially
    coherent detail survives a median almost untouched (unlike averaging,
    which attenuates it); an isolated bad correspondence — the failure mode
    that produced the wide-cap spike artifact — is a lone outlier in every
    ring it touches and is removed exactly."""
    e = np.r_[tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]
    pairs = np.unique(np.r_[e, e[:, ::-1]], axis=0)  # directed edges, deduped, sorted by src
    counts = np.bincount(pairs[:, 0], minlength=len(s))
    maxdeg = int(counts.max())
    row_start = np.cumsum(counts) - counts
    col = np.arange(len(pairs)) - np.repeat(row_start, counts)
    for _ in range(n_pass):
        pad = np.full((len(s), maxdeg + 1), np.nan, dtype=np.float32)
        pad[pairs[:, 0], col] = s[pairs[:, 1]]
        pad[:, -1] = s  # include the vertex's own value
        s = np.nanmedian(pad, axis=1).astype(np.float64)
    return s


# --------------------------------------------------------------------------- #
# Detail transfer
# --------------------------------------------------------------------------- #

def _transfer_detail(mesh, src, cap_frac: float = 0.005, dist_mult: float = 2.0,
                     normal_cos: float = 0.5, median_passes: int = 1,
                     smooth_passes: int = 0, feather_passes: int = 4,
                     source_vertex_confidence: np.ndarray | None = None) -> dict:
    """Displace each target vertex along its own normal to the nearest true
    surface point on src (same core mechanism as reconstruction_pipeline.py's
    _transfer_highpoly_detail), with two additional correspondence gates:

      * normal compatibility: the source face normal at the correspondence
        must agree with the target vertex normal (dot >= normal_cos, global
        orientation flip auto-resolved) — a stronger grazing-match rejection
        than the dist <= dist_mult*cap heuristic alone, and it rejects
        far-side matches at thin parts, which |s| <= cap cannot.
      * median (not mean) filtering of the accepted offsets — see
        _median_filter_offsets.
    """
    mesh.compute_vertex_normals()
    v = np.asarray(mesh.vertices)
    n = np.asarray(mesh.vertex_normals)
    tris = np.asarray(mesh.triangles)
    diag = float(np.linalg.norm(mesh.get_max_bound() - mesh.get_min_bound()))
    cap = cap_frac * diag

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(src))
    res = scene.compute_closest_points(o3d.core.Tensor(v.astype(np.float32)))
    closest = res["points"].numpy().astype(np.float64)
    prim = res["primitive_ids"].numpy().astype(np.int64)

    src.compute_triangle_normals()
    src_n = np.asarray(src.triangle_normals)[prim]
    if source_vertex_confidence is not None:
        source_vertex_confidence = np.asarray(source_vertex_confidence, dtype=float)
        if source_vertex_confidence.shape != (len(src.vertices),):
            raise ValueError("source confidence must have one value per detail-source vertex")
        src_tri = np.asarray(src.triangles)
        data_weight = np.clip(source_vertex_confidence[src_tri].mean(axis=1)[prim], 0.0, 1.0)
    else:
        data_weight = np.ones(len(v), dtype=float)

    delta = closest - v
    s = np.einsum("ij,ij->i", delta, n)   # signed along-normal offset
    dist = np.linalg.norm(delta, axis=1)
    ndot = np.einsum("ij,ij->i", src_n, n)
    if (ndot > 0).mean() < 0.5:
        # One mesh is globally inward-oriented relative to the other —
        # resolve the global flip, then apply the signed test.
        ndot = -ndot

    ok = (np.abs(s) <= cap) & (dist <= dist_mult * cap) & (ndot >= normal_cos)
    accept_frac = float(ok.mean())
    # Per-gate rejection rates (overlapping — a vertex can fail several) so a
    # coverage drop is attributable to a specific gate, not guessed at.
    reject_frac = {"offset_cap": float((np.abs(s) > cap).mean()),
                   "dist": float((dist > dist_mult * cap).mean()),
                   "normal": float((ndot < normal_cos).mean())}
    s = np.where(ok, s * data_weight, 0.0)
    if median_passes > 0:
        s = _median_filter_offsets(s, tris, median_passes)
    if feather_passes > 0:
        # Feather the ACCEPTANCE BOUNDARY, not the offsets: a binary gate
        # means an accepted vertex can sit a full cap away from its rejected
        # neighbor — a cliff, rendered as crumbled silhouettes and pit edges
        # (observed on the first subdivided runs). Diffusing the offsets
        # themselves (the production _smooth_offsets approach) fixes cliffs
        # by low-passing the detail too; diffusing the 0/1 mask and ramping
        # the offsets by it keeps interior detail at full strength and takes
        # only the boundary to zero smoothly.
        w = _smooth_offsets(ok.astype(np.float64), tris, feather_passes)
        s = s * np.clip(w, 0.0, 1.0)
    if smooth_passes > 0:
        s = _smooth_offsets(s, tris, smooth_passes)
    # Filtering may only attenuate accepted evidence; it must never spread an
    # offset into a vertex that failed a hard geometry/normal gate.
    s = np.where(ok, s, 0.0)
    mesh.vertices = o3d.utility.Vector3dVector(v + s[:, None] * n)

    # Post-transfer residual: how far the displaced surface still sits from
    # the measured source, over the region that had a valid correspondence.
    res2 = scene.compute_closest_points(
        o3d.core.Tensor(np.asarray(mesh.vertices).astype(np.float32)))
    post = np.linalg.norm(res2["points"].numpy() - np.asarray(mesh.vertices), axis=1)[ok]
    return {"corr_accept_frac": round(accept_frac, 4),
            "corr_reject_frac": reject_frac,
            "detail_moved_frac": round(float((s != 0).mean()), 4),
            "detail_mean_offset_frac": float(np.abs(s).mean() / diag),
            "detail_p95_offset_frac": float(np.quantile(np.abs(s), 0.95) / diag),
            "post_residual_p50_frac": float(np.quantile(post, 0.50) / diag) if ok.any() else None,
            "post_residual_p95_frac": float(np.quantile(post, 0.95) / diag) if ok.any() else None,
            "cap_frac": cap_frac, "dist_mult": dist_mult, "normal_cos": normal_cos,
             "median_passes": median_passes, "smooth_passes": smooth_passes,
             "feather_passes": feather_passes,
             "confidence_weighted": source_vertex_confidence is not None,
             "confidence_mean": float(data_weight.mean())}


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #

def _load_o3d(path) -> o3d.geometry.TriangleMesh:
    tm = trimesh.load(path, force="mesh", process=False)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(tm.vertices),
                                  o3d.utility.Vector3iVector(tm.faces))
    m.remove_duplicated_vertices()
    m.remove_degenerate_triangles()
    return m


def _normalize_params(m: o3d.geometry.TriangleMesh) -> tuple:
    """(scale, center) that maps m to centroid-origin, unit-bbox-diagonal."""
    v = np.asarray(m.vertices)
    center = v.mean(axis=0)
    diag = float(np.linalg.norm(m.get_max_bound() - m.get_min_bound()))
    return (1.0 / diag if diag > 0 else 1.0), center


def _sample_surface(m: o3d.geometry.TriangleMesh, n: int) -> o3d.geometry.PointCloud:
    """Area-uniform surface samples with interpolated normals. PCA and ICP on
    raw vertices are density-weighted — COLMAP meshes concentrate vertices
    where MVS was dense — which biases the principal axes and the ICP
    objective. Uniform-by-area sampling removes that bias."""
    m2 = o3d.geometry.TriangleMesh(m)
    m2.compute_vertex_normals()
    return m2.sample_points_uniformly(number_of_points=n)


def _pca_axes(pts: np.ndarray) -> np.ndarray:
    cov = np.cov((pts - pts.mean(0)).T)
    _, vecs = np.linalg.eigh(cov)  # ascending eigenvalue order
    return vecs[:, ::-1]  # descending: largest-variance axis first


def _coarse_align_pca(src_pts: np.ndarray, tgt_pts: np.ndarray) -> tuple:
    """4x4 transform mapping src (COLMAP, normalized) onto tgt (ReconViaGen,
    normalized) principal axes. Tries all 4 sign-flip combos that keep a
    proper rotation (det=+1) — eigenvector sign/handedness is arbitrary —
    scored by nearest-neighbor RMS on a subsample."""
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


def _register(align_mesh: o3d.geometry.TriangleMesh,
              target: o3d.geometry.TriangleMesh,
              icp_samples: int = 60_000, icp_scale: bool = True) -> tuple:
    """Full registration: returns (T_total, stats) where T_total is a single
    4x4 mapping the COLMAP frame directly into the ReconViaGen mesh's own
    (un-normalized) frame. Applied to the alignment mesh AND, identically, to
    the detail-source mesh (same COLMAP frame).

    ICP ladder:
      1. point-to-point, with_scaling=True, corr dist 0.05 — recovers the
         residual scale error left by bbox-diagonal normalization (the
         generative bbox != the measured bbox).
      2. point-to-plane, corr dist 0.02.
      3. point-to-plane, corr dist 0.008 — converges below the transfer cap
         so registration error stops masquerading as (or erasing) detail.
    """
    reg = o3d.pipelines.registration

    s_scale, s_center = _normalize_params(align_mesh)
    t_scale, t_center = _normalize_params(target)

    def _norm_pcd(m, scale, center):
        pcd = _sample_surface(m, icp_samples)
        pcd.translate(-center)
        pcd.scale(scale, center=np.zeros(3))
        return pcd

    src_pcd = _norm_pcd(align_mesh, s_scale, s_center)
    tgt_pcd = _norm_pcd(target, t_scale, t_center)

    coarse_T, coarse_rms = _coarse_align_pca(np.asarray(src_pcd.points),
                                             np.asarray(tgt_pcd.points))

    ladder = [
        ("p2p_scale", 0.05, reg.TransformationEstimationPointToPoint(icp_scale)),
        ("p2l_mid", 0.02, reg.TransformationEstimationPointToPlane()),
        ("p2l_fine", 0.008, reg.TransformationEstimationPointToPlane()),
    ]
    T = coarse_T
    stages = {"coarse_pca_rms": coarse_rms}
    for name, dist, est in ladder:
        icp = reg.registration_icp(
            src_pcd, tgt_pcd, max_correspondence_distance=dist, init=T,
            estimation_method=est,
            criteria=reg.ICPConvergenceCriteria(max_iteration=100))
        T = icp.transformation
        stages[f"icp_{name}"] = {"fitness": round(icp.fitness, 4),
                                 "inlier_rmse": float(icp.inlier_rmse)}
    # Residual scale correction ICP found beyond bbox-diag normalization.
    stages["icp_scale_correction"] = float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))

    # Compose: COLMAP frame -> normalized -> PCA+ICP -> target's own frame.
    Tn = np.eye(4)
    Tn[:3, :3] *= s_scale
    Tn[:3, 3] = -s_scale * s_center
    Td = np.eye(4)
    Td[:3, :3] /= t_scale
    Td[:3, 3] = t_center
    return Td @ T @ Tn, stages


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def align_and_transfer(reconviagen_path: Path, colmap_path: Path, out_path: Path,
                       align_path: Path | None = None, subdivide: int = 1,
                       cap_frac: float = 0.005, dist_mult: float = 2.0,
                       normal_cos: float = 0.5, median_passes: int = 1,
                       smooth_passes: int = 0, feather_passes: int = 4,
                       seal: bool = True, icp_scale: bool = True,
                       source_vertex_confidence: np.ndarray | None = None,
                       registration_mode: str = "robust") -> dict:
    target = _load_o3d(reconviagen_path)   # ReconViaGen mesh — stays in its own frame
    detail_src = _load_o3d(colmap_path)    # full-res measured detail source
    align_mesh = _load_o3d(align_path) if align_path else detail_src

    if registration_mode == "robust":
        from stage2.registration import register_similarity
        registration = register_similarity(
            np.asarray(align_mesh.vertices), np.asarray(align_mesh.triangles),
            np.asarray(target.vertices), np.asarray(target.triangles))
        if registration.ambiguous:
            raise RuntimeError("robust registration is ambiguous; refusing to transfer detail")
        T_total = np.asarray(registration.transform.matrix)
        stats = {"registration": registration.diagnostics,
                 "transform": registration.transform.to_dict()}
    elif registration_mode == "legacy":
        T_total, stats = _register(align_mesh, target, icp_scale=icp_scale)
    else:
        raise ValueError(f"unknown registration mode: {registration_mode}")

    detail_src.transform(T_total)

    result = o3d.geometry.TriangleMesh(target)
    if subdivide > 0:
        tris_before = len(result.triangles)
        result = result.subdivide_midpoint(number_of_iterations=subdivide)
        stats["subdivided"] = {"iters": subdivide, "tris_before": tris_before,
                               "tris_after": len(result.triangles)}

    stats.update(_transfer_detail(result, detail_src, cap_frac=cap_frac,
                                  dist_mult=dist_mult, normal_cos=normal_cos,
                                  median_passes=median_passes,
                                  smooth_passes=smooth_passes,
                                  feather_passes=feather_passes,
                                  source_vertex_confidence=source_vertex_confidence))

    tm = trimesh.Trimesh(np.asarray(result.vertices), np.asarray(result.triangles),
                         process=False)
    if seal:
        from vggt_mesh_export import _seal_mesh_vggt
        # taubin_iters=0: Taubin here would smooth away the detail this whole
        # script exists to transfer. Repair only.
        tm, seal_notes = _seal_mesh_vggt(tm, taubin_iters=0)
        stats["seal"] = seal_notes
    stats["watertight"] = bool(tm.is_watertight)
    stats["out_tris"] = len(tm.faces)

    tm.export(out_path)
    # Debug: the aligned detail source, in ReconViaGen's frame — ALWAYS render
    # and inspect this file; icp fitness alone has already lied once (the PCA
    # debris incident, see VGGT-RECONVIAGEN-HYBRID-PIPELINE.md).
    o3d.io.write_triangle_mesh(str(out_path.with_name(out_path.stem + "_colmap_aligned.ply")),
                               detail_src)
    return stats


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reconviagen_mesh", type=Path)
    ap.add_argument("colmap_mesh", type=Path,
                    help="detail source — use the full-res mesh/object_highpoly.ply")
    ap.add_argument("out_stl", type=Path)
    ap.add_argument("--align-mesh", type=Path, default=None,
                    help="clean mesh (same COLMAP frame) for registration only — "
                         "use mesh/export.ply; defaults to colmap_mesh")
    ap.add_argument("--subdivide", type=int, default=1,
                    help="midpoint-subdivision iterations on the target before transfer")
    ap.add_argument("--cap-frac", type=float, default=0.005)
    ap.add_argument("--dist-mult", type=float, default=2.0)
    ap.add_argument("--normal-cos", type=float, default=0.5,
                    help="min dot(source normal, target normal) for a valid correspondence")
    ap.add_argument("--median-passes", type=int, default=1)
    ap.add_argument("--feather-passes", type=int, default=4,
                    help="acceptance-mask diffusion passes — ramps offsets to zero at "
                         "coverage boundaries instead of leaving cliffs")
    ap.add_argument("--smooth-passes", type=int, default=0,
                    help="legacy 1-ring averaging passes (production behavior), after median")
    ap.add_argument("--no-seal", action="store_true")
    ap.add_argument("--no-icp-scale", action="store_true",
                    help="disable scale estimation in the first ICP stage (ablation)")
    ap.add_argument("--registration-mode", choices=["robust", "legacy"], default="robust")
    ap.add_argument("--confidence-npz", type=Path, default=None,
                    help="SurfaceEvidence NPZ with sample_ids matching detail-source vertices")
    a = ap.parse_args()
    confidence = None
    if a.confidence_npz:
        from stage2.contracts import SurfaceEvidence
        evidence = SurfaceEvidence.from_npz(a.confidence_npz,
                                            expected_sample_ids=range(len(_load_o3d(a.colmap_mesh).vertices)))
        confidence = evidence.confidence
    result_stats = align_and_transfer(
        a.reconviagen_mesh, a.colmap_mesh, a.out_stl, align_path=a.align_mesh,
        subdivide=a.subdivide, cap_frac=a.cap_frac, dist_mult=a.dist_mult,
        normal_cos=a.normal_cos, median_passes=a.median_passes,
        smooth_passes=a.smooth_passes, feather_passes=a.feather_passes,
        seal=not a.no_seal, icp_scale=not a.no_icp_scale,
        source_vertex_confidence=confidence, registration_mode=a.registration_mode)
    print(json.dumps(result_stats, indent=2, default=float))
