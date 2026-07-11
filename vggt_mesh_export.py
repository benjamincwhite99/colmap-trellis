"""VGGT-track mesh cleanup + STL export — a deliberately STANDALONE copy.

Per explicit instruction: reconstruction_pipeline.py (the COLMAP worker) is not
touched by the VGGT track, not even for a behavior-preserving refactor. Every
function here is a renamed, independent copy of the equivalent COLMAP-path
logic (fill_holes' repair ladder, _export_stl's gate, remove_artifacts'
largest-component keep) — duplicated on purpose so the two pipelines can never
collide or regress each other. The only things imported (read-only, unedited)
from reconstruction_pipeline.py are the parts that were already generic pure
functions before this track existed: Ctx, _print_transform, _printability,
_export_tri_target.

Naming: every function here ends in _vggt so nothing is ever ambiguous about
which pipeline it belongs to.
"""

from pathlib import Path

import numpy as np

from reconstruction_pipeline import Ctx, _export_tri_target, _print_transform, _printability


def _seal_mesh_vggt(m, taubin_iters: int = 8) -> tuple:
    """Watertight repair ladder + smoothing. Copy of fill_holes(ctx)'s ladder
    in reconstruction_pipeline.py, ctx-free: trimesh.fill_holes -> guarded
    pymeshfix -> Taubin smoothing -> normal fix. Returns (mesh, notes) where
    notes carries what the caller would otherwise need ctx.warn()/logs for."""
    import trimesh

    notes = {"meshfix_used": False, "meshfix_rejected": False, "meshfix_error": None}
    trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices.copy(), m.faces.copy())
            mf.repair()
            m2 = trimesh.Trimesh(mf.points, mf.faces)
            if m2.area >= 0.80 * m.area and len(m2.faces) >= 0.5 * len(m.faces):
                m = m2
                notes["meshfix_used"] = True
            else:
                notes["meshfix_rejected"] = True
        except Exception as e:
            notes["meshfix_error"] = str(e)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=0.53, iterations=taubin_iters)
    trimesh.repair.fix_normals(m)
    return m, notes


def _keep_largest_components_vggt(m, min_area_frac: float = 0.02,
                                   over_removal_guard: float = 0.60) -> tuple:
    """Copy of remove_artifacts(ctx)'s component-filtering pattern in
    reconstruction_pipeline.py: keep the largest connected face-group plus any
    group >= min_area_frac of it; skip (don't apply) if that would remove more
    than (1 - over_removal_guard) of the mesh's own area."""
    import trimesh

    face_groups = trimesh.graph.connected_components(
        edges=m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    if len(face_groups) <= 1:
        return m, {"components": len(face_groups), "skipped": True}
    face_areas = m.area_faces
    group_areas = np.array([face_areas[g].sum() for g in face_groups])
    keep_faces = np.concatenate(
        [g for g, a in zip(face_groups, group_areas) if a >= min_area_frac * group_areas.max()])
    kept_area = face_areas[keep_faces].sum()
    if kept_area >= over_removal_guard * m.area:
        m.update_faces(keep_faces)
        m.remove_unreferenced_vertices()
        return m, {"components": len(face_groups), "skipped": False}
    return m, {"components": len(face_groups), "skipped": True}


def decimate_target_vggt(tm, base_tris: int) -> tuple:
    """Thin re-export of the already-generic _export_tri_target (no copy
    needed — it never touched ctx/job_dir in the original)."""
    return _export_tri_target(tm, base_tris)


def _export_stl_vggt(ctx: Ctx, exports: Path, mesh_path: Path,
                      out_name: str = "model_vggt.stl") -> tuple:
    """Copy of _export_stl(ctx, exports) in reconstruction_pipeline.py, with
    an explicit mesh_path/out_name instead of the COLMAP path's hardcoded
    mesh/export.ply -> exports/model.stl. Uses its own log filename
    (ExportSTLVGGT.log, not GenerateExports.log) so the two pipelines' debug
    logs never interleave. _print_transform/_printability are reused as-is
    (already generic; ctx only needs .job_dir and .params for them)."""
    import trimesh

    m = trimesh.load(mesh_path, process=False)
    faces_before = len(m.faces)
    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    degen_removed = faces_before - len(m.faces)
    if not m.is_watertight:
        trimesh.repair.fill_holes(m)
    if not m.is_watertight:
        try:
            import pymeshfix
            mf = pymeshfix.MeshFix(m.vertices.copy(), m.faces.copy())
            mf.repair()
            m2 = trimesh.Trimesh(mf.points, mf.faces)
            if m2.area >= 0.80 * m.area and len(m2.faces) >= 0.5 * len(m.faces):
                m = m2
        except Exception as e:
            (ctx.d("logs") / "ExportSTLVGGT.log").open("a").write(f"\nmeshfix: {e}\n")
    trimesh.repair.fix_normals(m)
    report = {"degenerate_faces_removed": degen_removed}
    if not (m.is_watertight and m.is_winding_consistent):
        report.update({"watertight": bool(m.is_watertight),
                       "winding_consistent": bool(m.is_winding_consistent)})
        return None, report
    report.update(_print_transform(ctx, m))
    report.update(_printability(m))
    m.export(exports / out_name)
    return m, report


def _decimate_vggt(m, target_tris: int):
    """Adaptive-target quadric decimation, matching decimate_mesh(ctx)'s
    approach in reconstruction_pipeline.py: Open3D's simplify_quadric_decimation,
    only when the mesh actually exceeds the target (decimation never adds
    detail). Round-trips through Open3D since that's where the decimator
    lives; trimesh has no equivalent built in."""
    import open3d as o3d
    import trimesh

    if len(m.faces) <= target_tris:
        return m
    o3d_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(m.vertices),
                                         o3d.utility.Vector3iVector(m.faces))
    simplified = o3d_mesh.simplify_quadric_decimation(target_tris)
    return trimesh.Trimesh(np.asarray(simplified.vertices), np.asarray(simplified.triangles),
                           process=False)


def clean_and_export_vggt(ctx: Ctx, mesh_dir: Path, exports_dir: Path, raw_mesh,
                          export_tris: int = 300_000, out_name: str = "model_vggt.stl") -> dict:
    """Phase 5.3/5.4 orchestration: the full VGGT cleanup sequence from a raw
    TSDF-extracted mesh (vggt_fusion.integrate_tsdf's output) to a printable
    STL, reusing only the standalone _vggt helpers above plus the read-only
    _print_transform/_printability/_export_tri_target imports — no
    reconstruction_pipeline.py stage function is called directly.

    raw_mesh: an o3d.geometry.TriangleMesh (as returned by integrate_tsdf).
    Writes, in order (mirrors the COLMAP path's raw_highpoly -> clean_highpoly
    -> object_highpoly -> filled_highpoly naming so the two mesh/ trees read
    the same way):
      mesh/raw_tsdf_mesh_vggt.ply      (untouched TSDF output, debug)
      mesh/object_vggt_precleanup.ply  (after component-filter, before sealing)
      mesh/export_vggt.ply             (sealed + decimated, final geometry)
      exports/{out_name}               (via _export_stl_vggt's gate)
    """
    import open3d as o3d
    import trimesh

    o3d.io.write_triangle_mesh(str(mesh_dir / "raw_tsdf_mesh_vggt.ply"), raw_mesh)
    m = trimesh.load(mesh_dir / "raw_tsdf_mesh_vggt.ply", process=False)

    m.update_faces(m.nondegenerate_faces())
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()

    m, comp_notes = _keep_largest_components_vggt(m)
    m.export(mesh_dir / "object_vggt_precleanup.ply")

    m, seal_notes = _seal_mesh_vggt(m)

    target, detail_frac = decimate_target_vggt(m, export_tris)
    m = _decimate_vggt(m, target)

    export_path = mesh_dir / "export_vggt.ply"
    m.export(export_path)

    sealed, stl_report = _export_stl_vggt(ctx, exports_dir, export_path, out_name)

    return {
        "components": comp_notes,
        "seal": seal_notes,
        "decimate_target": target,
        "detail_frac": round(detail_frac, 4),
        "export_tris": len(m.faces),
        "stl": stl_report,
        "stl_ok": sealed is not None,
    }


def _demo():
    """ponytail: smallest runnable check for the repair/export ladder, mirrors
    test_gates.py's test_stl_repair_ladder/test_stl_normalization but against
    the standalone _vggt copies instead of the originals."""
    import shutil
    import tempfile
    import trimesh

    job = Path(tempfile.mkdtemp(prefix="vggt_mesh_export_demo_"))
    try:
        ctx = Ctx(job, {"tier": "preview"})
        m = trimesh.creation.icosphere(subdivisions=3)
        m.update_faces(~np.isin(np.arange(len(m.faces)), [0, 1, 2]))  # punch a hole
        assert not m.is_watertight

        m, notes = _seal_mesh_vggt(m)
        assert m.is_watertight, notes

        mesh_path = ctx.d("mesh") / "export_vggt.ply"
        m.export(mesh_path)
        exports = ctx.d("exports")
        sealed, report = _export_stl_vggt(ctx, exports, mesh_path)
        assert sealed is not None and (exports / "model_vggt.stl").exists(), report
        assert report["watertight"] and report["winding_consistent"], report
        assert abs(max(sealed.extents) - 100.0) < 1e-6, sealed.extents

        # Component keep: main body + a tiny far-away floater island.
        island = trimesh.Trimesh(
            vertices=np.array([[50.0, 0, 0], [50.0001, 0, 0], [50.0, 0.0001, 0]]),
            faces=np.array([[0, 1, 2]]))
        combo = trimesh.util.concatenate([trimesh.creation.icosphere(subdivisions=2), island])
        combo, comp_notes = _keep_largest_components_vggt(combo)
        assert comp_notes["components"] == 2 and not comp_notes["skipped"], comp_notes
        assert len(combo.faces) == len(trimesh.creation.icosphere(subdivisions=2).faces)

        target, detail = decimate_target_vggt(trimesh.creation.icosphere(subdivisions=4), base_tris=2000)
        assert target == 2000 and detail == 0.0, (target, detail)

        print("ok  vggt_mesh_export._demo")
    finally:
        shutil.rmtree(job, ignore_errors=True)


def _demo_full_pipeline():
    """End-to-end check of clean_and_export_vggt: a synthetic 'raw TSDF-like'
    mesh (holed + a tiny floater island + more triangles than the export
    budget) should come out sealed, floater-free, decimated, and exported as
    a watertight STL — exercising every step of Phase 5.3/5.4 in one pass."""
    import shutil
    import tempfile

    import open3d as o3d
    import trimesh

    job = Path(tempfile.mkdtemp(prefix="vggt_mesh_export_full_demo_"))
    try:
        ctx = Ctx(job, {"tier": "preview", "target_size_mm": 80.0})
        body = trimesh.creation.icosphere(subdivisions=4)  # 5120 faces
        body.update_faces(~np.isin(np.arange(len(body.faces)), [0, 1, 2]))  # hole
        island = trimesh.Trimesh(
            vertices=np.array([[50.0, 0, 0], [50.0001, 0, 0], [50.0, 0.0001, 0]]),
            faces=np.array([[0, 1, 2]]))
        raw = trimesh.util.concatenate([body, island])
        raw_o3d = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(raw.vertices),
                                            o3d.utility.Vector3iVector(raw.faces))

        mesh_dir, exports_dir = ctx.d("mesh"), ctx.d("exports")
        report = clean_and_export_vggt(ctx, mesh_dir, exports_dir, raw_o3d, export_tris=1000)

        assert (mesh_dir / "raw_tsdf_mesh_vggt.ply").exists()
        assert (mesh_dir / "object_vggt_precleanup.ply").exists()
        assert (mesh_dir / "export_vggt.ply").exists()
        assert report["stl_ok"], report
        assert (exports_dir / "model_vggt.stl").exists()
        # Punching 3 adjacent faces out of the icosphere isolates a 4th stray
        # sliver in addition to the hole, so this is 3 groups (main body +
        # island + stray sliver), not 2 — both non-main groups are far below
        # the 2%-of-largest area threshold and must both be dropped.
        assert report["components"]["components"] == 3, report["components"]
        assert not report["components"]["skipped"]       # floater+sliver must have been dropped
        assert report["export_tris"] <= 1000
        final = trimesh.load(exports_dir / "model_vggt.stl", force="mesh")
        assert abs(max(final.extents) - 80.0) < 1e-6, final.extents

        print("ok  vggt_mesh_export._demo_full_pipeline")
    finally:
        shutil.rmtree(job, ignore_errors=True)


if __name__ == "__main__":
    _demo()
    _demo_full_pipeline()
