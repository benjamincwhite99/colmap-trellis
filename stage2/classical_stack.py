"""Executable classical Stage 2 DAG for an existing parent reconstruction job.

The parent job owns capture intake, camera solving, dense COLMAP, masking and
the control mesh.  This module turns those measured artifacts into an isolated,
evidence-accounted Stage 2 candidate.  Every node is a real ``Stage2Runner``
step; optional research branches are recorded as routed-off instead of being
silently simulated.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any

import numpy as np

from .artifacts import RunArtifacts
from .backends.base import run_command
from .cameras import load_colmap_cameras
from .capture_audit import probe_video, timestamp_audit
from .colmap_evidence import DenseViewEvidence, read_consistency_graph, read_dense_array
from .contracts import CandidateSurface, CoordinateFrame, EvaluationReport, ScaleRecord, SurfaceEvidence
from .evidence import aggregate_to_samples, confidence_coverage
from .evaluation import evaluate_candidate, mesh_integrity
from .master_sdf import SparseEvidenceSDF
from .max_stack import STACK_ORDER, assemble, provenance_audit
from .runner import Stage2Runner, StepContext
from .surface_fit import FitScale, fit_surface


@dataclass(frozen=True)
class ClassicalStackConfig:
    base_triangles: int = 80_000
    target_triangles: int = 120_000
    evidence_per_view: int = 12_000
    sdf_resolution: int = 256
    evaluation_max_size: int = 512
    temporal_restore: bool = False

    def validate(self) -> "ClassicalStackConfig":
        if self.base_triangles < 5_000:
            raise ValueError("base_triangles must be at least 5,000")
        if self.target_triangles < self.base_triangles:
            raise ValueError("target_triangles must not be smaller than base_triangles")
        if self.evidence_per_view < 100:
            raise ValueError("evidence_per_view must be at least 100")
        if self.sdf_resolution < 32:
            raise ValueError("sdf_resolution must be at least 32")
        return self


def geometry_frame_names(paths: list[Path], held_out_names: list[str]) -> list[str]:
    held = set(held_out_names)
    names = [Path(path).name for path in paths if Path(path).name not in held]
    if set(names) & held:
        raise RuntimeError("held-out leakage in geometry frame list")
    return names


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
    return path


def _relative(ctx: StepContext, path: Path) -> str:
    return path.resolve().relative_to(ctx.artifacts.root).as_posix()


def _model_dir(job_dir: Path) -> Path:
    path = job_dir / "sfm" / "sparse" / "0"
    if not path.is_dir():
        raise FileNotFoundError(f"COLMAP model missing: {path}")
    return path


def _workspace(job_dir: Path) -> Path:
    path = job_dir / "dense" / "workspace"
    if not path.is_dir():
        raise FileNotFoundError(f"dense workspace missing: {path}")
    return path


def _dense_index(directory: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    paths = sorted(directory.glob("*.bin"),
                   key=lambda path: (not path.name.endswith(".geometric.bin"), path.name))
    for path in paths:
        suffix = next((value for value in (".geometric.bin", ".photometric.bin", ".bin")
                       if path.name.endswith(value)), None)
        if suffix is None:
            continue
        name = path.name[:-len(suffix)]
        result.setdefault(name, path)
        result.setdefault(Path(name).stem, path)
    return result


def _subsample_observation(observation: dict[str, np.ndarray], maximum: int,
                           seed: int) -> dict[str, np.ndarray]:
    count = len(observation["positions"])
    if count <= maximum:
        return observation
    keep = np.sort(np.random.default_rng(seed).choice(count, maximum, replace=False))
    offsets = observation["support_view_offsets"]
    support_ids: list[int] = []
    support_offsets = [0]
    for index in keep:
        support_ids.extend(observation["support_view_ids"][offsets[index]:offsets[index + 1]].tolist())
        support_offsets.append(len(support_ids))
    result = {name: np.asarray(value)[keep] for name, value in observation.items()
              if name not in {"support_view_offsets", "support_view_ids"}}
    result["support_view_offsets"] = np.asarray(support_offsets, np.int64)
    result["support_view_ids"] = np.asarray(support_ids, np.int32)
    return result


def _depth_observation(camera, depth: np.ndarray, normal: np.ndarray,
                       maximum: int, seed: int, view_id: int) -> dict[str, np.ndarray]:
    """Back-project a geometric map when COLMAP omits consistency graphs.

    Every observation records only its originating view.  Multi-view support is
    then earned when observations from distinct maps aggregate to one surface
    sample; no synthetic supporting view is introduced.
    """
    depth = np.asarray(depth)
    normal = np.asarray(normal)
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(normal).all(axis=2)
    row, col = np.where(valid)
    if len(row) > maximum:
        keep = np.sort(np.random.default_rng(seed).choice(len(row), maximum, replace=False))
        row, col = row[keep], col[keep]
    values = depth[row, col]
    uv = np.c_[col + 0.5, row + 0.5]
    positions = camera.unproject(uv, values)
    normals_world = normal[row, col] @ camera.world_to_camera[:3, :3]
    count = len(positions)
    return {
        "positions": positions, "normals": normals_world,
        "support_count": np.ones(count, np.int32),
        "support_view_offsets": np.arange(count + 1, dtype=np.int64),
        "support_view_ids": np.full(count, view_id, np.int32),
        "pixels": np.c_[row, col],
    }


def _collect_observations(job_dir: Path, maximum_per_view: int) -> tuple[list[dict], dict]:
    workspace = _workspace(job_dir)
    stereo = workspace / "stereo"
    cameras = load_colmap_cameras(workspace / "sparse")
    depths = _dense_index(stereo / "depth_maps")
    normals = _dense_index(stereo / "normal_maps")
    graphs = _dense_index(stereo / "consistency_graphs")
    observations, failures = [], {}
    for ordinal, (name, camera) in enumerate(sorted(cameras.items())):
        keys = (name, Path(name).stem)
        depth_path = next((depths[key] for key in keys if key in depths), None)
        normal_path = next((normals[key] for key in keys if key in normals), None)
        graph_path = next((graphs[key] for key in keys if key in graphs), None)
        if depth_path is None or normal_path is None:
            failures[name] = "missing depth or normal artifact"
            continue
        try:
            depth = read_dense_array(depth_path)
            normal = read_dense_array(normal_path)
            if normal.shape[:2] != depth.shape:
                raise ValueError("dense artifact dimensions disagree")
            height, width = depth.shape
            view = camera if (camera.width, camera.height) == (width, height) \
                else camera.rescale(width, height)
            if graph_path is not None:
                graph = read_consistency_graph(graph_path)
                if depth.shape != (graph.height, graph.width):
                    raise ValueError("dense map and graph dimensions disagree")
                observation = DenseViewEvidence(
                    view, depth, normal, graph, sorted(cameras)).backproject_supported()
                observation = _subsample_observation(observation, maximum_per_view, ordinal)
            else:
                observation = _depth_observation(
                    view, depth, normal, maximum_per_view, ordinal, camera.image_id or ordinal)
            if len(observation["positions"]):
                observations.append(observation)
        except Exception as exc:
            failures[name] = str(exc)
    if not observations:
        raise RuntimeError("no readable COLMAP geometric-consistency observations")
    return observations, {
        "views_available": len(cameras), "views_used": len(observations),
        "views_failed": len(failures), "failures": failures,
        "consistency_graph_views": sum(1 for name in cameras
                                       if name in graphs or Path(name).stem in graphs),
        "support_mode": ("consistency_graph" if graphs else "cross_view_depth_agreement"),
        "sampled_observations": int(sum(len(item["positions"]) for item in observations)),
    }


def _aggregate(mesh, observations: list[dict]) -> SurfaceEvidence:
    diagonal = float(np.linalg.norm(mesh.extents))
    return aggregate_to_samples(np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals),
                                observations, max(diagonal * 0.005, 1e-9),
                                estimator_id="colmap_geometric")


def _controlled_mesh(source: Path, output: Path, triangle_count: int):
    import open3d as o3d
    import trimesh

    output.parent.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(source, force="mesh", process=False)
    if len(mesh.faces) > triangle_count:
        legacy = o3d.io.read_triangle_mesh(str(source))
        legacy = legacy.simplify_quadric_decimation(triangle_count)
        o3d.io.write_triangle_mesh(str(output), legacy)
        mesh = trimesh.load(output, force="mesh", process=False)
    else:
        shutil.copy2(source, output)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.export(output)
    return mesh


def _confidence_debug(mesh, confidence: np.ndarray, output: Path) -> None:
    import trimesh

    colors = np.empty((len(confidence), 4), np.uint8)
    colors[:, 0] = np.clip(255 * (1 - confidence), 0, 255)
    colors[:, 1] = np.clip(255 * confidence, 0, 255)
    colors[:, 2] = 32
    colors[:, 3] = 255
    debug = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    debug.visual.vertex_colors = colors
    debug.export(output)


def _capture_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        job = ctx.artifacts.job_dir
        videos = sorted(path for path in (job / "raw").iterdir()
                        if path.suffix.lower() in {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"})
        probe = probe_video(videos[0]) if videos else {"frames": []}
        frame_index = json.loads((job / "metadata" / "frames_index.json").read_text())
        selection = json.loads((job / "metadata" / "selection_report.json").read_text())
        value = {"video": str(videos[0]) if videos else None,
                 "timestamp_audit": timestamp_audit(probe.get("frames", [])),
                 "decode": frame_index, "selection": selection,
                 "held_out_frames": list(ctx.held_out_frames)}
        output = _write_json(ctx.output_path("audit.json"), value)
        return {"outputs": [_relative(ctx, output)], "decoded_frames": frame_index.get("candidates"),
                "selected_frames": selection.get("kept")}
    return run


def _keyframe_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        cameras = load_colmap_cameras(_model_dir(ctx.artifacts.job_dir))
        ctx.assert_no_held_out(list(cameras))
        value = {"registered_views": len(cameras), "views": sorted(cameras),
                 "held_out_excluded": True}
        output = _write_json(ctx.output_path("solve.json"), value)
        return {"outputs": [_relative(ctx, output)], **value}
    return run


def _routed_off_step(name: str, reason: str):
    def run(ctx: StepContext):
        output = _write_json(ctx.output_path("routing.json"),
                             {"step": name, "status": "not_routed", "reason": reason})
        return {"outputs": [_relative(ctx, output)], "status": "not_routed", "reason": reason}
    return run


def _native_views_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        from PIL import Image

        workspace = _workspace(ctx.artifacts.job_dir)
        images = sorted((workspace / "images").iterdir())
        sizes = {}
        for image in images:
            with Image.open(image) as value:
                sizes[image.name] = list(value.size)
        ctx.assert_no_held_out(list(sizes))
        value = {"workspace": str(workspace), "views": len(images), "sizes": sizes,
                 "held_out_excluded": True}
        output = _write_json(ctx.output_path("workspace.json"), value)
        return {"outputs": [_relative(ctx, output)], "views": len(images),
                "maximum_dimension": max((max(size) for size in sizes.values()), default=0)}
    return run


def _dense_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        job = ctx.artifacts.job_dir
        source = job / "mesh" / "filled_highpoly.ply"
        if not source.is_file():
            source = job / "mesh" / "export.ply"
        output = ctx.output_path("base_surface.ply")
        mesh = _controlled_mesh(source, output, config.base_triangles)
        fused = job / "dense" / "fused.ply"
        if not fused.is_file():
            raise FileNotFoundError(fused)
        source_views = sorted(load_colmap_cameras(_workspace(job) / "sparse"))
        baseline = CandidateSurface(
            geometry_path=output.relative_to(job).as_posix(), frame=CoordinateFrame.COLMAP_WORLD,
            backend="colmap_poisson_control", backend_version="parent-control",
            source_views=source_views, triangle_budget=len(mesh.faces),
            evidence_coverage={"prior_only": 1.0},
        ).validate(job)
        baseline_json = ctx.artifacts.write_candidate(baseline)
        ctx.artifacts.set_alias("baseline", baseline.candidate_id)
        value = {"base_surface": _relative(ctx, output), "fused_cloud": str(fused),
                 "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
                 "baseline_candidate_id": baseline.candidate_id}
        summary = _write_json(ctx.output_path("candidate.json"), value)
        return {"outputs": [_relative(ctx, output), _relative(ctx, summary),
                            _relative(ctx, baseline_json)], **value}
    return run


def _evidence_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        import trimesh

        base = ctx.artifacts.resolve(ctx.upstream["dense_candidates"]["metrics"]["base_surface"])
        mesh = trimesh.load(base, force="mesh", process=False)
        observations, collection = _collect_observations(ctx.artifacts.job_dir, config.evidence_per_view)
        evidence = _aggregate(mesh, observations)
        path = ctx.artifacts.write_evidence("base_colmap", evidence)
        coverage = confidence_coverage(evidence)
        summary = _write_json(ctx.output_path("summary.json"),
                              {"collection": collection, "coverage": coverage,
                               "provenance": provenance_audit(evidence)})
        return {"outputs": [_relative(ctx, path), _relative(ctx, summary)],
                "evidence": _relative(ctx, path), "coverage": coverage,
                "collection": collection}
    return run


def _sdf_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        evidence_path = ctx.artifacts.resolve(ctx.upstream["surface_evidence"]["metrics"]["evidence"])
        evidence = SurfaceEvidence.from_npz(evidence_path)
        diagonal = float(np.linalg.norm(evidence.positions.max(0) - evidence.positions.min(0)))
        sdf = SparseEvidenceSDF.empty(evidence.positions.min(0) - 0.02 * diagonal,
                                      max(diagonal / config.sdf_resolution, 1e-9))
        rng = np.random.default_rng(0)
        prior_idx = rng.choice(len(evidence.positions), min(10_000, len(evidence.positions)), replace=False)
        sdf.integrate_oriented_points(evidence.positions[prior_idx], evidence.normals[prior_idx],
                                      np.full(len(prior_idx), 0.05), "prior", "low")
        measured = np.flatnonzero((evidence.support_count > 0) & (evidence.confidence > 0))
        if len(measured):
            measured = rng.choice(measured, min(30_000, len(measured)), replace=False)
            sdf.integrate_oriented_points(evidence.positions[measured], evidence.normals[measured],
                                          evidence.confidence[measured], "colmap", "mid",
                                          estimator_variance=np.nan_to_num(
                                              evidence.depth_dispersion[measured], nan=0, posinf=0))
        path = ctx.artifacts.resolve("evidence/master_sdf.npz")
        sdf.save(path)
        summary = _write_json(ctx.output_path("summary.json"),
                              {"voxels": len(sdf.coordinates), "measured_samples": len(measured),
                               "voxel_size": sdf.voxel_size})
        return {"outputs": [_relative(ctx, path), _relative(ctx, summary)],
                "master_sdf": _relative(ctx, path), "voxels": len(sdf.coordinates)}
    return run


def _adaptive_step(config: ClassicalStackConfig):
    def run(ctx: StepContext):
        import open3d as o3d
        from scipy.spatial import cKDTree
        import trimesh

        job = ctx.artifacts.job_dir
        base_path = ctx.artifacts.resolve(ctx.upstream["dense_candidates"]["metrics"]["base_surface"])
        base = trimesh.load(base_path, force="mesh", process=False)
        evidence = SurfaceEvidence.from_npz(
            ctx.artifacts.resolve(ctx.upstream["surface_evidence"]["metrics"]["evidence"]),
            expected_sample_ids=np.arange(len(base.vertices)))
        cloud = o3d.io.read_point_cloud(str(job / "dense" / "fused.ply"))
        points = np.asarray(cloud.points, float)
        normals = np.asarray(cloud.normals, float)
        if not len(points):
            raise RuntimeError("fused cloud is empty")
        if normals.shape != points.shape:
            cloud.estimate_normals()
            normals = np.asarray(cloud.normals, float)
        distance, index = cKDTree(points).query(np.asarray(base.vertices), workers=-1)
        target_points, target_normals = points[index], normals[index]
        diagonal = float(np.linalg.norm(base.extents))
        base_normals = np.asarray(base.vertex_normals)
        agreement = np.abs(np.sum(base_normals * target_normals, axis=1))
        valid = (distance <= 0.01 * diagonal) & (agreement >= 0.5)
        confidence = evidence.confidence * valid
        result = fit_surface(np.asarray(base.vertices), np.asarray(base.faces),
                             target_points, target_normals, confidence,
                             [FitScale(1.0, 12.0, 0.2, 0.0025 * diagonal, 3),
                              FitScale(1.0, 24.0, 0.5, 0.0010 * diagonal, 3)])
        fitted = trimesh.Trimesh(result.vertices, base.faces, process=False)
        # Spend the remaining topology budget on faces with measured residual.
        if len(fitted.faces) < config.target_triangles:
            from .adaptive_mesh import adaptive_subdivide, face_scores
            score = face_scores(fitted, confidence, distance, confidence, np.zeros(len(confidence)))
            fitted = adaptive_subdivide(fitted, score, config.target_triangles).mesh
        output = ctx.output_path("surface.ply")
        output.parent.mkdir(parents=True, exist_ok=True)
        fitted.export(output)
        # Topology changed: reproject all evidence instead of inheriting it.
        observations, collection = _collect_observations(job, config.evidence_per_view)
        final_evidence = _aggregate(fitted, observations)
        coverage = confidence_coverage(final_evidence)
        source_views = sorted(load_colmap_cameras(_workspace(job) / "sparse"))
        candidate = CandidateSurface(
            geometry_path=output.relative_to(job).as_posix(), frame=CoordinateFrame.COLMAP_WORLD,
            backend="stage2_classical_evidence_fit", backend_version="core-v1",
            source_views=source_views, triangle_budget=config.target_triangles,
            evidence_coverage=coverage,
            repair_history=[{"operation": "evidence_constrained_fit",
                             "frequency_layers": len(result.layers)}],
        ).validate(job)
        candidate_json = ctx.artifacts.write_candidate(candidate)
        evidence_path = ctx.artifacts.write_evidence(candidate.candidate_id, final_evidence)
        ctx.artifacts.set_alias("candidate", candidate.candidate_id)
        np.savez_compressed(ctx.output_path("frequency_layers.npz"),
                            base_vertices=np.asarray(base.vertices),
                            **{f"layer_{i}": layer for i, layer in enumerate(result.layers)})
        debug = ctx.artifacts.resolve(f"debug/{candidate.candidate_id}_confidence.ply")
        _confidence_debug(fitted, final_evidence.confidence, debug)
        diagnostics = _write_json(ctx.output_path("fit.json"),
                                  {"fit": result.diagnostics, "coverage": coverage,
                                   "collection": collection, "valid_correspondence_fraction": float(valid.mean())})
        outputs = [output, candidate_json, evidence_path, ctx.output_path("frequency_layers.npz"),
                   debug, diagnostics]
        return {"outputs": [_relative(ctx, path) for path in outputs],
                "candidate_id": candidate.candidate_id,
                "candidate_geometry": candidate.geometry_path,
                "evidence": _relative(ctx, evidence_path), "coverage": coverage,
                "triangles": len(fitted.faces), "fit": result.diagnostics}
    return run


def _normalize_heldouts(job: Path, held_names: tuple[str, ...], output: Path) -> None:
    from PIL import Image

    output.mkdir(parents=True, exist_ok=True)
    originals = job / "selected_frames" / "originals"
    geometry = job / "selected_frames" / "normalized"
    geometry_images = sorted(geometry.iterdir())
    if not geometry_images:
        raise RuntimeError("normalized geometry frames are missing")
    with Image.open(geometry_images[0]) as first:
        maximum = max(first.size)
    for name in held_names:
        with Image.open(originals / name) as image:
            scale = maximum / max(image.size)
            if scale < 1:
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
            image.save(output / name, format="PNG", compress_level=3)


def _heldout_cameras(job: Path, ctx: StepContext) -> tuple[dict, dict]:
    work = ctx.output_path("heldout_localization")
    work.mkdir(parents=True, exist_ok=True)
    images = work / "images"
    _normalize_heldouts(job, ctx.held_out_frames, images)
    database = work / "evaluation.db"
    shutil.copy2(job / "sfm" / "database.db", database)
    with sqlite3.connect(database) as connection:
        row = connection.execute("SELECT camera_id FROM images ORDER BY image_id LIMIT 1").fetchone()
    if row is None:
        raise RuntimeError("SfM database has no camera")
    image_list = work / "heldout.txt"
    image_list.write_text("\n".join(ctx.held_out_frames) + "\n")
    run_command(["colmap", "feature_extractor", "--database_path", database,
                 "--image_path", images, "--image_list_path", image_list,
                 "--ImageReader.existing_camera_id", str(row[0])])
    run_command(["colmap", "exhaustive_matcher", "--database_path", database])
    model = work / "model"
    model.mkdir(exist_ok=True)
    run_command(["colmap", "image_registrator", "--database_path", database,
                 "--input_path", _model_dir(job), "--output_path", model,
                 "--Mapper.ba_refine_focal_length", "false",
                 "--Mapper.ba_refine_principal_point", "false",
                 "--Mapper.ba_refine_extra_params", "false"])
    all_cameras = load_colmap_cameras(model)
    cameras = {name: camera for name, camera in all_cameras.items() if name in ctx.held_out_frames}
    return cameras, {"requested": len(ctx.held_out_frames), "localized": len(cameras),
                     "model": _relative(ctx, model)}


def _heldout_data(job: Path, ctx: StepContext, cameras: dict,
                  maximum: int) -> tuple[dict, dict]:
    from PIL import Image
    from rembg import new_session, remove

    session = new_session("isnet-general-use")
    images = ctx.output_path("heldout_localization/images")
    held, mask_stats = {}, {}
    for name, camera in cameras.items():
        image = Image.open(images / name).convert("RGB")
        mask = np.asarray(remove(image, session=session, only_mask=True)) > 127
        scale = min(1.0, maximum / max(camera.width, camera.height))
        width, height = max(1, round(camera.width * scale)), max(1, round(camera.height * scale))
        if (width, height) != (camera.width, camera.height):
            camera = camera.rescale(width, height)
            mask = np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST), bool)
        held[name] = {"camera": camera, "silhouette": mask}
        mask_stats[name] = float(mask.mean())
    return held, mask_stats


def _export_candidate(job: Path, artifacts: RunArtifacts, candidate: CandidateSurface,
                      scale: ScaleRecord) -> dict:
    import trimesh

    mesh = trimesh.load(job / candidate.geometry_path, force="mesh", process=False)
    exports = artifacts.resolve("exports")
    exports.mkdir(exist_ok=True)
    glb = exports / "model_hq.glb"
    glb.write_bytes(mesh.export(file_type="glb"))
    printable = mesh.copy()
    if scale.output_frame == CoordinateFrame.OUTPUT_MM:
        printable.apply_scale(float(scale.scale_factor))
        stl = exports / "model.stl"
    else:
        printable.apply_scale(1.0 / max(printable.extents))
        stl = exports / "model_normalized.stl"
    lo, hi = printable.bounds
    printable.apply_translation([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]])
    printable.export(stl)
    preview = artifacts.resolve("debug/turntable.png")
    root = Path(__file__).resolve().parents[2]
    if str(root) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(root))
    from render_glb import render_views
    render_views(mesh, preview, title="Stage 2 candidate")
    return {"glb": glb.relative_to(artifacts.root).as_posix(),
            "stl": stl.relative_to(artifacts.root).as_posix(),
            "preview": preview.relative_to(artifacts.root).as_posix()}


def _evaluation_step(config: ClassicalStackConfig, scale: ScaleRecord):
    def run(ctx: StepContext):
        job = ctx.artifacts.job_dir
        candidate_step = ("openmvs_refine" if "openmvs_refine" in ctx.upstream
                          else "adaptive_extract")
        adaptive = ctx.upstream[candidate_step]["metrics"]
        candidate_path = ctx.artifacts.resolve(
            f"candidates/{adaptive['candidate_id']}/candidate.json")
        candidate = CandidateSurface.from_dict(json.loads(candidate_path.read_text()), job)
        localization, heldout, errors = {}, {}, []
        try:
            cameras, localization = _heldout_cameras(job, ctx)
            heldout, mask_stats = _heldout_data(job, ctx, cameras, config.evaluation_max_size)
            localization["mask_area_fraction"] = mask_stats
        except Exception as exc:
            errors.append(f"held-out localization/evaluation unavailable: {exc}")
        report = evaluate_candidate(candidate, job, heldout,
                                    SurfaceEvidence.from_npz(ctx.artifacts.resolve(adaptive["evidence"])))
        report.metrics["held_out_localization"] = localization
        report.metrics["warnings"] = errors
        report.metrics["leakage_free"] = True
        ctx.artifacts.write_evaluation(report)
        exports = _export_candidate(job, ctx.artifacts, candidate, scale)
        summary = {"candidate_id": candidate.candidate_id, "geometry": candidate.geometry_path,
                   "exports": exports, "held_out_views": len(heldout),
                   "evaluation_warnings": errors, "mode": "record_only"}
        summary_path = ctx.artifacts.write_json("summary.json", summary)
        outputs = [ctx.artifacts.resolve(f"metrics/{candidate.candidate_id}.json"), summary_path,
                   *(ctx.artifacts.resolve(path) for path in exports.values())]
        return {"outputs": [_relative(ctx, path) for path in outputs], **summary}
    return run


def wire_classical_stack(runner: Stage2Runner, config: ClassicalStackConfig,
                         scale: ScaleRecord) -> Stage2Runner:
    config.validate()
    implementations = {
        "capture_audit": _capture_step(config),
        "keyframe_sfm": _keyframe_step(config),
        "auxiliary_registration": _routed_off_step(
            "auxiliary_registration", "core-v1 uses every non-held-out selected frame in the fixed solve"),
        "native_patch_views": _native_views_step(config),
        "temporal_restore": _routed_off_step(
            "temporal_restore", "disabled in core-v1; original decoded pixels remain authoritative"),
        "dense_candidates": _dense_step(config),
        "surface_evidence": _evidence_step(config),
        "master_sdf": _sdf_step(config),
        "prior_completion": _routed_off_step(
            "prior_completion", "no completion backend selected; Poisson closure remains prior-only"),
        "adaptive_extract": _adaptive_step(config),
        "record_only_evaluation": _evaluation_step(config, scale),
    }
    dependencies = {
        "adaptive_extract": ("prior_completion", "dense_candidates", "surface_evidence"),
    }
    return assemble(runner, implementations, dependencies=dependencies)


def run_classical_stack(job_dir: str | Path, run_id: str,
                        config: ClassicalStackConfig, scale: ScaleRecord,
                        code_paths: list[str | Path] | tuple[str | Path, ...] | None = None) -> dict:
    job = Path(job_dir).resolve()
    artifacts = RunArtifacts(job, run_id)
    manifest = json.loads((artifacts.root / "manifest.json").read_text())
    runner = Stage2Runner(job, run_id, manifest["profile"], manifest["held_out_frames"],
                          manifest["seeds"], scale,
                          dependency_report=manifest.get("dependencies", {}),
                          input_paths=[Path(path) for path in manifest.get("inputs", {})],
                          code_paths=code_paths)
    wire_classical_stack(runner, config, scale)
    results = runner.run()
    return {"run_id": run_id, "steps": {name: result["status"] for name, result in results.items()},
            "summary": results[STACK_ORDER[-1]]["metrics"]}
