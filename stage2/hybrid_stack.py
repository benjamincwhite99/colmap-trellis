"""Executable DA3 -> routed witnesses -> authoritative-SDF Stage 2 stack.

This is the fast/HQ branch.  It starts from a solved sparse camera graph and
does not require the parent COLMAP PatchMatch, fusion, Poisson, or mesh stages.
Optional research witnesses fail transparently and never masquerade as having
contributed evidence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .artifacts import RunArtifacts
from .backends import casdiffmvs, cumvs, gluemap, openmvs_refine, vggt_envelope
from .backends.da3 import DA3Config, infer_pose_conditioned
from .backends.vggt_envelope import VGGTEnvelopeConfig
from .cameras import CameraView, load_colmap_cameras
from .classical_stack import (
    ClassicalStackConfig, _confidence_debug, _evaluation_step, _relative, _write_json,
)
from .contracts import (
    CandidateSurface, CoordinateFrame, ScaleRecord, SurfaceEvidence, TransformRecord,
)
from .depth_observations import DepthObservation, load_index, write_index
from .evidence import aggregate_to_samples, confidence_coverage
from .master_sdf import SparseEvidenceSDF
from .patch_mvs import projected_crop, write_crops
from .runner import ExperimentStep, Stage2Runner, StepContext
from .sfm_router import choose_camera_backend
from .uncertainty_router import (
    RouterThresholds, connected_patches, route_faces, routing_report,
)


@dataclass(frozen=True)
class HybridStackConfig:
    da3: DA3Config = field(default_factory=DA3Config)
    use_vggt_envelope: bool = True
    vggt: VGGTEnvelopeConfig = field(default_factory=VGGTEnvelopeConfig)
    maximum_vggt_registration_p95_fraction: float = 0.10
    target_triangles: int = 500_000
    sdf_resolution: int = 256
    samples_per_observation: int = 25_000
    maximum_cumvs_patches: int = 8
    use_cumvs: bool = True
    cumvs_patch_ids: tuple[str, ...] = ()
    reuse_cumvs_run: str | None = None
    maximum_casdiff_patches: int = 4
    maximum_patch_views: int = 7
    minimum_cumvs_patch_faces: int = 1_500
    minimum_cumvs_crop_pixels: int = 768
    minimum_cumvs_witness_points: int = 128
    cumvs_patch_point_gate_voxels: float = 2.0
    cumvs_executable: str | None = None
    cumvs_max_image_size: int = 2400
    casdiff_repository: str | None = None
    casdiff_checkpoint: str | None = None
    casdiff_checkpoint_license: str | None = None
    casdiff_python: str | None = None
    gluemap_executable: str | None = None
    gluemap_config: str | None = None
    gluemap_backbone: str = "ALIKED_LIGHTGLUE"
    gluemap_checkpoint_licenses: dict[str, str] = field(default_factory=dict)
    reuse_da3_run: str | None = None
    reuse_vggt_run: str | None = None
    force_coarse_sdf_extraction: bool = False
    surface_taubin_iterations: int = 5
    maximum_surface_volume_drift_fraction: float = 0.005
    use_vggt_surface_fit: bool = True
    vggt_fit_max_correspondence_voxels: float = 2.0
    vggt_fit_max_displacement_voxels: float = 0.75
    vggt_fit_minimum_normal_cosine: float = 0.35
    vggt_fit_data_weight: float = 4.0
    vggt_fit_differential_weight: float = 4.0
    vggt_fit_laplacian_weight: float = 0.5
    cumvs_fusion_mode: str = "surface_residual"
    cumvs_fit_max_distance_voxels: float = 2.0
    cumvs_fit_max_displacement_voxels: float = 0.35
    maximum_fit_volume_drift_fraction: float = 0.01
    use_openmvs_refine: bool = True
    openmvs_refine_resolution_level: int = 1
    openmvs_refine_max_views: int = 6
    openmvs_refine_regularization_weight: float = 0.5
    openmvs_refine_rigidity_ratio: float = 0.95
    openmvs_refine_gradient_step: float = 20.02
    maximum_openmvs_volume_drift_fraction: float = 0.01
    write_detail_diagnostics: bool = False
    detail_baseline_run: str | None = None
    router: RouterThresholds = field(default_factory=RouterThresholds)

    def validate(self) -> "HybridStackConfig":
        self.da3.validate()
        if self.use_vggt_envelope:
            self.vggt.validate()
        if not 0 < self.maximum_vggt_registration_p95_fraction < 1:
            raise ValueError("VGGT registration limit must be a fraction in (0,1)")
        if self.target_triangles < 5_000:
            raise ValueError("target_triangles must be at least 5,000")
        if self.sdf_resolution < 32:
            raise ValueError("sdf_resolution must be at least 32")
        if self.samples_per_observation < 100:
            raise ValueError("samples_per_observation must be at least 100")
        if self.maximum_patch_views < 3:
            raise ValueError("patch reconstruction requires at least three views")
        if self.minimum_cumvs_patch_faces < 32:
            raise ValueError("CUMVS patches need at least 32 faces")
        if self.minimum_cumvs_crop_pixels < 32:
            raise ValueError("CUMVS crops need at least 32 pixels per side")
        if self.minimum_cumvs_witness_points < 3:
            raise ValueError("CUMVS witnesses need at least three points")
        if self.cumvs_patch_point_gate_voxels <= 0:
            raise ValueError("CUMVS patch point gate must be positive")
        if self.maximum_cumvs_patches < 0:
            raise ValueError("maximum CUMVS patches must be non-negative")
        if not 0 <= self.surface_taubin_iterations <= 50:
            raise ValueError("surface_taubin_iterations must be in [0, 50]")
        if not 0 < self.maximum_surface_volume_drift_fraction <= 0.05:
            raise ValueError("maximum surface volume drift must be in (0, 0.05]")
        if self.use_vggt_surface_fit and not self.use_vggt_envelope:
            raise ValueError("VGGT surface fitting requires the VGGT envelope")
        if self.vggt_fit_max_correspondence_voxels <= 0:
            raise ValueError("VGGT fit correspondence gate must be positive")
        if self.vggt_fit_max_displacement_voxels <= 0:
            raise ValueError("VGGT fit displacement gate must be positive")
        if not 0 <= self.vggt_fit_minimum_normal_cosine <= 1:
            raise ValueError("VGGT fit normal cosine must be in [0, 1]")
        if min(self.vggt_fit_data_weight, self.vggt_fit_differential_weight,
               self.vggt_fit_laplacian_weight) <= 0:
            raise ValueError("VGGT fit objective weights must be positive")
        if self.cumvs_fusion_mode not in {"sdf", "surface_residual"}:
            raise ValueError("cumvs_fusion_mode must be 'sdf' or 'surface_residual'")
        if self.cumvs_fit_max_distance_voxels <= 0:
            raise ValueError("CUMVS fit distance gate must be positive")
        if self.cumvs_fit_max_displacement_voxels <= 0:
            raise ValueError("CUMVS fit displacement gate must be positive")
        if not 0 < self.maximum_fit_volume_drift_fraction <= 0.05:
            raise ValueError("maximum fit volume drift must be in (0, 0.05]")
        if self.openmvs_refine_resolution_level < 0:
            raise ValueError("OpenMVS resolution level must be non-negative")
        if self.openmvs_refine_max_views < 2:
            raise ValueError("OpenMVS refinement requires at least two views")
        if self.openmvs_refine_regularization_weight <= 0:
            raise ValueError("OpenMVS regularization weight must be positive")
        if not 0 <= self.openmvs_refine_rigidity_ratio <= 1:
            raise ValueError("OpenMVS rigidity ratio must be in [0, 1]")
        if self.openmvs_refine_gradient_step <= 1:
            raise ValueError("OpenMVS gradient-step must encode iterations and step")
        if not 0 < self.maximum_openmvs_volume_drift_fraction <= 0.05:
            raise ValueError("OpenMVS volume drift must be in (0, 0.05]")
        if len(set(self.cumvs_patch_ids)) != len(self.cumvs_patch_ids):
            raise ValueError("CUMVS patch selection contains duplicates")
        if not self.use_cumvs and self.cumvs_patch_ids:
            raise ValueError("cannot select CUMVS patches while CUMVS is disabled")
        return self


def _job_inputs(job: Path, held_out: tuple[str, ...], model_dir: Path | None = None):
    model = model_dir or job / "sfm" / "sparse" / "0"
    cameras_by_name = load_colmap_cameras(model)
    images = job / "selected_frames" / "normalized"
    held = set(held_out)
    names = sorted(name for name in cameras_by_name
                   if name not in held and (images / name).is_file())
    if len(names) < 3:
        raise RuntimeError("hybrid stack needs at least three non-held-out registered images")
    paths, cameras = [], []
    from PIL import Image
    for name in names:
        path = images / name
        with Image.open(path) as image:
            width, height = image.size
        camera = cameras_by_name[name]
        if (camera.width, camera.height) != (width, height):
            camera = camera.rescale(width, height)
        paths.append(path)
        cameras.append(camera)
    return paths, cameras, model


def _mask_path(mask_dir: Path, frame_name: str) -> Path | None:
    path = mask_dir / f"{Path(frame_name).stem}.png"
    return path if path.is_file() else None


def _resolved_cumvs_executable(explicit: str | None) -> str | None:
    candidates = [explicit, os.environ.get("CUMVS_EXECUTABLE"),
                  shutil.which("app_patch_match_mvs"),
                  Path.home() / "cuda-multi-view-stereo" / "build-sm120" /
                  "samples" / "app_patch_match_mvs"]
    for value in candidates:
        if value and Path(value).is_file():
            return str(Path(value))
    return None


def _existing_run_root(job: Path, run_id: str) -> Path:
    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                         for c in run_id):
        raise ValueError("reused run ID may contain only letters, digits, '-' and '_'")
    root = (job / "stage2" / "runs" / run_id).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"reused Stage 2 run not found: {root}")
    return root


def apply_object_masks(mask_dir: Path, observations: list[DepthObservation]) -> dict:
    """Clip estimator depths to masks in the estimator's exact pixel grid."""
    from PIL import Image

    used, missing = 0, []
    for observation in observations:
        path = _mask_path(mask_dir, observation.frame_name)
        if path is None:
            missing.append(observation.frame_name)
            continue
        mask = Image.open(path).convert("L").resize(
            (observation.camera.width, observation.camera.height), Image.Resampling.NEAREST)
        value = np.asarray(mask) > 127
        observation.valid_mask = np.asarray(observation.valid_mask, bool) & value
        used += 1
    return {"masks_used": used, "masks_missing": missing,
            "mask_required_for_integration": True, "mask_dir": str(mask_dir)}


def _native_space_masks(image_paths: list[Path], output: Path) -> dict:
    """Generate masks on the exact sparse/DA3 source pixels, never by resize."""
    from PIL import Image
    from rembg import new_session, remove

    output.mkdir(parents=True, exist_ok=True)
    session = new_session("isnet-general-use")
    areas = {}
    for path in image_paths:
        mask = np.asarray(remove(Image.open(path).convert("RGB"), session=session,
                                 only_mask=True)) > 127
        destination = output / f"{path.stem}.png"
        Image.fromarray((mask * 255).astype(np.uint8)).save(destination)
        areas[path.name] = float(mask.mean())
    report = {"backend": "isnet-general-use", "pixel_space": "sparse_normalized",
              "frames": len(areas), "median_area": float(np.median(list(areas.values()))),
              "areas": areas,
              "note": "VGGT envelope integration remains a separate coarse-volume witness"}
    (output / "mask_stats.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def observations_for_evidence(observations: list[DepthObservation], maximum: int,
                              seed: int = 0) -> list[dict[str, np.ndarray]]:
    result = []
    for ordinal, observation in enumerate(observations):
        samples = observation.oriented_samples(maximum, seed + ordinal)
        count = len(samples["positions"])
        view_id = observation.camera.image_id
        if view_id is None:
            view_id = ordinal
        result.append({
            "positions": samples["positions"], "normals": samples["normals"],
            "support_view_offsets": np.arange(count + 1, dtype=np.int64),
            "support_view_ids": np.full(count, int(view_id), np.int32),
            "projected_footprint": samples["confidence"],
            "mask_boundary_confidence": samples["confidence"],
            "appearance_stability": np.clip(1.0 - samples["variance"], 0, 1),
        })
    return result


def _new_sdf(observations: list[DepthObservation], resolution: int,
             maximum: int) -> SparseEvidenceSDF:
    samples = [item.oriented_samples(maximum, index)["positions"]
               for index, item in enumerate(observations)]
    points = np.concatenate([value for value in samples if len(value)], axis=0)
    lo, hi = np.percentile(points, [0.5, 99.5], axis=0)
    diagonal = float(np.linalg.norm(hi - lo))
    padding = max(diagonal * 0.03, 1e-8)
    return SparseEvidenceSDF.empty(lo - padding, max(diagonal / resolution, 1e-9))


def fuse_da3_depth_rays(observations: list[DepthObservation], resolution: int):
    """Fuse camera-z maps as rays before any surface-oriented SDF closure."""
    import open3d as o3d
    import trimesh

    sampled = [value.oriented_samples(5_000, index)["positions"]
               for index, value in enumerate(observations)]
    points = np.concatenate([value for value in sampled if len(value)])
    lo, hi = np.percentile(points, [0.5, 99.5], axis=0)
    diagonal = float(np.linalg.norm(hi - lo))
    voxel = max(diagonal / resolution, 1e-9)
    valid_depths = np.concatenate([
        value.depth[value.valid_mask & (value.confidence > 0)]
        for value in observations])
    depth_trunc = float(np.percentile(valid_depths, 99.5))
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=4 * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
    integrated = 0
    for observation in observations:
        valid = observation.valid_mask & (observation.confidence > 0) & \
            (observation.depth <= depth_trunc)
        depth = np.where(valid, observation.depth, 0).astype(np.float32)
        color = np.zeros((*depth.shape, 3), np.uint8)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color), o3d.geometry.Image(np.ascontiguousarray(depth)),
            depth_scale=1.0, depth_trunc=depth_trunc, convert_rgb_to_intensity=False)
        k = observation.camera.intrinsic
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            observation.camera.width, observation.camera.height,
            float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
        volume.integrate(rgbd, intrinsic, observation.camera.world_to_camera)
        integrated += 1
    raw = volume.extract_triangle_mesh()
    if not len(raw.triangles):
        raise RuntimeError("DA3 ray TSDF produced an empty surface")
    raw.compute_vertex_normals()
    mesh = trimesh.Trimesh(np.asarray(raw.vertices), np.asarray(raw.triangles), process=True)
    components = list(mesh.split(only_watertight=False))
    components.sort(key=lambda value: float(value.area), reverse=True)
    mesh = components[0]
    trimesh.repair.fix_normals(mesh)
    return mesh, {"method": "camera_ray_tsdf", "frames_integrated": integrated,
                  "voxel_size": voxel, "depth_trunc_p99_5": depth_trunc,
                  "components_before_largest_keep": len(components),
                  "raw_triangles": len(raw.triangles),
                  "largest_component_triangles": len(mesh.faces)}


def _integrate_observations(sdf: SparseEvidenceSDF,
                            observations: list[DepthObservation], maximum: int,
                            source: str | None = None) -> list[dict]:
    samples = [value.oriented_samples(maximum, index)
               for index, value in enumerate(observations)]
    nonempty = [value for value in samples if len(value["positions"])]
    if not nonempty:
        raise RuntimeError("depth observations contain no valid oriented samples")
    all_points = np.concatenate([value["positions"] for value in nonempty])
    lo, hi = np.percentile(all_points, [0.5, 99.5], axis=0)
    padding = 0.03 * float(np.linalg.norm(hi - lo))
    clipped = []
    for value in nonempty:
        keep = np.all((value["positions"] >= lo - padding) &
                      (value["positions"] <= hi + padding), axis=1)
        clipped.append({name: array[keep] for name, array in value.items()})
    clipped = [value for value in clipped if len(value["positions"])]
    resolved = source or "da3"
    sdf.integrate_oriented_points(
        np.concatenate([value["positions"] for value in clipped]),
        np.concatenate([value["normals"] for value in clipped]),
        np.concatenate([value["confidence"] for value in clipped]),
        resolved, observations[0].frequency_band,
        estimator_variance=np.concatenate([value["variance"] for value in clipped]),
    )
    return [{"frame": observation.frame_name, "source": resolved,
             "samples": len(sample["positions"]), "split": observation.split_id,
             "robust_object_clip": "per-axis p0.5-p99.5 plus 3% bbox diagonal"}
            for observation, sample in zip(observations, samples)]


def _decimate_conforming(mesh, target: int):
    """Reduce a closed mesh without ever adding face-local T-junctions."""
    if len(mesh.faces) <= target:
        return mesh
    import open3d as o3d
    import trimesh
    value = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
    value = value.simplify_quadric_decimation(target)
    result = trimesh.Trimesh(np.asarray(value.vertices), np.asarray(value.triangles), process=True)
    trimesh.repair.fix_normals(result)
    return result


def _regularize_surface(mesh, iterations: int, maximum_volume_drift: float):
    """Remove voxel terracing without changing topology or inventing triangles."""
    if iterations == 0:
        return mesh, {"status": "disabled", "iterations": 0}
    import open3d as o3d
    import trimesh
    vertices = np.asarray(mesh.vertices, float)
    faces = np.asarray(mesh.faces, np.int32)
    source_volume = float(abs(mesh.volume))
    value = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(faces))
    value.compute_vertex_normals()
    value = value.filter_smooth_taubin(
        number_of_iterations=iterations, lambda_filter=0.5, mu=-0.53)
    result = trimesh.Trimesh(
        np.asarray(value.vertices), np.asarray(value.triangles), process=False)
    trimesh.repair.fix_normals(result)
    displacement = np.linalg.norm(np.asarray(result.vertices) - vertices, axis=1)
    result_volume = float(abs(result.volume))
    volume_delta = ((result_volume - source_volume) / source_volume
                    if source_volume > 1e-12 else 0.0)
    report = {
        "status": "applied", "method": "taubin", "iterations": iterations,
        "lambda": 0.5, "mu": -0.53,
        "vertices": int(len(result.vertices)), "triangles": int(len(result.faces)),
        "watertight_before": bool(mesh.is_watertight),
        "watertight_after": bool(result.is_watertight),
        "volume_delta_fraction": float(volume_delta),
        "displacement_mean": float(displacement.mean()),
        "displacement_p95": float(np.quantile(displacement, 0.95)),
        "displacement_max": float(displacement.max()),
    }
    if report["watertight_before"] and not report["watertight_after"]:
        raise RuntimeError("surface regularization broke watertight topology")
    if abs(volume_delta) > maximum_volume_drift:
        raise RuntimeError(
            f"surface regularization volume drift {volume_delta:.6f} exceeds "
            f"limit {maximum_volume_drift:.6f}")
    return result, report


def _open3d_mesh(mesh):
    import open3d as o3d
    value = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, float)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, np.int32)))
    value.compute_vertex_normals()
    return value


def _closest_surface_targets(target_mesh, queries: np.ndarray):
    """Return closest surface positions, face normals, distances, and hit validity."""
    import open3d as o3d
    legacy = _open3d_mesh(target_mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    result = scene.compute_closest_points(
        o3d.core.Tensor(np.asarray(queries, np.float32)))
    points = result["points"].numpy().astype(float)
    primitive_ids = result["primitive_ids"].numpy().astype(np.int64)
    face_normals = np.asarray(target_mesh.face_normals, float)
    valid = (primitive_ids >= 0) & (primitive_ids < len(face_normals))
    normals = np.zeros_like(points)
    normals[valid] = face_normals[primitive_ids[valid]]
    distance = np.linalg.norm(points - np.asarray(queries, float), axis=1)
    valid &= np.isfinite(points).all(1) & np.isfinite(normals).all(1) & np.isfinite(distance)
    return points, normals, distance, valid


def _fit_guarded(mesh, target_points: np.ndarray, target_normals: np.ndarray,
                 confidence: np.ndarray, scales, label: str,
                 maximum_volume_drift: float):
    """Apply a bounded fit while preserving the carrier topology and audit trail."""
    import trimesh
    from .surface_fit import fit_surface
    before = np.asarray(mesh.vertices, float).copy()
    before_volume = float(abs(mesh.volume))
    result = fit_surface(before, np.asarray(mesh.faces), target_points, target_normals,
                         confidence, scales)
    raw_layer = np.asarray(result.vertices) - before

    def candidate(layer: np.ndarray, scale: float = 1.0):
        value = trimesh.Trimesh(before + scale * layer,
                                np.asarray(mesh.faces), process=False)
        trimesh.repair.fix_normals(value)
        volume = float(abs(value.volume))
        delta = ((volume - before_volume) / before_volume
                 if before_volume > 1e-12 else 0.0)
        return value, delta

    fitted, unconstrained_volume_delta = candidate(raw_layer)
    constrained_layer = raw_layer.copy()
    normal_bias_correction = 0.0
    if abs(unconstrained_volume_delta) > maximum_volume_drift:
        direction = float(np.sign(unconstrained_volume_delta))
        carrier_normals = np.asarray(mesh.vertex_normals, float)
        normal_component = np.sum(raw_layer * carrier_normals, axis=1)
        eligible = (confidence > 0) & (direction * normal_component > 0)
        maximum_correction = float(
            np.max(direction * normal_component[eligible], initial=0))

        def remove_bias(amount: float):
            correction = np.zeros(len(before), float)
            correction[eligible] = np.minimum(
                amount, direction * normal_component[eligible])
            layer = raw_layer - direction * correction[:, None] * carrier_normals
            value, delta = candidate(layer)
            return layer, value, delta

        if maximum_correction > 0:
            high_layer, high_mesh, high_delta = remove_bias(maximum_correction)
            if direction * high_delta <= maximum_volume_drift:
                low, high = 0.0, maximum_correction
                for _ in range(24):
                    middle = (low + high) / 2.0
                    _, _, middle_delta = remove_bias(middle)
                    if direction * middle_delta > maximum_volume_drift:
                        low = middle
                    else:
                        high = middle
                normal_bias_correction = high
                constrained_layer, fitted, volume_delta = remove_bias(high)
            else:
                normal_bias_correction = maximum_correction
                constrained_layer, fitted, volume_delta = high_layer, high_mesh, high_delta
        else:
            volume_delta = unconstrained_volume_delta
    else:
        volume_delta = unconstrained_volume_delta
    constraint_scale = 1.0
    if abs(volume_delta) > maximum_volume_drift:
        low, high = 0.0, 1.0
        for _ in range(24):
            middle = (low + high) / 2.0
            _, middle_delta = candidate(constrained_layer, middle)
            if abs(middle_delta) <= maximum_volume_drift:
                low = middle
            else:
                high = middle
        constraint_scale = low
        fitted, volume_delta = candidate(constrained_layer, constraint_scale)
    movement = np.linalg.norm(np.asarray(fitted.vertices) - before, axis=1)
    report = {
        "status": "applied", "label": label,
        "supported_vertices": int(np.count_nonzero(confidence > 0)),
        "supported_fraction": float(np.mean(confidence > 0)),
        "confidence_mean_supported": (float(np.mean(confidence[confidence > 0]))
                                      if np.any(confidence > 0) else 0.0),
        "motion_mean": float(movement.mean()),
        "motion_p95": float(np.quantile(movement, 0.95)),
        "motion_max": float(movement.max(initial=0)),
        "volume_delta_fraction": float(volume_delta),
        "unconstrained_volume_delta_fraction": float(unconstrained_volume_delta),
        "normal_bias_correction": float(normal_bias_correction),
        "volume_constraint_scale": float(constraint_scale),
        "watertight_before": bool(mesh.is_watertight),
        "watertight_after": bool(fitted.is_watertight),
        "winding_consistent_after": bool(fitted.is_winding_consistent),
        "scales": result.diagnostics,
    }
    if report["watertight_before"] and not report["watertight_after"]:
        raise RuntimeError(f"{label} fit broke watertight topology")
    if not report["winding_consistent_after"]:
        raise RuntimeError(f"{label} fit broke winding consistency")
    if abs(volume_delta) > maximum_volume_drift + 1e-8:
        raise RuntimeError(
            f"{label} fit volume drift {volume_delta:.6f} exceeds "
            f"limit {maximum_volume_drift:.6f}")
    return fitted, np.asarray(fitted.vertices) - before, report


def _fit_mesh_to_surface(mesh, target_mesh, voxel_size: float,
                         maximum_correspondence_voxels: float,
                         maximum_displacement_voxels: float,
                         minimum_normal_cosine: float,
                         data_weight: float,
                         differential_weight: float,
                         laplacian_weight: float,
                         maximum_volume_drift: float):
    """Fit a closed topology carrier to a finer open surface without projection."""
    from .surface_fit import FitScale
    vertices = np.asarray(mesh.vertices, float)
    points, normals, distance, hit = _closest_surface_targets(target_mesh, vertices)
    base_normals = np.asarray(mesh.vertex_normals, float)
    cosine = np.abs(np.sum(base_normals * normals, axis=1))
    maximum_distance = maximum_correspondence_voxels * voxel_size
    valid = hit & (distance <= maximum_distance) & (cosine >= minimum_normal_cosine)
    confidence = np.zeros(len(vertices), float)
    confidence[valid] = np.square(np.clip(1.0 - distance[valid] / maximum_distance, 0, 1))
    confidence[valid] *= np.clip(
        (cosine[valid] - minimum_normal_cosine) /
        max(1.0 - minimum_normal_cosine, 1e-9), 0, 1)
    if int(np.count_nonzero(confidence > 0)) < max(128, int(0.01 * len(vertices))):
        raise RuntimeError("VGGT carrier fit has insufficient compatible surface support")
    total = maximum_displacement_voxels * voxel_size
    scales = [
        FitScale(data_weight, differential_weight, laplacian_weight,
                 total * (2.0 / 3.0), 4),
        FitScale(data_weight, differential_weight * 2.0, laplacian_weight * 2.0,
                 total * (1.0 / 3.0), 4),
    ]
    fitted, layer, report = _fit_guarded(
        mesh, points, normals, confidence, scales, "vggt_low_frequency",
        maximum_volume_drift)
    report.update({
        "maximum_correspondence_distance": float(maximum_distance),
        "distance_p95_supported": float(np.quantile(distance[confidence > 0], 0.95)),
        "minimum_normal_cosine": float(minimum_normal_cosine),
        "maximum_total_displacement": float(total),
        "objective_weights": {"data": float(data_weight),
                              "differential": float(differential_weight),
                              "laplacian": float(laplacian_weight)},
    })
    return fitted, layer, report


def _fit_mesh_to_cumvs_points(mesh, points: np.ndarray, normals: np.ndarray,
                              point_confidence: np.ndarray, voxel_size: float,
                              maximum_distance_voxels: float,
                              maximum_displacement_voxels: float,
                              maximum_volume_drift: float):
    """Apply sparse CUMVS witnesses as a local residual, never as global topology."""
    from scipy.spatial import cKDTree
    from .surface_fit import FitScale
    vertices = np.asarray(mesh.vertices, float)
    points = np.asarray(points, float)
    normals = np.asarray(normals, float)
    point_confidence = np.clip(np.asarray(point_confidence, float), 0, 1)
    if not len(points):
        return mesh, np.zeros_like(vertices), {"status": "skipped", "reason": "no witnesses"}
    distance, index = cKDTree(points).query(vertices, workers=-1)
    targets, target_normals = points[index], normals[index]
    cosine = np.abs(np.sum(np.asarray(mesh.vertex_normals) * target_normals, axis=1))
    maximum_distance = maximum_distance_voxels * voxel_size
    valid = np.isfinite(distance) & (distance <= maximum_distance) & (cosine >= 0.35)
    confidence = np.zeros(len(vertices), float)
    confidence[valid] = point_confidence[index[valid]] * np.square(
        np.clip(1.0 - distance[valid] / maximum_distance, 0, 1))
    if int(np.count_nonzero(confidence > 0)) < 3:
        return mesh, np.zeros_like(vertices), {
            "status": "skipped", "reason": "insufficient vertex support",
            "supported_vertices": int(np.count_nonzero(confidence > 0))}
    total = maximum_displacement_voxels * voxel_size
    scales = [FitScale(2.0, 16.0, 0.5, total, 4)]
    fitted, layer, report = _fit_guarded(
        mesh, targets, target_normals, confidence, scales, "cumvs_mid_frequency",
        maximum_volume_drift)
    report.update({"witness_points": int(len(points)),
                   "maximum_correspondence_distance": float(maximum_distance),
                   "maximum_total_displacement": float(total)})
    return fitted, layer, report


def _face_mean(vertex_values: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return np.asarray(vertex_values)[np.asarray(faces)].mean(axis=1)


def _high_value(mesh, residual: np.ndarray) -> np.ndarray:
    curvature = np.zeros(len(mesh.faces), float)
    if len(mesh.face_adjacency):
        angles = np.asarray(mesh.face_adjacency_angles, float)
        for pair, angle in zip(mesh.face_adjacency, angles):
            curvature[pair] = np.maximum(curvature[pair], angle)
    area = np.asarray(mesh.area_faces, float)
    area = area / max(float(np.quantile(area, 0.95)), 1e-12)
    return curvature + np.clip(area, 0, 1) + np.asarray(residual, float)


def _expand_surface_patch(mesh, patch: dict, target_faces: int) -> dict:
    """Grow a routed seed into a reconstructable local surface neighborhood."""
    face_count = len(mesh.faces)
    seeds = np.asarray(patch["face_ids"], int)
    if not len(seeds):
        raise ValueError("cannot expand an empty surface patch")
    target = min(face_count, max(int(target_faces), len(seeds)))
    neighbors = [[] for _ in range(face_count)]
    for left, right in np.asarray(mesh.face_adjacency, int):
        neighbors[int(left)].append(int(right))
        neighbors[int(right)].append(int(left))
    selected = set(int(value) for value in seeds)
    frontier = list(sorted(selected))
    cursor = 0
    while cursor < len(frontier) and len(selected) < target:
        face = frontier[cursor]
        cursor += 1
        for neighbor in neighbors[face]:
            if neighbor in selected:
                continue
            selected.add(neighbor)
            frontier.append(neighbor)
            if len(selected) >= target:
                break
    faces = np.asarray(sorted(selected), int)
    result = dict(patch)
    result["seed_face_ids"] = seeds.tolist()
    result["face_ids"] = faces.tolist()
    result["vertex_ids"] = np.unique(np.asarray(mesh.faces)[faces].ravel()).tolist()
    result["seed_faces"] = int(len(seeds))
    result["faces"] = int(len(faces))
    result["expanded_for_reconstruction"] = len(faces) > len(seeds)
    return result


def _expand_distinct_patches(mesh, patches: list[dict], target_faces: int,
                             maximum: int) -> list[dict]:
    result, occupied = [], set()
    for patch in patches:
        expanded = _expand_surface_patch(mesh, patch, target_faces)
        faces = set(expanded["face_ids"])
        overlap = len(faces & occupied) / max(len(faces), 1)
        if overlap > 0.5:
            continue
        expanded["overlap_with_earlier"] = float(overlap)
        result.append(expanded)
        occupied.update(faces)
        if len(result) >= maximum:
            break
    for index, patch in enumerate(result):
        patch["patch_id"] = f"patch_{index:04d}_{patch['backend']}"
    return result


def _patch_crops(job: Path, mesh, patch: dict, cameras: list[CameraView],
                 maximum: int, output: Path, minimum_pixels: int = 320):
    vertices = np.asarray(mesh.vertices)[np.asarray(patch["vertex_ids"], int)]
    centroid = vertices.mean(0)
    candidates = []
    for camera in cameras:
        uv, _, valid = camera.project(vertices)
        inside = valid & (uv[:, 0] >= 0) & (uv[:, 0] < camera.width) & \
            (uv[:, 1] >= 0) & (uv[:, 1] < camera.height)
        visible_fraction = float(inside.mean())
        if int(inside.sum()) < 32 or visible_fraction < 0.2:
            continue
        try:
            crop = projected_crop(camera, vertices[inside], padding_fraction=0.2,
                                  minimum_size=minimum_pixels)
        except ValueError:
            continue
        x0, y0, x1, y1 = crop.box
        direction = camera.center - centroid
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        base_score = visible_fraction * np.sqrt((x1 - x0) * (y1 - y0))
        candidates.append({"base": float(base_score), "crop": crop,
                           "direction": direction})
    if not candidates:
        return None
    candidates.sort(key=lambda item: item["base"], reverse=True)
    selected = [candidates.pop(0)]
    while candidates and len(selected) < maximum:
        best_index, best_score = 0, -np.inf
        for index, item in enumerate(candidates):
            diversity = min(1.0 - float(np.dot(item["direction"], chosen["direction"]))
                            for chosen in selected)
            score = item["base"] * (0.5 + 0.5 * diversity)
            if score > best_score:
                best_index, best_score = index, score
        selected.append(candidates.pop(best_index))
    crops = [item["crop"] for item in selected]
    if len(crops) < 3:
        return None
    crop_dir = output / "images"
    write_crops(crops, job / "selected_frames" / "normalized", crop_dir)
    return crops, [crop_dir / crop.frame_name for crop in crops], vertices


def _filter_cloud_by_masks(mask_dir: Path, points: np.ndarray,
                           cameras: list[CameraView]) -> np.ndarray:
    """Retain points supported inside at least two available object masks."""
    from PIL import Image

    support = np.zeros(len(points), np.int16)
    available = 0
    for camera in cameras:
        path = _mask_path(mask_dir, camera.name)
        if path is None:
            continue
        available += 1
        mask = np.asarray(Image.open(path).convert("L").resize(
            (camera.width, camera.height), Image.Resampling.NEAREST)) > 127
        uv, _, valid = camera.project(points)
        xy = np.rint(uv).astype(int)
        inside = valid & (xy[:, 0] >= 0) & (xy[:, 0] < camera.width) & \
            (xy[:, 1] >= 0) & (xy[:, 1] < camera.height)
        selected = np.flatnonzero(inside)
        support[selected] += mask[xy[selected, 1], xy[selected, 0]]
    if available == 0:
        raise RuntimeError("CUMVS point filtering requires object masks")
    return support >= min(2, available)


def _camera_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        job = ctx.artifacts.job_dir
        sfm = json.loads((job / "metadata" / "manifests" / "RunSfM.json").read_text())
        ba_path = job / "metadata" / "ba_report.json"
        ba = json.loads(ba_path.read_text()) if ba_path.is_file() else {}
        metrics = sfm.get("metrics", sfm)
        telemetry = {**metrics, **ba}
        available = bool(config.gluemap_executable and shutil.which(config.gluemap_executable)
                         and config.gluemap_config)
        cleared = all(config.gluemap_checkpoint_licenses.get(name)
                      for name in ("backbone", "retrieval", "tracker"))
        decision = choose_camera_backend(telemetry, available, cleared)
        model = job / "sfm" / "sparse" / "0"
        if decision["backend"] == "gluemap":
            result = gluemap.reconstruct(
                Path(config.gluemap_config), job / "selected_frames" / "normalized",
                ctx.output_path("gluemap"), config.gluemap_backbone,
                config.gluemap_checkpoint_licenses, config.gluemap_executable)
            model = Path(result["model"])
            decision["execution"] = result
        decision["model"] = str(model)
        output = _write_json(ctx.output_path("route.json"), decision)
        return {"outputs": [_relative(ctx, output)], **decision}
    return run


def _da3_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        job = ctx.artifacts.job_dir
        model = Path(ctx.upstream["camera_route"]["metrics"]["model"])
        paths, cameras, _ = _job_inputs(job, ctx.held_out_frames, model)
        destination = ctx.output_path("observations")
        if config.reuse_da3_run:
            source = job / "stage2" / "runs" / config.reuse_da3_run / "steps" / "da3_depth"
            source_index, source_masks = source / "observations" / "index.json", source / "masks"
            if not source_index.is_file():
                raise FileNotFoundError(f"reusable DA3 artifacts are incomplete: {source}")
            shutil.copytree(source / "observations", destination, dirs_exist_ok=True)
            if source_masks.is_dir():
                mask_dir = ctx.output_path("masks")
                shutil.copytree(source_masks, mask_dir, dirs_exist_ok=True)
            elif (job / "masks" / "mask_stats.json").is_file() and all(
                    _mask_path(job / "masks", path.name) is not None for path in paths):
                mask_dir = job / "masks"
            else:
                raise FileNotFoundError(
                    f"reused DA3 run has no complete aligned masks: {config.reuse_da3_run}")
            generation = {"status": "reused_stage2_run", "source_run": config.reuse_da3_run,
                          **(json.loads((mask_dir / "mask_stats.json").read_text())
                             if (mask_dir / "mask_stats.json").is_file() else {})}
        else:
            parent_stats_path = job / "masks" / "mask_stats.json"
            parent_stats = (json.loads(parent_stats_path.read_text())
                            if parent_stats_path.is_file() else {})
            parent_masks_aligned = parent_stats.get("pixel_space") == "sparse_normalized" and all(
                _mask_path(job / "masks", path.name) is not None for path in paths)
            if parent_masks_aligned:
                mask_dir = job / "masks"
                generation = {"status": "reused", **parent_stats}
            else:
                mask_dir = ctx.output_path("masks")
                generation = {"status": "generated", **_native_space_masks(paths, mask_dir)}
            infer_pose_conditioned(paths, cameras, destination, config.da3)
        observations = load_index(destination / "index.json")
        if [item.frame_name for item in observations] != [path.name for path in paths]:
            raise RuntimeError("reused DA3 observations do not match the active camera graph")
        mask_report = apply_object_masks(mask_dir, observations)
        if mask_report["masks_used"] != len(observations):
            raise RuntimeError("DA3 integration requires one aligned object mask per frame")
        result = write_index(observations, destination)
        result.update(mask_report)
        result["mask_generation"] = generation
        index = destination / "index.json"
        mask_outputs = ([mask_dir / f"{path.stem}.png" for path in paths] +
                        [mask_dir / "mask_stats.json"] if mask_dir.is_relative_to(ctx.artifacts.root)
                        else [])
        return {"outputs": [_relative(ctx, index), *[
                    _relative(ctx, destination / item["path"]) for item in result["records"]],
                    *[_relative(ctx, value) for value in mask_outputs]],
                "index": _relative(ctx, index), **{k: v for k, v in result.items()
                                                   if k not in {"index", "records"}}}
    return run


def _vggt_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        report_path = ctx.output_path("report.json")
        if not config.use_vggt_envelope:
            report = {"status": "disabled", "reason": "VGGT envelope disabled by profile"}
        elif config.reuse_vggt_run:
            source_root = _existing_run_root(ctx.artifacts.job_dir, config.reuse_vggt_run)
            source_step = source_root / "steps" / "vggt_envelope"
            source_report = source_step / "report.json"
            if not source_report.is_file():
                raise FileNotFoundError(f"reused VGGT report not found: {source_report}")
            report = json.loads(source_report.read_text())
            if report.get("status") != "succeeded":
                raise RuntimeError(f"reused VGGT run did not succeed: {config.reuse_vggt_run}")
            destination = ctx.output_path("envelope")
            destination.mkdir(parents=True, exist_ok=True)
            native = destination / "native_vggt.ply"
            aligned = destination / "aligned_colmap.ply"
            shutil.copy2(source_step / "envelope" / "native_vggt.ply", native)
            shutil.copy2(source_step / "envelope" / "aligned_colmap.ply", aligned)
            report.update({"native_mesh": str(native), "aligned_mesh": str(aligned),
                           "reuse_mode": "exact_registered_envelope_copy",
                           "reused_from_run": config.reuse_vggt_run})
        else:
            try:
                job = ctx.artifacts.job_dir
                model = Path(ctx.upstream["camera_route"]["metrics"]["model"])
                paths, camera_list, _ = _job_inputs(job, ctx.held_out_frames, model)
                cameras = {camera.name: camera for camera in camera_list}
                mask_dir = Path(ctx.upstream["da3_depth"]["metrics"]["mask_dir"])
                report = vggt_envelope.reconstruct(
                    paths, cameras, mask_dir, ctx.output_path("envelope"), config.vggt)
                residual = report["transform"]["residuals"].get(
                    "p95_relative_to_target_diagonal", float("inf"))
                if residual > config.maximum_vggt_registration_p95_fraction:
                    report["status"] = "rejected_registration"
                    report["reason"] = (
                        f"camera-center registration p95 fraction {residual:.4f} exceeds "
                        f"safety limit {config.maximum_vggt_registration_p95_fraction:.4f}")
            except Exception as error:
                report = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
        _write_json(report_path, report)
        outputs = [_relative(ctx, report_path)]
        if report.get("status") == "succeeded":
            for key in ("native_mesh", "aligned_mesh"):
                outputs.append(_relative(ctx, Path(report[key])))
            report = dict(report)
            report["native_mesh"] = _relative(ctx, Path(report["native_mesh"]))
            report["aligned_mesh"] = _relative(ctx, Path(report["aligned_mesh"]))
        return {"outputs": outputs, **report, "report": _relative(ctx, report_path)}
    return run


def _coarse_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import trimesh
        vggt = ctx.upstream["vggt_envelope"]["metrics"]
        if vggt.get("status") == "succeeded":
            ray_mesh = trimesh.load(ctx.artifacts.resolve(vggt["aligned_mesh"]),
                                    force="mesh", process=False)
            integration = {"foundation": "vggt_masked_tsdf_envelope",
                           "vggt": {key: vggt.get(key) for key in
                                    ("frames", "fusion", "transform", "triangles",
                                     "vertices", "watertight")}}
            source = "vggt"
        else:
            observations = load_index(ctx.artifacts.resolve(
                ctx.upstream["da3_depth"]["metrics"]["index"]))
            ray_mesh, da3_integration = fuse_da3_depth_rays(
                observations, config.sdf_resolution)
            integration = {"foundation": "da3_camera_ray_tsdf_fallback",
                           "vggt_status": vggt.get("status"),
                           "vggt_reason": vggt.get("reason"),
                           "da3": da3_integration}
            source = "da3"
        diagonal = float(np.linalg.norm(ray_mesh.extents))
        if not np.isfinite(diagonal) or diagonal <= 0:
            raise RuntimeError("coarse envelope has invalid bounds")
        sdf = SparseEvidenceSDF.empty(
            np.asarray(ray_mesh.bounds[0]) - 0.03 * diagonal,
            max(diagonal / config.sdf_resolution, 1e-9))
        vertices = np.asarray(ray_mesh.vertices)
        normals = np.asarray(ray_mesh.vertex_normals)
        if len(vertices) > 500_000:
            keep = np.sort(np.random.default_rng(0).choice(
                len(vertices), 500_000, replace=False))
            vertices, normals = vertices[keep], normals[keep]
        sdf.integrate_oriented_points(vertices, normals, np.ones(len(vertices)),
                                      source, "low")
        sdf_path = ctx.output_path("coarse_sdf.npz")
        sdf.save(sdf_path)
        if source == "vggt":
            mesh = ray_mesh
            extraction = {"reused_registered_vggt_envelope": True,
                          "watertight": bool(mesh.is_watertight)}
        else:
            mesh, extraction = sdf.extract_authoritative()
        mesh_path = ctx.output_path("proxy.ply")
        mesh.export(mesh_path)
        report = _write_json(ctx.output_path("report.json"),
                             {"integration": integration, "extraction": extraction,
                              "voxels": len(sdf.coordinates)})
        return {"outputs": [_relative(ctx, value) for value in (sdf_path, mesh_path, report)],
                "sdf": _relative(ctx, sdf_path), "proxy": _relative(ctx, mesh_path),
                "voxels": len(sdf.coordinates), "extraction": extraction,
                "foundation": integration["foundation"],
                "transform": vggt.get("transform") if source == "vggt" else None}
    return run


def _router_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import trimesh
        proxy = trimesh.load(ctx.artifacts.resolve(
            ctx.upstream["coarse_sdf"]["metrics"]["proxy"]), force="mesh", process=False)
        observations = load_index(ctx.artifacts.resolve(
            ctx.upstream["da3_depth"]["metrics"]["index"]))
        evidence = aggregate_to_samples(
            np.asarray(proxy.vertices), np.asarray(proxy.vertex_normals),
            observations_for_evidence(observations, config.samples_per_observation),
            max(float(np.linalg.norm(proxy.extents)) * 0.01, 1e-9), "da3")
        faces = np.asarray(proxy.faces)
        support = _face_mean(evidence.support_count, faces)
        confidence = _face_mean(evidence.confidence, faces)
        variance = _face_mean(evidence.depth_dispersion, faces)
        mask = _face_mean(evidence.mask_boundary_confidence, faces)
        disagreement = np.zeros(len(faces), float)
        labels = route_faces(support, mask, confidence, variance,
                             _high_value(proxy, disagreement), disagreement, config.router)
        routed_patches = connected_patches(proxy, labels, config.router)
        routed_patches = _expand_distinct_patches(
            proxy, [value for value in routed_patches if value["backend"] == "cumvs"],
            config.minimum_cumvs_patch_faces, config.maximum_cumvs_patches)
        available = {value["patch_id"] for value in routed_patches}
        requested = set(config.cumvs_patch_ids)
        missing = requested - available
        if missing:
            raise ValueError(f"requested CUMVS patches were not routed: {sorted(missing)}")
        patches = ([] if not config.use_cumvs else
                   [value for value in routed_patches
                    if not requested or value["patch_id"] in requested])
        report = routing_report(labels, patches, config.router)
        report["phase"] = "coarse_evidence_to_CUMVS"
        report["ablation"] = {
            "cumvs_enabled": config.use_cumvs,
            "requested_patch_ids": list(config.cumvs_patch_ids),
            "routed_patch_ids": [value["patch_id"] for value in routed_patches],
            "selected_patch_ids": [value["patch_id"] for value in patches],
        }
        path = _write_json(ctx.output_path("routes.json"), report)
        np.savez_compressed(ctx.output_path("face_channels.npz"), support=support,
                            confidence=confidence, variance=variance, mask=mask,
                            disagreement=disagreement, labels=labels)
        return {"outputs": [_relative(ctx, path),
                            _relative(ctx, ctx.output_path("face_channels.npz"))],
                "routes": _relative(ctx, path), "patches": patches,
                "face_channels": _relative(ctx, ctx.output_path("face_channels.npz"))}
    return run


def _cumvs_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import open3d as o3d
        import trimesh
        job = ctx.artifacts.job_dir
        executable = _resolved_cumvs_executable(config.cumvs_executable)
        patches = ctx.upstream["cumvs_route"]["metrics"]["patches"]
        if not patches:
            report = {"status": "disabled" if not config.use_cumvs else "not_routed",
                      "reason": ("CUMVS disabled for source ablation" if not config.use_cumvs
                                 else "no selected CUMVS patches"),
                      "routed_patches": 0, "witnesses": []}
        elif config.reuse_cumvs_run:
            source_run = _existing_run_root(job, config.reuse_cumvs_run)
            source_root = source_run / "steps" / "cumvs_patches"
            source_report = source_root / "report.json"
            if not source_report.is_file():
                raise FileNotFoundError(f"reused CUMVS report not found: {source_report}")
            source_values = {value["patch_id"]: value for value in
                             json.loads(source_report.read_text()).get("witnesses", [])}
            source_routes_path = source_run / "steps" / "cumvs_route" / "routes.json"
            source_routes = {value["patch_id"]: value for value in
                             json.loads(source_routes_path.read_text()).get("patches", [])}
            witnesses = []
            for patch in patches:
                patch_id = patch["patch_id"]
                source = source_values.get(patch_id)
                if not source or source.get("status") != "succeeded" or not source.get("data"):
                    raise RuntimeError(f"reused CUMVS run has no successful witness for {patch_id}")
                source_patch = source_routes.get(patch_id)
                if (not source_patch or
                        source_patch.get("face_ids") != patch.get("face_ids")):
                    raise RuntimeError(
                        f"reused CUMVS witness support does not match active {patch_id}")
                source_data = source_run / source["data"]
                destination = ctx.output_path(f"{patch_id}/filtered_points.npz")
                shutil.copy2(source_data, destination)
                witnesses.append({**source, "data": _relative(ctx, destination),
                                  "reused_from_run": config.reuse_cumvs_run})
            report = {"status": "succeeded", "routed_patches": len(patches),
                      "reuse_mode": "exact_filtered_witness_copy",
                      "reused_from_run": config.reuse_cumvs_run,
                      "witnesses": witnesses}
        elif not executable:
            report = {"status": "not_available", "reason": "CUMVS executable missing",
                      "routed_patches": len(patches), "witnesses": []}
        else:
            proxy = trimesh.load(ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["proxy"]), force="mesh", process=False)
            model = Path(ctx.upstream["camera_route"]["metrics"]["model"])
            _, cameras, _ = _job_inputs(job, ctx.held_out_frames, model)
            mask_dir = Path(ctx.upstream["da3_depth"]["metrics"]["mask_dir"])
            witnesses = []
            for patch in patches:
                root = ctx.output_path(patch["patch_id"])
                planned = _patch_crops(job, proxy, patch, cameras,
                                       config.maximum_patch_views, root,
                                       config.minimum_cumvs_crop_pixels)
                if planned is None:
                    witnesses.append({"patch_id": patch["patch_id"], "status": "insufficient_views"})
                    continue
                crops, image_paths, seeds = planned
                crop_cameras = [crop.camera for crop in crops]
                view_sets = [[index, *[other for other in range(len(crops)) if other != index]]
                             for index in range(len(crops))]
                input_dir, output_dir = root / "input", root / "output"
                cumvs.write_input(input_dir, image_paths, crop_cameras, view_sets, seeds)
                try:
                    result = cumvs.run(input_dir, output_dir, config.cumvs_max_image_size,
                                       executable=executable)
                except RuntimeError as error:
                    witnesses.append({"patch_id": patch["patch_id"], "status": "failed",
                                      "reason": str(error)[-2_000:],
                                      "frames": [c.name for c in crop_cameras]})
                    continue
                cloud = o3d.io.read_point_cloud(result["point_cloud"])
                points = np.asarray(cloud.points, float)
                keep = _filter_cloud_by_masks(mask_dir, points, crop_cameras)
                points = points[keep]
                if not len(points):
                    witnesses.append({"patch_id": patch["patch_id"], "status": "masked_empty"})
                    continue
                filtered = root / "filtered_points.npz"
                np.savez_compressed(filtered, positions=points,
                                    camera_centers=np.stack([c.center for c in crop_cameras]))
                witnesses.append({"patch_id": patch["patch_id"], "status": "succeeded",
                                  "points": len(points), "data": _relative(ctx, filtered),
                                  "frames": [c.name for c in crop_cameras]})
            report = {"status": "succeeded", "routed_patches": len(patches),
                      "witnesses": witnesses}
        path = _write_json(ctx.output_path("report.json"), report)
        outputs = [_relative(ctx, path)] + [item["data"] for item in report["witnesses"]
                                                if item.get("data")]
        return {"outputs": outputs, **report, "report": _relative(ctx, path)}
    return run


def _casdiff_router_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import trimesh
        from scipy.spatial import cKDTree

        proxy = trimesh.load(ctx.artifacts.resolve(
            ctx.upstream["coarse_sdf"]["metrics"]["proxy"]),
            force="mesh", process=False)
        centers = np.asarray(proxy.triangles_center, float)
        diagonal = max(float(np.linalg.norm(proxy.extents)), 1e-9)
        channels_path = ctx.artifacts.resolve(
            ctx.upstream["cumvs_route"]["metrics"]["face_channels"])
        with np.load(channels_path, allow_pickle=False) as value:
            support = np.asarray(value["support"])
            confidence = np.asarray(value["confidence"])
            variance = np.asarray(value["variance"])
            mask = np.asarray(value["mask"])
        point_sets = []
        for witness in ctx.upstream["cumvs_patches"]["metrics"].get("witnesses", []):
            if witness.get("status") != "succeeded" or not witness.get("data"):
                continue
            with np.load(ctx.artifacts.resolve(witness["data"]), allow_pickle=False) as value:
                points = np.asarray(value["positions"], float)
            if len(points):
                point_sets.append(points)
        disagreement = np.zeros(len(centers), float)
        coverage = np.zeros(len(centers), bool)
        if point_sets:
            distance, _ = cKDTree(np.concatenate(point_sets)).query(centers, workers=-1)
            coverage = np.isfinite(distance) & (distance <= 0.02 * diagonal)
            disagreement[coverage] = distance[coverage] / diagonal
        labels = route_faces(support, mask, confidence, variance,
                             _high_value(proxy, disagreement), disagreement,
                             config.router)
        # CasDiff is allowed only where an independent CUMVS observation
        # exists; absence of CUMVS evidence is not estimator disagreement.
        labels[(labels == "casdiff") & ~coverage] = "prior_only"
        patches = connected_patches(proxy, labels, config.router)
        patches = _expand_distinct_patches(
            proxy, [value for value in patches if value["backend"] == "casdiff"],
            config.minimum_cumvs_patch_faces, config.maximum_casdiff_patches)
        report = routing_report(labels, patches, config.router)
        report.update({"phase": "master_SDF_to_CasDiffMVS",
                       "cumvs_points": int(sum(len(value) for value in point_sets)),
                       "cumvs_covered_faces": int(coverage.sum()),
                       "disagreement_units": "fraction_of_proxy_bbox_diagonal"})
        path = _write_json(ctx.output_path("routes.json"), report)
        np.savez_compressed(ctx.output_path("face_disagreement.npz"),
                            disagreement=disagreement, cumvs_coverage=coverage,
                            labels=labels)
        return {"outputs": [_relative(ctx, path),
                            _relative(ctx, ctx.output_path("face_disagreement.npz"))],
                "routes": _relative(ctx, path), "patches": patches,
                "face_disagreement": _relative(ctx, ctx.output_path("face_disagreement.npz")),
                **{key: value for key, value in report.items() if key != "patches"}}
    return run


def _casdiff_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        available = bool(config.casdiff_repository and config.casdiff_checkpoint and
                         config.casdiff_checkpoint_license)
        patches = ctx.upstream["casdiff_uncertainty_route"]["metrics"].get("patches", [])
        if not patches:
            report = {"status": "not_routed",
                      "reason": "no independently observed patch crossed the disagreement threshold",
                      "observations": 0, "patches": []}
        elif not available:
            report = {"status": "not_available",
                      "reason": "CasDiff runtime/checkpoint/license is incomplete",
                      "observations": 0, "routed_patches": len(patches), "patches": [],
                      "checkpoint_license": config.casdiff_checkpoint_license}
        else:
            import trimesh
            job = ctx.artifacts.job_dir
            proxy = trimesh.load(ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["proxy"]),
                force="mesh", process=False)
            model = Path(ctx.upstream["camera_route"]["metrics"]["model"])
            _, cameras, _ = _job_inputs(job, ctx.held_out_frames, model)
            records, observation_count = [], 0
            for patch in patches:
                root = ctx.output_path(patch["patch_id"])
                planned = _patch_crops(job, proxy, patch, cameras,
                                       config.maximum_patch_views, root,
                                       config.minimum_cumvs_crop_pixels)
                if planned is None:
                    records.append({"patch_id": patch["patch_id"],
                                    "status": "insufficient_views"})
                    continue
                crops, image_paths, seeds = planned
                crop_cameras = [crop.camera for crop in crops]
                ranges = []
                for camera in crop_cameras:
                    _, depth, valid = camera.project(seeds)
                    values = depth[valid & np.isfinite(depth) & (depth > 0)]
                    if not len(values):
                        break
                    ranges.append((max(float(values.min()) * 0.8, 1e-6),
                                   float(values.max()) * 1.2))
                if len(ranges) != len(crop_cameras):
                    records.append({"patch_id": patch["patch_id"],
                                    "status": "invalid_depth_range"})
                    continue
                views = [[index, *[other for other in range(len(crops)) if other != index]]
                         for index in range(len(crops))]
                input_dir, output_dir = root / "input", root / "output"
                casdiffmvs.write_general_input(
                    input_dir, image_paths, crop_cameras, views, ranges)
                try:
                    execution = casdiffmvs.run(
                        Path(config.casdiff_repository), input_dir, output_dir,
                        Path(config.casdiff_checkpoint), config.casdiff_checkpoint_license,
                        python=config.casdiff_python or shutil.which("python") or "python",
                        num_views=len(crops))
                    observations = casdiffmvs.collect_observations(
                        output_dir, [camera.name for camera in crop_cameras],
                        root / "observations")
                    observation_count += int(observations["observations"])
                    records.append({"patch_id": patch["patch_id"], "status": "succeeded",
                                    "index": _relative(ctx, Path(observations["index"])),
                                    "observations": observations["observations"],
                                    "execution": execution})
                except Exception as error:
                    records.append({"patch_id": patch["patch_id"], "status": "failed",
                                    "reason": f"{type(error).__name__}: {error}"})
            report = {"status": "succeeded", "routed_patches": len(patches),
                      "observations": observation_count, "patches": records}
        path = _write_json(ctx.output_path("report.json"), report)
        outputs = [_relative(ctx, path)] + [record["index"] for record in
                                             report.get("patches", []) if record.get("index")]
        return {"outputs": outputs, **report, "report": _relative(ctx, path)}
    return run


def _master_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import open3d as o3d
        from scipy.spatial import cKDTree
        proxy_path = ctx.artifacts.resolve(ctx.upstream["coarse_sdf"]["metrics"]["proxy"])
        proxy = o3d.io.read_triangle_mesh(str(proxy_path))
        tree = cKDTree(np.asarray(proxy.vertices))
        proxy_vertices = np.asarray(proxy.vertices)
        proxy_faces = np.asarray(proxy.triangles, np.int64)
        routed_patches = {value["patch_id"]: value for value in
                          ctx.upstream["cumvs_route"]["metrics"].get("patches", [])}
        diagonal = float(np.linalg.norm(np.asarray(proxy.get_max_bound()) -
                                        np.asarray(proxy.get_min_bound())))
        witness_values = [value for value in
                          ctx.upstream["cumvs_patches"]["metrics"].get("witnesses", [])
                          if value.get("status") == "succeeded"]
        path = ctx.artifacts.resolve("evidence/master_sdf_hybrid.npz")
        residual_path = ctx.output_path("cumvs_surface_witnesses.npz")
        empty_witnesses = {
            "positions": np.empty((0, 3), float),
            "normals": np.empty((0, 3), float),
            "confidence": np.empty(0, float),
            "patch_ids": np.empty(0, dtype="U1"),
        }
        if not witness_values:
            shutil.copy2(ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["sdf"]), path)
            np.savez_compressed(residual_path, **empty_witnesses)
            report = _write_json(ctx.output_path("report.json"), {
                "da3": "reused coarse SDF", "cumvs": [],
                "unchanged_from_coarse": True})
            sdf = SparseEvidenceSDF.load(path)
            return {"outputs": [_relative(ctx, path), _relative(ctx, residual_path),
                                _relative(ctx, report)],
                    "master_sdf": _relative(ctx, path), "voxels": len(sdf.coordinates),
                    "cumvs_witnesses": 0,
                    "cumvs_surface_witnesses": _relative(ctx, residual_path),
                    "unchanged_from_coarse": True}
        # The camera-ray TSDF is the accepted low-frequency foundation.  A
        # secondary witness may update it, but must never silently replace it
        # with the older oriented-point DA3 approximation.
        sdf = SparseEvidenceSDF.load(ctx.artifacts.resolve(
            ctx.upstream["coarse_sdf"]["metrics"]["sdf"]))
        integration = {"status": "reused_coarse_camera_ray_sdf",
                       "voxels": len(sdf.coordinates),
                       "voxel_size": sdf.voxel_size}
        witness_report = []
        residual_chunks = []
        sdf_integrations = 0
        for witness in witness_values:
            if witness.get("status") != "succeeded":
                continue
            with np.load(ctx.artifacts.resolve(witness["data"]), allow_pickle=False) as value:
                points = np.asarray(value["positions"], float)
                centers = np.asarray(value["camera_centers"], float)
            if len(points) < config.minimum_cumvs_witness_points:
                witness_report.append({"patch_id": witness["patch_id"],
                                       "status": "rejected_sparse",
                                       "samples": len(points),
                                       "minimum": config.minimum_cumvs_witness_points})
                continue
            distance, _ = tree.query(points, workers=-1)
            maximum_distance = max(0.015 * diagonal, 2 * sdf.voxel_size)
            patch = routed_patches.get(witness["patch_id"])
            if patch is None:
                raise RuntimeError(f"missing routed support for {witness['patch_id']}")
            face_ids = np.asarray(patch["face_ids"], np.int64)
            support_vertices = np.unique(proxy_faces[face_ids])
            patch_distance, _ = cKDTree(proxy_vertices[support_vertices]).query(
                points, workers=-1)
            patch_gate = config.cumvs_patch_point_gate_voxels * sdf.voxel_size
            keep = (np.isfinite(distance) & (distance <= maximum_distance) &
                    np.isfinite(patch_distance) & (patch_distance <= patch_gate))
            if int(keep.sum()) < config.minimum_cumvs_witness_points:
                witness_report.append({"patch_id": witness["patch_id"],
                                       "status": "rejected_offset",
                                       "samples": len(points),
                                       "samples_within_gate": int(keep.sum()),
                                       "maximum_proxy_distance": maximum_distance,
                                       "maximum_patch_distance": patch_gate,
                                       "patch_point_gate_voxels":
                                           config.cumvs_patch_point_gate_voxels})
                continue
            points, distance, patch_distance = points[keep], distance[keep], patch_distance[keep]
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
            cloud.estimate_normals()
            center = centers.mean(0)
            cloud.orient_normals_towards_camera_location(center)
            normals = np.asarray(cloud.normals, float)
            # Transparent provisional agreement weight.  Raw distance remains
            # in the report and this mapping must be calibrated by Phoenix.
            confidence = np.clip(1.0 - distance / maximum_distance, 0, 1)
            if config.cumvs_fusion_mode == "sdf":
                sdf.integrate_oriented_points(points, normals, confidence, "cumvs", "mid",
                                              truncation_voxels=2,
                                              estimator_variance=distance ** 2)
                status = "integrated_sdf"
                sdf_integrations += 1
            else:
                residual_chunks.append({
                    "positions": points, "normals": normals, "confidence": confidence,
                    "patch_ids": np.full(len(points), witness["patch_id"], dtype="U64")})
                status = "retained_for_surface_fit"
            witness_report.append({"patch_id": witness["patch_id"], "status": status,
                                   "samples": len(points),
                                   "median_proxy_distance": float(np.median(distance)),
                                   "median_patch_distance": float(np.median(patch_distance)),
                                   "maximum_proxy_distance": maximum_distance,
                                   "maximum_patch_distance": patch_gate,
                                   "patch_point_gate_voxels":
                                       config.cumvs_patch_point_gate_voxels,
                                   "confidence_mapping": "clip(1-distance/gate,0,1)"})
        sdf.save(path)
        if residual_chunks:
            np.savez_compressed(
                residual_path,
                **{key: np.concatenate([chunk[key] for chunk in residual_chunks])
                   for key in ("positions", "normals", "confidence", "patch_ids")})
        else:
            np.savez_compressed(residual_path, **empty_witnesses)
        report = _write_json(ctx.output_path("report.json"),
                             {"da3": integration, "cumvs": witness_report,
                              "cumvs_fusion_mode": config.cumvs_fusion_mode,
                              "surface_witness_samples": int(sum(
                                  len(chunk["positions"]) for chunk in residual_chunks)),
                              "voxels": len(sdf.coordinates), "voxel_size": sdf.voxel_size})
        return {"outputs": [_relative(ctx, path), _relative(ctx, residual_path),
                            _relative(ctx, report)],
                "master_sdf": _relative(ctx, path), "voxels": len(sdf.coordinates),
                "cumvs_witnesses": sum(item.get("status") in {
                    "integrated_sdf", "retained_for_surface_fit"} for item in witness_report),
                "cumvs_surface_witnesses": _relative(ctx, residual_path),
                "unchanged_from_coarse": sdf_integrations == 0}
    return run


def _final_sdf_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        source = ctx.artifacts.resolve(
            ctx.upstream["master_sdf"]["metrics"]["master_sdf"])
        destination = ctx.artifacts.resolve("evidence/master_sdf_final.npz")
        sdf = SparseEvidenceSDF.load(source)
        integrations = []
        for patch in ctx.upstream["casdiff_patches"]["metrics"].get("patches", []):
            if patch.get("status") != "succeeded" or not patch.get("index"):
                continue
            observations = load_index(ctx.artifacts.resolve(patch["index"]))
            integrations.extend(_integrate_observations(
                sdf, observations, config.samples_per_observation, "casdiffmvs"))
        sdf.save(destination)
        report = _write_json(ctx.output_path("report.json"), {
            "base": _relative(ctx, source), "casdiff_integrations": integrations,
            "voxels": len(sdf.coordinates),
            "unchanged_from_master": not bool(integrations)})
        return {"outputs": [_relative(ctx, destination), _relative(ctx, report)],
                "master_sdf": _relative(ctx, destination), "voxels": len(sdf.coordinates),
                "unchanged_from_coarse": (
                    ctx.upstream["master_sdf"]["metrics"].get("unchanged_from_coarse", False)
                    and not integrations)}
    return run


def _extract_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import trimesh
        sdf = SparseEvidenceSDF.load(ctx.artifacts.resolve(
            ctx.upstream["final_sdf"]["metrics"]["master_sdf"]))
        if (ctx.upstream["final_sdf"]["metrics"].get("unchanged_from_coarse") and
                not config.force_coarse_sdf_extraction and
                not config.use_vggt_surface_fit):
            mesh = trimesh.load(ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["proxy"]),
                force="mesh", process=False)
            extraction = {"reused_coarse_authoritative_mesh": True,
                          "watertight": bool(mesh.is_watertight)}
        else:
            mesh, extraction = sdf.extract_authoritative()
        mesh = _decimate_conforming(mesh, config.target_triangles)
        mesh, regularization = _regularize_surface(
            mesh, config.surface_taubin_iterations,
            config.maximum_surface_volume_drift_fraction)
        extraction["surface_regularization"] = regularization
        carrier_vertices = np.asarray(mesh.vertices, float).copy()
        vggt_layer = np.zeros_like(carrier_vertices)
        cumvs_layer = np.zeros_like(carrier_vertices)
        fits = {}
        if config.use_vggt_surface_fit:
            target_path = ctx.artifacts.resolve(
                ctx.upstream["vggt_envelope"]["metrics"]["aligned_mesh"])
            target_mesh = trimesh.load(target_path, force="mesh", process=False)
            mesh, vggt_layer, fits["vggt"] = _fit_mesh_to_surface(
                mesh, target_mesh, sdf.voxel_size,
                config.vggt_fit_max_correspondence_voxels,
                config.vggt_fit_max_displacement_voxels,
                config.vggt_fit_minimum_normal_cosine,
                config.vggt_fit_data_weight,
                config.vggt_fit_differential_weight,
                config.vggt_fit_laplacian_weight,
                config.maximum_fit_volume_drift_fraction)
        if config.cumvs_fusion_mode == "surface_residual":
            witness_path = ctx.artifacts.resolve(
                ctx.upstream["master_sdf"]["metrics"]["cumvs_surface_witnesses"])
            with np.load(witness_path, allow_pickle=False) as values:
                mesh, cumvs_layer, fits["cumvs"] = _fit_mesh_to_cumvs_points(
                    mesh, np.asarray(values["positions"], float),
                    np.asarray(values["normals"], float),
                    np.asarray(values["confidence"], float), sdf.voxel_size,
                    config.cumvs_fit_max_distance_voxels,
                    config.cumvs_fit_max_displacement_voxels,
                    config.maximum_fit_volume_drift_fraction)
        extraction["surface_fits"] = fits
        output = ctx.output_path("surface.ply")
        mesh.export(output)
        layers_path = ctx.output_path("frequency_layers.npz")
        np.savez_compressed(layers_path, carrier_vertices=carrier_vertices,
                            vggt_low_frequency=vggt_layer,
                            cumvs_mid_frequency=cumvs_layer,
                            final_vertices=np.asarray(mesh.vertices, float))
        observations = load_index(ctx.artifacts.resolve(
            ctx.upstream["da3_depth"]["metrics"]["index"]))
        evidence = aggregate_to_samples(
            np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals),
            observations_for_evidence(observations, config.samples_per_observation),
            max(float(np.linalg.norm(mesh.extents)) * 0.01, 1e-9), "hybrid_da3_witnesses")
        coverage = confidence_coverage(evidence)
        job = ctx.artifacts.job_dir
        source_views = sorted({item.frame_name for item in observations})
        candidate = CandidateSurface(
            geometry_path=output.relative_to(job).as_posix(),
            frame=CoordinateFrame.COLMAP_WORLD,
            backend="stage2_hybrid_authoritative_sdf", backend_version="fast-hq-v3",
            source_views=source_views, triangle_budget=config.target_triangles,
            transform_history=([TransformRecord.from_dict(
                ctx.upstream["coarse_sdf"]["metrics"]["transform"])]
                if ctx.upstream["coarse_sdf"]["metrics"].get("transform") else []),
            evidence_coverage=coverage,
            repair_history=[{"operation": "authoritative_volume_extraction",
                             "report": extraction, "post_extraction_subdivision": False},
                            {"operation": "surface_regularization",
                             "report": regularization,
                             "topology_preserving": True},
                            {"operation": "bounded_surface_fitting",
                             "report": fits, "frequency_layers": 2,
                             "topology_preserving": True}],
        ).validate(job)
        candidate_path = ctx.artifacts.write_candidate(candidate)
        evidence_path = ctx.artifacts.write_evidence(candidate.candidate_id, evidence)
        ctx.artifacts.set_alias("candidate", candidate.candidate_id)
        debug = ctx.artifacts.resolve(f"debug/{candidate.candidate_id}_confidence.ply")
        _confidence_debug(mesh, evidence.confidence, debug)
        report = _write_json(ctx.output_path("report.json"),
                             {"extraction": extraction, "triangles": len(mesh.faces),
                              "watertight": bool(mesh.is_watertight), "coverage": coverage})
        outputs = [output, layers_path, candidate_path, evidence_path, debug, report]
        return {"outputs": [_relative(ctx, value) for value in outputs],
                "candidate_id": candidate.candidate_id,
                "candidate_geometry": candidate.geometry_path,
                "evidence": _relative(ctx, evidence_path), "coverage": coverage,
                "triangles": len(mesh.faces), "watertight": bool(mesh.is_watertight),
                "surface_fits": fits,
                "frequency_layers": _relative(ctx, layers_path)}
    return run


def _openmvs_refine_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        import trimesh

        extracted = ctx.upstream["adaptive_extract"]["metrics"]
        if not config.use_openmvs_refine:
            report = _write_json(ctx.output_path("report.json"), {
                "status": "disabled", "reason": "OpenMVS photo refinement not requested"})
            return {"outputs": [_relative(ctx, report)],
                    "refinement_status": "disabled",
                    **{key: extracted[key] for key in (
                        "candidate_id", "candidate_geometry", "evidence", "coverage",
                        "triangles", "watertight", "frequency_layers")}}

        job = ctx.artifacts.job_dir
        source_path = job / extracted["candidate_geometry"]
        source_mesh = trimesh.load(source_path, force="mesh", process=False)
        scene = ctx.output_path("scene.mvs")
        openmvs_refine.build_scene(
            job / "sfm", job / "selected_frames" / "normalized", scene)
        options = {
            "resolution-level": config.openmvs_refine_resolution_level,
            "min-resolution": 640,
            "max-views": config.openmvs_refine_max_views,
            "decimate": 1,
            "close-holes": 0,
            "ensure-edge-size": 0,
            "max-face-area": 0,
            "scales": 2,
            "scale-step": 0.5,
            "regularity-weight": config.openmvs_refine_regularization_weight,
            "rigidity-elasticity-ratio": config.openmvs_refine_rigidity_ratio,
            "gradient-step": config.openmvs_refine_gradient_step,
            "reduce-memory": 1,
        }
        raw_path = openmvs_refine.refine(
            scene, source_path, ctx.output_path("photo_raw.mvs"), options)
        raw_mesh = trimesh.load(raw_path, force="mesh", process=False)
        if (np.asarray(raw_mesh.vertices).shape != np.asarray(source_mesh.vertices).shape or
                not np.array_equal(np.asarray(raw_mesh.faces), np.asarray(source_mesh.faces))):
            raise RuntimeError("OpenMVS photo refinement changed locked carrier topology")
        mesh, volume_guard = openmvs_refine.guard_refinement(
            source_mesh, raw_mesh, config.maximum_openmvs_volume_drift_fraction)
        if not mesh.is_watertight or not mesh.is_winding_consistent:
            raise RuntimeError("OpenMVS photo refinement damaged print topology")
        output = ctx.output_path("surface.ply")
        mesh.export(output)
        layer_path = ctx.output_path("photo_refine_layer.npz")
        np.savez_compressed(layer_path,
                            source_vertices=np.asarray(source_mesh.vertices, float),
                            raw_vertices=np.asarray(raw_mesh.vertices, float),
                            final_vertices=np.asarray(mesh.vertices, float),
                            displacement=np.asarray(mesh.vertices, float) -
                            np.asarray(source_mesh.vertices, float))

        source_candidate_path = ctx.artifacts.resolve(
            f"candidates/{extracted['candidate_id']}/candidate.json")
        source_candidate = CandidateSurface.from_dict(
            json.loads(source_candidate_path.read_text()), job)
        evidence = SurfaceEvidence.from_npz(ctx.artifacts.resolve(extracted["evidence"]))
        evidence.positions = np.asarray(mesh.vertices, float)
        evidence.normals = np.asarray(mesh.vertex_normals, float)
        evidence.validate()
        candidate = CandidateSurface(
            geometry_path=output.relative_to(job).as_posix(),
            frame=source_candidate.frame,
            backend="stage2_hybrid_openmvs_refine",
            backend_version="openmvs-2.4.0-topology-v1",
            source_views=source_candidate.source_views,
            transform_history=source_candidate.transform_history,
            seed=source_candidate.seed,
            triangle_budget=source_candidate.triangle_budget,
            evidence_coverage=source_candidate.evidence_coverage,
            repair_history=[*source_candidate.repair_history, {
                "operation": "openmvs_photo_refinement",
                "options": options,
                "volume_guard": volume_guard,
                "topology_preserving": True,
            }],
        ).validate(job)
        candidate_path = ctx.artifacts.write_candidate(candidate)
        evidence_path = ctx.artifacts.write_evidence(candidate.candidate_id, evidence)
        ctx.artifacts.set_alias("candidate", candidate.candidate_id)
        debug = ctx.artifacts.resolve(f"debug/{candidate.candidate_id}_confidence.ply")
        _confidence_debug(mesh, evidence.confidence, debug)
        report = _write_json(ctx.output_path("report.json"), {
            "status": "succeeded", "options": options, "volume_guard": volume_guard,
            "triangles": len(mesh.faces), "watertight": bool(mesh.is_watertight),
            "winding_consistent": bool(mesh.is_winding_consistent),
            "raw_mesh": _relative(ctx, raw_path), "surface": _relative(ctx, output),
        })
        outputs = [scene, raw_path, output, layer_path, candidate_path,
                   evidence_path, debug, report]
        return {"outputs": [_relative(ctx, value) for value in outputs],
                "refinement_status": "succeeded",
                "candidate_id": candidate.candidate_id,
                "candidate_geometry": candidate.geometry_path,
                "evidence": _relative(ctx, evidence_path),
                "coverage": source_candidate.evidence_coverage,
                "triangles": len(mesh.faces), "watertight": bool(mesh.is_watertight),
                "frequency_layers": extracted["frequency_layers"],
                "photo_refine_layer": _relative(ctx, layer_path),
                "volume_guard": volume_guard}
    return run


def _detail_diagnostics_step(config: HybridStackConfig):
    def run(ctx: StepContext):
        if not config.write_detail_diagnostics:
            report = _write_json(ctx.output_path("report.json"), {
                "status": "disabled", "reason": "detail diagnostics not requested"})
            return {"outputs": [_relative(ctx, report)], "status": "disabled",
                    "report": _relative(ctx, report)}
        from .detail_diagnostics import compare_candidate_to_baseline, diagnose_surfaces

        paths = {
            "aligned_vggt": ctx.artifacts.resolve(
                ctx.upstream["vggt_envelope"]["metrics"]["aligned_mesh"]),
            "coarse_proxy": ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["proxy"]),
            "coarse_sdf": ctx.artifacts.resolve(
                ctx.upstream["coarse_sdf"]["metrics"]["sdf"]),
            "master_sdf": ctx.artifacts.resolve(
                ctx.upstream["master_sdf"]["metrics"]["master_sdf"]),
            "final_sdf": ctx.artifacts.resolve(
                ctx.upstream["final_sdf"]["metrics"]["master_sdf"]),
            "pre_photo_refine": ctx.artifacts.resolve(
                ctx.artifacts.job_dir /
                ctx.upstream["adaptive_extract"]["metrics"]["candidate_geometry"]),
            "adaptive_extract": ctx.artifacts.resolve(
                ctx.artifacts.job_dir /
                ctx.upstream["openmvs_refine"]["metrics"]["candidate_geometry"]),
        }
        result = diagnose_surfaces(
            paths, ctx.output_path("surfaces"),
            ctx.upstream["cumvs_route"]["metrics"].get("patches", []),
            render=True)
        if config.detail_baseline_run:
            baseline_root = _existing_run_root(
                ctx.artifacts.job_dir, config.detail_baseline_run)
            baseline_summary = json.loads((baseline_root / "summary.json").read_text())
            baseline_path = ctx.artifacts.job_dir / baseline_summary["geometry"]
            result["baseline_comparison"] = compare_candidate_to_baseline(
                paths["coarse_proxy"], baseline_path, paths["adaptive_extract"],
                ctx.upstream["cumvs_route"]["metrics"].get("patches", []))
            result["baseline_comparison"]["baseline_run"] = config.detail_baseline_run
        report = _write_json(ctx.output_path("report.json"), result)
        outputs = [report]
        outputs.extend(path for path in ctx.output_path("surfaces").rglob("*") if path.is_file())
        return {"outputs": [_relative(ctx, value) for value in outputs], **result,
                "report": _relative(ctx, report)}
    return run


def wire_hybrid_stack(runner: Stage2Runner, config: HybridStackConfig,
                      scale: ScaleRecord) -> Stage2Runner:
    config.validate()
    evaluation_config = ClassicalStackConfig(
        target_triangles=config.target_triangles,
        base_triangles=min(config.target_triangles, 80_000)).validate()
    steps = [
        ("camera_route", _camera_step(config), ()),
        ("da3_depth", _da3_step(config), ("camera_route",)),
        ("vggt_envelope", _vggt_step(config), ("camera_route", "da3_depth")),
        ("coarse_sdf", _coarse_step(config), ("da3_depth", "vggt_envelope")),
        ("cumvs_route", _router_step(config), ("coarse_sdf", "da3_depth")),
        ("cumvs_patches", _cumvs_step(config),
         ("cumvs_route", "coarse_sdf", "camera_route", "da3_depth")),
        ("master_sdf", _master_step(config),
         ("da3_depth", "coarse_sdf", "cumvs_patches", "cumvs_route")),
        ("casdiff_uncertainty_route", _casdiff_router_step(config),
         ("master_sdf", "cumvs_patches", "cumvs_route", "coarse_sdf")),
        ("casdiff_patches", _casdiff_step(config),
         ("casdiff_uncertainty_route", "coarse_sdf", "camera_route")),
        ("final_sdf", _final_sdf_step(config), ("master_sdf", "casdiff_patches")),
        ("adaptive_extract", _extract_step(config),
         ("final_sdf", "da3_depth", "coarse_sdf", "vggt_envelope", "master_sdf")),
        ("openmvs_refine", _openmvs_refine_step(config), ("adaptive_extract",)),
        ("detail_diagnostics", _detail_diagnostics_step(config),
         ("vggt_envelope", "coarse_sdf", "master_sdf", "final_sdf",
          "adaptive_extract", "openmvs_refine", "cumvs_route")),
        ("record_only_evaluation", _evaluation_step(evaluation_config, scale),
         ("openmvs_refine", "detail_diagnostics")),
    ]
    for name, implementation, dependencies in steps:
        runner.add(ExperimentStep(name, implementation, dependencies=dependencies,
                                  config=asdict(config)))
    return runner


def run_hybrid_stack(job_dir: str | Path, run_id: str,
                     config: HybridStackConfig, scale: ScaleRecord) -> dict:
    job = Path(job_dir).resolve()
    artifacts = RunArtifacts(job, run_id)
    manifest = json.loads((artifacts.root / "manifest.json").read_text())
    runner = Stage2Runner(job, run_id, manifest["profile"], manifest["held_out_frames"],
                          manifest["seeds"], scale,
                          dependency_report=manifest.get("dependencies", {}),
                          input_paths=[Path(path) for path in manifest.get("inputs", {})])
    wire_hybrid_stack(runner, config, scale)
    results = runner.run()
    return {"run_id": run_id,
            "steps": {name: result["status"] for name, result in results.items()},
            "summary": results["record_only_evaluation"]["metrics"]}
