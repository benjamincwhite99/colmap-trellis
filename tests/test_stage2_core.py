from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np

from stage2.artifacts import ArtifactError, RunArtifacts
from stage2.backends.point_conditioned import quantize_colmap_points
from stage2.benchmark import validate_catalog
from stage2.cameras import CameraView
from stage2.colmap_evidence import read_consistency_graph, read_dense_array
from stage2.contracts import (
    CandidateSurface, ConfidenceClass, ContractError, CoordinateFrame,
    FrequencyBand, ScaleMethod, ScaleRecord, SurfaceEvidence, TransformRecord,
    EvaluationReport,
)
from stage2.frequency_layers import FrequencyLayer, recompose
from stage2.print_validation import scale_aware_thresholds, topology_metrics
from stage2.promotion import GateRule, GateSet, apply_gates
from stage2.registration import register_corresponding_points
from stage2.rendering import render_mesh
from stage2.evaluation import depth_metrics, evidence_movement, normal_metrics
from stage2.master_sdf import SparseEvidenceSDF
from stage2.depth_observations import DepthObservation, load_index
from stage2.backends.da3 import DA3Config, infer_pose_conditioned, window_indices
from stage2.backends.cumvs import write_input as write_cumvs_input
from stage2.backends.casdiffmvs import write_general_input
from stage2.backends.openmvs_refine import guard_refinement
from stage2.uncertainty_router import RouterThresholds, route_faces, connected_patches
from stage2.sfm_router import choose_camera_backend
from stage2.adaptive_mesh import adaptive_subdivide
from stage2.runner import ExperimentStep, Stage2Runner, StepContext
from stage2.video_graph import two_baseline_graph
from stage2.dependencies import audit
from stage2.benchmark_runner import summarize_comparison, validate_physical_inspection
from stage2.calibration_segments import CalibrationSegment, camera_group_assignments
from stage2.classical_stack import (
    ClassicalStackConfig, _depth_observation, geometry_frame_names, wire_classical_stack,
)
from stage2.hybrid_stack import (
    HybridStackConfig, observations_for_evidence, wire_hybrid_stack,
)
from stage2.max_stack import STACK_ORDER

PARENT_ROOT = Path(__file__).parents[2]
if str(PARENT_ROOT) not in sys.path:
    sys.path.insert(0, str(PARENT_ROOT))
import reconstruction_pipeline as production_pipeline


def _write_step(ctx):
    path = ctx.output_path("value.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("ok")
    return {"outputs": [f"steps/{ctx.step.name}/value.txt"], "value": 1}


def _failing_step(ctx):
    raise RuntimeError("intentional failure")


def _evidence() -> SurfaceEvidence:
    n = 2
    return SurfaceEvidence(
        sample_ids=np.array([10, 11]), positions=np.zeros((n, 3)),
        normals=np.tile([0.0, 0.0, 1.0], (n, 1)), support_count=np.array([2, 1]),
        depth_dispersion=np.array([0.01, 0.02]), normal_dispersion=np.array([1.0, 2.0]),
        projected_footprint=np.ones(n), mask_boundary_confidence=np.ones(n),
        sparse_track_length=np.array([4, 3]), sparse_reprojection_error=np.array([0.2, 0.3]),
        appearance_stability=np.array([0.9, 0.8]), confidence=np.array([0.9, 0.4]),
        confidence_class=np.array([ConfidenceClass.MEASURED_HIGH.value,
                                   ConfidenceClass.MEASURED_LOW.value]),
        frequency_band=np.array([FrequencyBand.HIGH.value, FrequencyBand.MID.value]),
        estimator_id=np.array(["colmap", "colmap"]), split_id=np.array(["full", "full"]),
        support_view_offsets=np.array([0, 2, 3]), support_view_ids=np.array([1, 2, 2]),
    ).validate()


class ContractTests(unittest.TestCase):
    def test_transform_inverse_and_rejection(self):
        matrix = np.eye(4)
        matrix[:3, :3] *= 2
        matrix[:3, 3] = [1, 2, 3]
        record = TransformRecord(CoordinateFrame.COLMAP_WORLD,
                                 CoordinateFrame.RECONVIAGEN_NATIVE,
                                 matrix.tolist(), "fixture").validate()
        self.assertAlmostEqual(record.scale, 2)
        self.assertTrue(np.allclose(np.asarray(record.inverse().matrix) @ matrix, np.eye(4)))
        matrix[0, 0] = 3
        with self.assertRaises(ContractError):
            TransformRecord(CoordinateFrame.COLMAP_WORLD,
                            CoordinateFrame.RECONVIAGEN_NATIVE,
                            matrix.tolist(), "not-similarity").validate()

    def test_scale_contract(self):
        known = ScaleRecord(ScaleMethod.KNOWN_DIMENSION, known_distance_mm=25,
                            point_a=[0, 0, 0], point_b=[0, 0, 5]).validate()
        self.assertEqual(known.output_frame, CoordinateFrame.OUTPUT_MM)
        self.assertAlmostEqual(known.scale_factor, 5)
        unknown = ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN).validate()
        self.assertEqual(unknown.output_frame, CoordinateFrame.OUTPUT_NORMALIZED)
        with self.assertRaises(ContractError):
            ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN, known_distance_mm=10).validate()
        with self.assertRaises(ContractError):
            ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN, scale_factor=100).validate()

    def test_evidence_roundtrip_and_id_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = RunArtifacts(tmp, "evidence-test")
            path = artifacts.write_evidence("surface", _evidence())
            loaded = SurfaceEvidence.from_npz(path, [10, 11])
            self.assertTrue(np.array_equal(loaded.support_view_ids, [1, 2, 2]))
            with self.assertRaises(ContractError):
                SurfaceEvidence.from_npz(path, [11, 10])

    def test_candidate_id_is_content_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            geometry = root / "mesh.ply"
            geometry.write_text("ply")
            candidate = CandidateSurface("mesh.ply", CoordinateFrame.COLMAP_WORLD,
                                         "fixture", "1", ["frame.png"]).validate(root)
            roundtrip = CandidateSurface.from_dict(candidate.to_dict(), root)
            self.assertEqual(roundtrip.candidate_id, candidate.candidate_id)
            roundtrip.backend_version = "2"
            with self.assertRaises(ContractError):
                roundtrip.validate(root)

    def test_transform_history_must_be_continuous(self):
        first = TransformRecord(CoordinateFrame.COLMAP_WORLD,
                                CoordinateFrame.RECONVIAGEN_NATIVE,
                                np.eye(4).tolist(), "first")
        wrong = TransformRecord(CoordinateFrame.MASTER_SDF,
                                CoordinateFrame.OUTPUT_NORMALIZED,
                                np.eye(4).tolist(), "wrong")
        with self.assertRaises(ContractError):
            CandidateSurface("mesh.ply", CoordinateFrame.OUTPUT_NORMALIZED,
                             "fixture", "1", [], [first, wrong]).validate()

    def test_candidate_aliases_stay_inside_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mesh.ply").write_text("ply")
            artifacts = RunArtifacts(root, "aliases")
            candidate = CandidateSurface("mesh.ply", CoordinateFrame.COLMAP_WORLD,
                                         "fixture", "1", []).validate(root)
            artifacts.write_candidate(candidate)
            artifacts.set_alias("baseline", candidate.candidate_id)
            self.assertEqual(artifacts.get_alias("baseline"), candidate.candidate_id)
            with self.assertRaises(ArtifactError):
                artifacts.set_alias("production-export", candidate.candidate_id)


class RunnerTests(unittest.TestCase):
    def test_classical_stack_wires_all_nodes_in_dependency_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            scale = ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN)
            runner = Stage2Runner(tmp, "wired", "core-v1", ["held.png"], [0], scale)
            wire_classical_stack(runner, ClassicalStackConfig(), scale)
            self.assertEqual(tuple(runner.steps), STACK_ORDER)
            self.assertEqual(runner.steps["adaptive_extract"].dependencies,
                             ("prior_completion", "dense_candidates", "surface_evidence"))

    def test_hybrid_stack_is_da3_to_authoritative_sdf_without_patchmatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            scale = ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN)
            runner = Stage2Runner(tmp, "hybrid", "hybrid_fast_hq", ["held.png"], [0], scale)
            wire_hybrid_stack(runner, HybridStackConfig(), scale)
            self.assertEqual(tuple(runner.steps), (
                "camera_route", "da3_depth", "vggt_envelope", "coarse_sdf", "cumvs_route",
                "cumvs_patches", "master_sdf", "casdiff_uncertainty_route",
                "casdiff_patches", "final_sdf",
                "adaptive_extract", "openmvs_refine", "detail_diagnostics",
                "record_only_evaluation"))
            self.assertNotIn("dense_candidates", runner.steps)
            self.assertEqual(runner.steps["adaptive_extract"].dependencies,
                             ("final_sdf", "da3_depth", "coarse_sdf",
                              "vggt_envelope", "master_sdf"))
            self.assertEqual(runner.steps["openmvs_refine"].dependencies,
                             ("adaptive_extract",))
            self.assertEqual(runner.steps["casdiff_uncertainty_route"].dependencies[0],
                             "master_sdf")

    def test_hybrid_cumvs_ablation_config_rejects_duplicate_patch_ids(self):
        with self.assertRaises(ValueError):
            HybridStackConfig(cumvs_patch_ids=("patch_0001_cumvs",
                                                "patch_0001_cumvs")).validate()
        with self.assertRaises(ValueError):
            HybridStackConfig(use_cumvs=False,
                              cumvs_patch_ids=("patch_0001_cumvs",)).validate()

    def test_openmvs_refinement_volume_guard_preserves_topology(self):
        import trimesh

        source = trimesh.creation.icosphere(subdivisions=2)
        candidate = source.copy()
        candidate.vertices = np.asarray(candidate.vertices) * 0.95
        guarded, report = guard_refinement(source, candidate, 0.01)
        self.assertTrue(np.array_equal(guarded.faces, source.faces))
        self.assertEqual(len(guarded.vertices), len(source.vertices))
        self.assertLessEqual(abs(report["final_delta_fraction"]), 0.0100001)
        self.assertGreater(report["layer_scale"], 0)
        self.assertLess(report["layer_scale"], 1)

    def test_corresponding_camera_center_registration_recovers_similarity(self):
        source = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                           [1.0, 1.0, 0.5]])
        angle = np.deg2rad(31.0)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
        target = 2.5 * (source @ rotation.T) + np.array([3.0, -4.0, 1.5])
        result = register_corresponding_points(
            source, target, CoordinateFrame.VGGT_NATIVE, CoordinateFrame.COLMAP_WORLD)
        matrix = np.asarray(result.transform.matrix)
        moved = source @ matrix[:3, :3].T + matrix[:3, 3]
        np.testing.assert_allclose(moved, target, atol=1e-8)
        self.assertLess(result.transform.uncertainty, 1e-8)

    def test_parent_hybrid_graph_skips_colmap_dense_and_poisson(self):
        names = [name for name, _ in production_pipeline.active_stage_graph(
            {"stage2_execute": True, "stage2_profile": "hybrid_fast_hq"})]
        self.assertIn("RunSfM", names)
        self.assertIn("GenerateMasks", names)
        self.assertEqual(names[-1], "RunStage2Core")
        self.assertNotIn("RunDenseReconstruction", names)
        self.assertNotIn("GenerateMesh", names)
        self.assertNotIn("DecimateMesh", names)

    def test_geometry_frame_names_excludes_heldouts(self):
        paths = [Path("a.png"), Path("held.png"), Path("b.png")]
        self.assertEqual(geometry_frame_names(paths, ["held.png"]), ["a.png", "b.png"])

    def test_step_context_enforces_held_out_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = RunArtifacts(tmp, "heldout")
            context = StepContext(artifacts, ExperimentStep("fixture", _write_step), {}, ("held.png",))
            paths = [Path("train.png"), Path("held.png")]
            self.assertEqual(context.conditioning_paths(paths), [Path("train.png")])
            with self.assertRaises(RuntimeError):
                context.assert_no_held_out(paths)

    def test_cache_transitive_closure_and_manifest_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.bin"
            source.write_bytes(b"one")
            scale = ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN)
            runner = Stage2Runner(tmp, "run-a", "test", ["held.png"], [0], scale,
                                  input_paths=[source])
            runner.add(ExperimentStep("first", _write_step))
            runner.add(ExperimentStep("second", _write_step, dependencies=("first",)))
            result = runner.run(["second"])
            self.assertEqual(set(result), {"first", "second"})
            cached = runner.run(["second"])
            self.assertEqual(cached["first"]["status"], "cached")
            source.write_bytes(b"two")
            with self.assertRaises(RuntimeError):
                runner.run(["second"])

    def test_failure_is_recorded_and_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = Stage2Runner(tmp, "failure", "test", [], [0],
                                  ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN))
            runner.add(ExperimentStep("bad", _failing_step))
            with self.assertRaises(RuntimeError):
                runner.run()
            record = json.loads((Path(tmp) / "stage2" / "runs" / "failure" /
                                 "steps" / "bad" / "step.json").read_text())
            self.assertEqual(record["status"], "failed")

    def test_path_escape_and_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = RunArtifacts(tmp, "safe")
            with self.assertRaises(ArtifactError):
                artifacts.resolve("../../outside")
            with artifacts.lock():
                with self.assertRaises(ArtifactError):
                    with artifacts.lock():
                        pass


class GeometryTests(unittest.TestCase):
    def test_adaptive_subdivide_preserves_parent_face_provenance(self):
        import trimesh
        mesh = trimesh.Trimesh(
            vertices=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float),
            faces=np.array([[0, 1, 2], [0, 2, 3]]), process=False)
        result = adaptive_subdivide(mesh, np.array([0.1, 1.0]), triangle_budget=5,
                                    max_rounds=1)
        self.assertEqual(len(result.mesh.faces), 5)
        self.assertTrue(np.array_equal(result.parent_face, [0, 1, 1, 1, 1]))

    def test_depth_observation_fallback_records_only_originating_view(self):
        camera = CameraView("view.png", 2, 2, np.eye(3), np.eye(4), image_id=7).validate()
        depth = np.array([[1.0, 0.0], [2.0, 3.0]])
        normals = np.tile([0.0, 0.0, 1.0], (2, 2, 1))
        observation = _depth_observation(camera, depth, normals, 10, 0, 7)
        self.assertEqual(len(observation["positions"]), 3)
        self.assertTrue(np.array_equal(observation["support_view_ids"], [7, 7, 7]))
        self.assertTrue(np.array_equal(observation["support_view_offsets"], [0, 1, 2, 3]))

    def test_camera_roundtrip_crop_and_rasterizer(self):
        camera = CameraView("fixture", 16, 16,
                            np.array([[8, 0, 8], [0, 8, 8], [0, 0, 1]], float),
                            np.eye(4)).validate()
        points = np.array([[0.0, 0.0, 2.0], [0.25, -0.25, 2.0]])
        uv, depth, valid = camera.project(points)
        self.assertTrue(valid.all())
        self.assertTrue(np.allclose(camera.unproject(uv, depth), points))
        cropped = camera.crop(2, 3, 10, 10)
        self.assertTrue(np.allclose(cropped.project(points)[0], uv - [2, 3]))
        vertices = np.array([[-0.8, -0.8, 2], [0.8, -0.8, 2], [0, 0.8, 2]], float)
        render = render_mesh(vertices, np.array([[0, 1, 2]]), camera)
        self.assertGreater(render.silhouette.sum(), 0)
        self.assertTrue(np.allclose(render.depth[render.silhouette], 2))

    def test_topology_and_scale_aware_print_checks(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        self.assertTrue(topology_metrics(vertices, faces)["watertight_by_edges"])
        thresholds = scale_aware_thresholds(ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN), 0.8, 0.4)
        self.assertIsNone(thresholds["minimum_wall_mm"])

    def test_frequency_escrow(self):
        base = np.zeros((2, 3))
        high = FrequencyLayer(FrequencyBand.HIGH, np.array([[0, 0, 1], [0, 0, 0]]),
                              np.array([2, 0]), np.array(["mvs", "none"]))
        self.assertEqual(recompose(base, [high])[0, 2], 1)
        high.support_count[0] = 1
        with self.assertRaises(ValueError):
            high.validate(2)

    def test_weighted_metrics_and_prior_motion(self):
        predicted = np.array([[1.0, 3.0]])
        observed = np.array([[1.0, 1.0]])
        confidence = np.array([[1.0, 0.1]])
        metrics = depth_metrics(predicted, observed, confidence)
        self.assertLess(metrics["depth_abs_confidence_weighted_mean"], 0.3)
        normals_a = np.array([[[0, 0, 1], [1, 0, 0]]], float)
        normals_b = np.array([[[0, 0, 1], [0, 1, 0]]], float)
        self.assertLess(normal_metrics(normals_a, normals_b, confidence)[
            "normal_angle_confidence_weighted_mean_deg"], 10)
        evidence = _evidence()
        evidence.confidence_class[1] = ConfidenceClass.PRIOR_ONLY.value
        movement = evidence_movement(np.zeros((2, 3)), np.array([[0, 0, 0.1], [0, 0, 1]]), evidence)
        self.assertAlmostEqual(movement["prior_only_motion_mean"], 1)

    def test_empty_sdf_fails_explicitly(self):
        sdf = SparseEvidenceSDF.empty([0, 0, 0], 0.1)
        with self.assertRaisesRegex(ValueError, "empty SDF"):
            sdf.dense()

    def test_sdf_refuses_outlier_expanded_dense_grid(self):
        sdf = SparseEvidenceSDF.empty([0, 0, 0], 0.1)
        sdf.coordinates = np.array([[0, 0, 0], [1000, 1000, 1000]], np.int32)
        sdf.sdf = np.array([-0.1, 0.1])
        sdf.weight = np.ones(2)
        sdf.variance = np.zeros(2)
        sdf.source_bits = np.full(2, 128, np.uint32)
        sdf.frequency_band = np.zeros(2, np.uint8)
        sdf.prior_only = np.zeros(2, bool)
        with self.assertRaisesRegex(MemoryError, "oversized SDF grid"):
            sdf.dense()

    def test_sdf_keeps_prior_and_measured_provenance_distinct(self):
        sdf = SparseEvidenceSDF.empty([0, 0, 0], 0.1)
        point, normal, confidence = np.array([[0.0, 0.0, 0.0]]), np.array([[0, 0, 1.0]]), np.array([1.0])
        sdf.integrate_oriented_points(point, normal, confidence, "prior", "low", 0)
        self.assertTrue(sdf.prior_only[0])
        sdf.integrate_oriented_points(point, normal, confidence, "colmap", "mid", 0)
        self.assertFalse(sdf.prior_only[0])
        self.assertEqual(int(sdf.source_bits[0]), 3)
        with self.assertRaises(ValueError):
            sdf.integrate_oriented_points(point, normal, confidence, "colmap", "mid", 0,
                                          estimator_variance=np.array([-1.0]))

    def test_parent_print_transform_never_invents_millimetres(self):
        class Mesh:
            def __init__(self):
                self.vertices = np.array([[0, 0, 0], [1, 2, 3]], float)

            @property
            def extents(self):
                return np.ptp(self.vertices, axis=0)

            @property
            def bounds(self):
                return np.vstack([self.vertices.min(0), self.vertices.max(0)])

            def apply_scale(self, scale):
                self.vertices *= scale

            def apply_translation(self, translation):
                self.vertices += translation

            def apply_transform(self, transform):
                self.vertices = self.vertices @ transform[:3, :3].T + transform[:3, 3]

        with tempfile.TemporaryDirectory() as tmp:
            unknown = production_pipeline.Ctx(Path(tmp), {"target_size_mm": 100})
            report = production_pipeline._print_transform(unknown, Mesh())
            self.assertEqual(report["output_frame"], "OUTPUT_NORMALIZED")
            self.assertNotIn("dims_mm", report)
            self.assertAlmostEqual(max(report["dims_normalized"]), 1)
            known = production_pipeline.Ctx(Path(tmp), {
                "stage2_known_distance_mm": 5,
                "stage2_scale_point_a": "0,0,0", "stage2_scale_point_b": "1,0,0",
            })
            report = production_pipeline._print_transform(known, Mesh())
            self.assertEqual(report["output_frame"], "OUTPUT_MM")
            self.assertEqual(report["dims_mm"], [5.0, 10.0, 15.0])


class FormatAndGateTests(unittest.TestCase):
    def test_stage2_normalization_physically_excludes_heldouts(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            originals = root / "selected_frames" / "originals"
            originals.mkdir(parents=True)
            for index in range(6):
                Image.new("RGB", (32, 24), (index, 0, 0)).save(originals / f"f_{index}.png")
            run = root / "stage2" / "runs" / "core"
            run.mkdir(parents=True)
            (run / "manifest.json").write_text(json.dumps(
                {"held_out_frames": ["f_1.png", "f_4.png"]}))
            ctx = production_pipeline.Ctx(root, {
                "tier": "preview", "stage2_execute": True, "stage2_run_id": "core"
            })
            production_pipeline.normalize_images(ctx)
            normalized = {path.name for path in (root / "selected_frames" / "normalized").iterdir()}
            native = {path.name for path in (root / "selected_frames" / "stage2_geometry_native").iterdir()}
            self.assertEqual(normalized, {"f_0.png", "f_2.png", "f_3.png", "f_5.png"})
            self.assertEqual(native, normalized)

    def test_colmap_dense_and_consistency_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            dense = Path(tmp) / "depth.bin"
            with dense.open("wb") as stream:
                stream.write(b"2&1&1&")
                np.array([1.0, 2.0], dtype="<f4").tofile(stream)
            self.assertEqual(read_dense_array(dense).shape, (1, 2))
            graph = Path(tmp) / "graph.bin"
            with graph.open("wb") as stream:
                stream.write(b"2&1&1&")
                np.array([0, 1, 2, 4, 7], dtype="<i4").tofile(stream)
            parsed = read_consistency_graph(graph)
            self.assertTrue(np.array_equal(parsed.support_count, [2]))
            self.assertTrue(np.array_equal(parsed.image_indices, [4, 7]))

    def test_video_splits_and_point_grid(self):
        graph = two_baseline_graph(10)
        self.assertEqual(graph["splits"]["even"], [0, 2, 4, 6, 8])
        points, metadata = quantize_colmap_points(np.array([[-1, -1, -1], [1, 1, 1], [0, 0, 0]]))
        self.assertEqual(metadata["grid"], 64)
        self.assertTrue(np.all((points >= 0) & (points < 64)))

    def test_calibration_groups_cover_frames_exactly(self):
        segments = [CalibrationSegment(0, 0, 2, []), CalibrationSegment(1, 2, 4, ["focal_proxy"])]
        self.assertEqual(camera_group_assignments(["a", "b", "c", "d"], segments),
                         {"a": 0, "b": 0, "c": 1, "d": 1})
        with self.assertRaises(ValueError):
            camera_group_assignments(["a", "b", "c"], [CalibrationSegment(0, 0, 2, [])])

    def test_promotion_modes_and_unknown_scale(self):
        report = EvaluationReport("candidate", metrics={"silhouette": {"iou": 0.95},
                                                         "thin": {"minimum_mm": 0.2}}).validate()
        gates = GateSet("fixture-v1", (
            GateRule("silhouette.iou", "min", 0.9, "fraction"),
            GateRule("thin.minimum_mm", "min", 0.5, "mm"),
        ))
        result = apply_gates(report, gates, "shadow", ScaleRecord(ScaleMethod.NORMALIZED_UNKNOWN))
        self.assertEqual(result.decision, "pass")
        self.assertEqual(len(result.metrics["gate_audit"]["skipped"]), 1)
        known = ScaleRecord(ScaleMethod.KNOWN_DIMENSION, known_distance_mm=1,
                            point_a=[0, 0, 0], point_b=[1, 0, 0])
        self.assertEqual(apply_gates(report, gates, "enforced", known).decision, "reject")

    def test_empty_catalog_is_explicitly_not_a_benchmark(self):
        catalog = Path(__file__).parents[1] / "benchmarks" / "catalog.json"
        with self.assertRaisesRegex(ValueError, "15-30"):
            validate_catalog(catalog)

    def test_dependency_audit_separates_availability_and_clearance(self):
        result = audit(["cotracker"])["cotracker"]
        self.assertFalse(result["available"])
        self.assertFalse(result["cleared"])
        self.assertEqual(result["eligibility"], "blocked")

    def test_parent_bootstrap_is_idempotent_and_does_not_remove_control_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = root / "selected_frames" / "originals"
            selected.mkdir(parents=True)
            for index in range(6):
                (selected / f"f_{index:03d}.png").write_bytes(bytes([index]))
            raw = root / "raw"
            raw.mkdir()
            (raw / "capture.mp4").write_bytes(b"fixture")
            ctx = production_pipeline.Ctx(root, {"stage2_run_id": "bootstrap"})
            production_pipeline._bootstrap_stage2(ctx)
            production_pipeline._bootstrap_stage2(ctx)
            manifest = json.loads((root / "stage2" / "runs" / "bootstrap" /
                                   "manifest.json").read_text())
            self.assertGreaterEqual(len(manifest["held_out_frames"]), 2)
            self.assertEqual(len(list(selected.glob("*.png"))), 6)

    def test_resumed_bootstrap_reuses_workspace_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            selected = root / "selected_frames" / "originals"
            geometry = root / "selected_frames" / "stage2_geometry_native"
            selected.mkdir(parents=True)
            geometry.mkdir(parents=True)
            for index in range(8):
                data = bytes([index])
                (selected / f"f_{index}.png").write_bytes(data)
                if index not in {1, 6}:
                    (geometry / f"f_{index}.png").write_bytes(data)
            raw = root / "raw"
            raw.mkdir()
            (raw / "capture.mp4").write_bytes(b"fixture")
            ctx = production_pipeline.Ctx(root, {
                "stage2_run_id": "resume", "stage2_execute": True
            })
            production_pipeline._bootstrap_stage2(ctx)
            manifest = json.loads((root / "stage2" / "runs" / "resume" / "manifest.json").read_text())
            self.assertEqual(manifest["held_out_frames"], ["f_1.png", "f_6.png"])

    def test_benchmark_comparison_locks_inputs_and_requires_physical_audit(self):
        base = {"orientation_id": "o", "scale_record_id": "s", "triangle_budget": 100,
                "camera_set_id": "c", "held_out_frames": ["h1", "h2"], "seeds": [0, 1],
                "variant": "baseline", "metrics": {"error": {"p95": 2.0}}}
        candidate = {**base, "variant": "candidate", "metrics": {"error": {"p95": 1.0}}}
        summary = summarize_comparison([base, candidate], ["error.p95"], "baseline")
        self.assertEqual(summary["variants"]["candidate"]["metrics"]["error.p95"]["mean"], 1)
        with self.assertRaises(ValueError):
            summarize_comparison([base, {**candidate, "triangle_budget": 101}], ["error.p95"], "baseline")
        with self.assertRaises(ValueError):
            validate_physical_inspection({"slicer_accepted": True})


class HybridDenseTests(unittest.TestCase):
    @staticmethod
    def _camera(name="frame.png", width=8, height=6):
        return CameraView(name, width, height,
                          np.array([[8.0, 0, width / 2], [0, 8.0, height / 2], [0, 0, 1]]),
                          np.eye(4)).validate()

    def test_depth_observation_roundtrip_and_world_samples(self):
        camera = self._camera()
        observation = DepthObservation(
            camera.name, camera, np.ones((6, 8), np.float32),
            np.full((6, 8), 0.8, np.float32), "da3_base_pose_conditioned", "window_0",
            frequency_band="low").validate()
        samples = observation.oriented_samples(max_samples=10, seed=3)
        self.assertEqual(samples["positions"].shape, (10, 3))
        self.assertTrue(np.all(samples["normals"][:, 2] < 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = observation.save(Path(tmp) / "observation.npz")
            restored = DepthObservation.load(path)
            self.assertEqual(restored.frame_name, camera.name)
            self.assertTrue(np.allclose(restored.depth, observation.depth))

    def test_da3_overlapping_windows_are_cross_examined(self):
        class Prediction:
            pass

        class FakeModel:
            def __init__(self):
                self.calls = 0

            def inference(self, image, extrinsics, intrinsics, **kwargs):
                value = Prediction()
                count = len(image)
                height, width = 6, 8
                value.depth = np.full((count, height, width), 1.0 + self.calls, np.float32)
                value.conf = np.full_like(value.depth, 2.0)
                value.intrinsics = intrinsics
                self.calls += 1
                return value

        self.assertEqual([x.tolist() for x in window_indices(5, 3, 1)],
                         [[0, 1, 2], [2, 3, 4]])
        cameras = [self._camera(f"f_{i}.png") for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from PIL import Image
            paths = []
            for camera in cameras:
                path = root / camera.name
                Image.new("RGB", (8, 6)).save(path)
                paths.append(path)
            result = infer_pose_conditioned(
                paths, cameras, root / "observations",
                DA3Config(process_resolution=224, window_size=3, overlap=1), FakeModel())
            restored = load_index(result["index"])
            self.assertEqual(len(restored), 5)
            self.assertTrue(np.allclose(restored[2].depth, 1.5))
            self.assertTrue(np.allclose(restored[2].variance, 0.25))

    def test_cumvs_and_casdiff_inputs_preserve_crop_cameras(self):
        cameras = [self._camera(f"f_{i}.png") for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from PIL import Image
            paths = []
            for camera in cameras:
                path = root / camera.name
                Image.new("RGB", (8, 6)).save(path)
                paths.append(path)
            cumvs = write_cumvs_input(root / "cumvs", paths, cameras, [[0, 1, 2]],
                                      np.array([[0, 0, 1], [0.1, 0, 1]]))
            manifest = json.loads((root / "cumvs" / "input_images.json").read_text())
            self.assertEqual(cumvs["references"], 1)
            self.assertEqual(manifest["input_images"][0]["K"]["data"],
                             cameras[0].intrinsic.ravel().tolist())
            poses = json.loads((root / "cumvs" / "global_poses.json").read_text())
            self.assertEqual(poses["global_poses"][0]["R"]["data"],
                             cameras[0].world_to_camera[:3, :3].T.ravel().tolist())
            self.assertEqual(poses["global_poses"][0]["t"]["data"],
                             cameras[0].center.tolist())
            casdiff = write_general_input(root / "casdiff", paths, cameras,
                                          [[0, 1, 2]], [(0.5, 2.0)] * 3)
            self.assertEqual(casdiff["images"], 3)
            camera_text = (root / "casdiff" / "cams" / "00000000_cam.txt").read_text()
            self.assertIn("0.5 2", camera_text)

    def test_uncertainty_router_does_not_send_unobservable_faces_to_diffusion(self):
        import trimesh
        mesh = trimesh.creation.grid((5, 5)) if hasattr(trimesh.creation, "grid") else \
            trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                            [[0, 1, 2], [0, 2, 3]], process=False)
        n = len(mesh.faces)
        support = np.full(n, 4)
        support[0] = 1
        labels = route_faces(support, np.ones(n), np.full(n, 0.8), np.zeros(n),
                             np.arange(n), np.full(n, 0.1),
                             RouterThresholds(minimum_patch_faces=1))
        self.assertEqual(labels[0], "prior_only")
        self.assertTrue(np.all(labels[1:] == "casdiff"))
        patches = connected_patches(mesh, labels, RouterThresholds(minimum_patch_faces=1))
        self.assertTrue(all(patch["backend"] == "casdiff" for patch in patches))

    def test_projected_crop_can_supply_minimum_reconstruction_context(self):
        from stage2.patch_mvs import projected_crop
        camera = CameraView(
            "frame.png", 640, 480,
            np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]),
            np.eye(4)).validate()
        crop = projected_crop(camera, np.array([[0, 0, 2], [0.01, 0.01, 2]]),
                              minimum_size=128)
        x0, y0, x1, y1 = crop.box
        self.assertGreaterEqual(x1 - x0, 128)
        self.assertGreaterEqual(y1 - y0, 128)
        self.assertGreaterEqual(crop.camera.intrinsic[0, 2], 0)
        self.assertLess(crop.camera.intrinsic[0, 2], crop.camera.width)

    def test_authoritative_sdf_extracts_a_closed_component(self):
        rng = np.random.default_rng(4)
        normals = rng.normal(size=(500, 3))
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        points = normals.copy()
        sdf = SparseEvidenceSDF.empty([-1.5, -1.5, -1.5], 0.1)
        sdf.integrate_oriented_points(points, normals, np.ones(len(points)), "da3", "low")
        mesh, report = sdf.extract_authoritative()
        self.assertTrue(report["watertight"])
        self.assertGreater(len(mesh.faces), 100)

    def test_surface_regularization_preserves_topology_and_volume(self):
        import trimesh
        from stage2.hybrid_stack import _regularize_surface
        mesh = trimesh.creation.icosphere(subdivisions=3)
        vertices = np.asarray(mesh.vertices)
        ripple = 1.0 + 0.015 * np.sin(vertices[:, 0] * 35.0)
        mesh.vertices = vertices * ripple[:, None]
        smoothed, report = _regularize_surface(mesh, 5, 0.01)
        self.assertTrue(smoothed.is_watertight)
        self.assertEqual(len(smoothed.faces), len(mesh.faces))
        self.assertEqual(len(smoothed.vertices), len(mesh.vertices))
        self.assertLess(abs(report["volume_delta_fraction"]), 0.01)
        self.assertGreater(report["displacement_p95"], 0)

    def test_vggt_carrier_fit_reduces_surface_error_without_topology_change(self):
        import trimesh
        from stage2.hybrid_stack import _fit_mesh_to_surface
        target = trimesh.creation.icosphere(subdivisions=2)
        carrier = target.copy()
        vertices = np.asarray(carrier.vertices)
        carrier.vertices = vertices * (
            1.0 + 0.025 * np.sin(vertices[:, 0] * 17.0))[:, None]
        before = np.linalg.norm(np.asarray(carrier.vertices) -
                                np.asarray(target.vertices), axis=1).mean()
        fitted, layer, report = _fit_mesh_to_surface(
            carrier, target, voxel_size=0.05,
            maximum_correspondence_voxels=2.0,
            maximum_displacement_voxels=0.75,
            minimum_normal_cosine=0.2, data_weight=4.0,
            differential_weight=4.0, laplacian_weight=0.5,
            maximum_volume_drift=0.05)
        after = np.linalg.norm(np.asarray(fitted.vertices) -
                               np.asarray(target.vertices), axis=1).mean()
        self.assertLess(after, before)
        self.assertTrue(fitted.is_watertight)
        self.assertEqual(layer.shape, np.asarray(carrier.vertices).shape)
        self.assertGreater(report["supported_vertices"], 0)

    def test_cumvs_residual_moves_only_locally_supported_vertices(self):
        import trimesh
        from stage2.hybrid_stack import _fit_mesh_to_cumvs_points
        mesh = trimesh.creation.icosphere(subdivisions=2)
        vertices = np.asarray(mesh.vertices)
        selected = vertices[:, 2] > 0.8
        points = vertices[selected] * 1.02
        normals = points / np.linalg.norm(points, axis=1, keepdims=True)
        fitted, layer, report = _fit_mesh_to_cumvs_points(
            mesh, points, normals, np.ones(len(points)), voxel_size=0.05,
            maximum_distance_voxels=1.0,
            maximum_displacement_voxels=0.5, maximum_volume_drift=0.05)
        south = vertices[:, 2] < -0.5
        self.assertTrue(fitted.is_watertight)
        self.assertGreater(np.linalg.norm(layer, axis=1).max(), 0)
        np.testing.assert_allclose(layer[south], 0.0, atol=1e-12)
        self.assertEqual(report["label"], "cumvs_mid_frequency")

    def test_gluemap_routing_is_health_and_license_gated(self):
        healthy = choose_camera_backend({"registration_rate": 0.98}, True, True)
        self.assertEqual(healthy["backend"], "colmap")
        weak = choose_camera_backend({"registration_rate": 0.5}, True, True)
        self.assertEqual(weak["backend"], "gluemap")
        blocked = choose_camera_backend({"registration_rate": 0.5}, True, False)
        self.assertEqual(blocked["backend"], "colmap")


if __name__ == "__main__":
    unittest.main()
