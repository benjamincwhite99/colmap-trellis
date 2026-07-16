"""Command-line entrypoint for Stage 2 foundations and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    deps = sub.add_parser("audit-dependencies")
    deps.add_argument("--production", action="store_true")

    point = sub.add_parser("inspect-point-conditioning")
    point.add_argument("repo", type=Path)

    graph = sub.add_parser("video-graph")
    graph.add_argument("frames", type=int)
    graph.add_argument("--micro-radius", type=int, default=2)
    graph.add_argument("--macro-stride", type=int, default=8)

    catalog = sub.add_parser("validate-benchmark")
    catalog.add_argument("catalog", type=Path)
    smoke = sub.add_parser("smoke-da3")
    smoke.add_argument("job", type=Path)
    smoke.add_argument("--frames", type=int, default=3)
    smoke.add_argument("--resolution", type=int, default=392)
    smoke.add_argument("--output", type=Path, default=Path("/tmp/da3-smoke"))
    hybrid = sub.add_parser("run-hybrid")
    hybrid.add_argument("job", type=Path)
    hybrid.add_argument("run_id")
    hybrid.add_argument("--heldout-source-run", required=True)
    hybrid.add_argument("--target-triangles", type=int, default=500_000)
    hybrid.add_argument("--sdf-resolution", type=int, default=256)
    hybrid.add_argument("--samples-per-view", type=int, default=25_000)
    hybrid.add_argument("--da3-resolution", type=int, default=504)
    hybrid.add_argument("--da3-window", type=int, default=16)
    hybrid.add_argument("--da3-overlap", type=int, default=4)
    hybrid.add_argument("--cumvs-executable")
    hybrid.add_argument("--cumvs-min-crop", type=int, default=768)
    hybrid.add_argument("--cumvs-patches", type=int, default=8)
    hybrid.add_argument("--cumvs-patch-point-gate-voxels", type=float, default=2.0,
                        help="clip CUMVS points to this distance from routed support")
    hybrid.add_argument("--no-cumvs", action="store_true",
                        help="disable all CUMVS witnesses for the source ablation")
    hybrid.add_argument("--cumvs-patch-id", action="append", default=[],
                        help="select one or more routed patch IDs; default selects all")
    hybrid.add_argument("--reuse-cumvs-run",
                        help="copy exact filtered CUMVS witnesses from an immutable run")
    hybrid.add_argument("--reuse-da3-run")
    hybrid.add_argument("--reuse-vggt-run",
                        help="copy the exact registered VGGT envelope from an immutable run")
    hybrid.add_argument("--force-coarse-sdf-extraction", action="store_true",
                        help="extract the coarse SDF even when no later witness changed it")
    hybrid.add_argument("--surface-taubin-iterations", type=int, default=5,
                        help="topology-preserving passes used to remove SDF voxel terracing")
    hybrid.add_argument("--no-vggt-surface-fit", action="store_true",
                        help="keep VGGT as routing evidence but disable bounded carrier fitting")
    hybrid.add_argument("--vggt-fit-max-correspondence-voxels", type=float, default=2.0)
    hybrid.add_argument("--vggt-fit-max-displacement-voxels", type=float, default=0.75)
    hybrid.add_argument("--vggt-fit-data-weight", type=float, default=4.0)
    hybrid.add_argument("--vggt-fit-differential-weight", type=float, default=4.0)
    hybrid.add_argument("--vggt-fit-laplacian-weight", type=float, default=0.5)
    hybrid.add_argument("--cumvs-fusion-mode", choices=("sdf", "surface_residual"),
                        default="surface_residual",
                        help="apply CUMVS after meshing by default instead of binary-SDF fusion")
    hybrid.add_argument("--cumvs-fit-max-distance-voxels", type=float, default=2.0)
    hybrid.add_argument("--cumvs-fit-max-displacement-voxels", type=float, default=0.35)
    hybrid.add_argument("--no-openmvs-refine", action="store_true",
                        help="disable topology-preserving OpenMVS photo refinement")
    hybrid.add_argument("--openmvs-refine-gradient-step", type=float, default=20.02,
                        help="OpenMVS packed iterations.fractional-step value")
    hybrid.add_argument("--openmvs-refine-regularization", type=float, default=0.5)
    hybrid.add_argument("--detail-diagnostics", action="store_true",
                        help="export matched clay renders and record-only roughness metrics")
    hybrid.add_argument("--detail-baseline-run",
                        help="compare local deviation against an immutable no-source run")
    hybrid.add_argument("--no-vggt-envelope", action="store_true")
    hybrid.add_argument("--vggt-max-frames", type=int, default=12)
    hybrid.add_argument("--vggt-checkpoint", default="facebook/VGGT-1B-Commercial")
    hybrid.add_argument("--vggt-confidence-threshold", type=float, default=5.0)
    hybrid.add_argument("--vggt-min-valid-ratio", type=float, default=0.015)
    args = parser.parse_args(argv)
    if args.command == "audit-dependencies":
        from .dependencies import audit
        value = audit()
        if args.production:
            value = {k: v for k, v in value.items() if v["eligibility"] == "production_eligible"}
    elif args.command == "inspect-point-conditioning":
        from .backends.point_conditioned import inspect_contract
        value = inspect_contract(args.repo)
    elif args.command == "video-graph":
        from .video_graph import two_baseline_graph
        value = two_baseline_graph(args.frames, args.micro_radius, args.macro_stride)
    elif args.command == "validate-benchmark":
        from .benchmark import validate_catalog
        value = validate_catalog(args.catalog)
    elif args.command == "smoke-da3":
        from .backends.da3 import DA3Config, infer_pose_conditioned
        from .cameras import load_colmap_cameras
        cameras = load_colmap_cameras(args.job / "sfm" / "sparse" / "0")
        image_dir = args.job / "selected_frames" / "normalized"
        names = [name for name in sorted(cameras) if (image_dir / name).is_file()][
                :args.frames]
        if len(names) != args.frames:
            raise RuntimeError(f"requested {args.frames} frames but found {len(names)}")
        value = infer_pose_conditioned(
            [image_dir / name for name in names], [cameras[name] for name in names],
            args.output, DA3Config(process_resolution=args.resolution,
                                   window_size=args.frames, overlap=max(1, args.frames // 3)))
        value["frame_names"] = names
    else:
        from .backends.da3 import DA3Config
        from .contracts import ScaleRecord
        from .backends.vggt_envelope import VGGTEnvelopeConfig
        from .hybrid_stack import HybridStackConfig, run_hybrid_stack
        from .runner import Stage2Runner
        source = args.job / "stage2" / "runs" / args.heldout_source_run
        manifest = json.loads((source / "manifest.json").read_text())
        scale = ScaleRecord.from_dict(json.loads((source / "scale.json").read_text()))
        heldout_dir = source / "heldout_frames"
        raw = sorted((args.job / "raw").glob("*"))
        heldout = [heldout_dir / name for name in manifest["held_out_frames"]]
        runner = Stage2Runner(
            args.job, args.run_id, "hybrid_fast_hq", manifest["held_out_frames"],
            manifest.get("seeds", [0, 1, 2, 3]), scale, input_paths=raw + heldout)
        runner.run()
        value = run_hybrid_stack(
            args.job, args.run_id,
            HybridStackConfig(
                da3=DA3Config(process_resolution=args.da3_resolution,
                              window_size=args.da3_window, overlap=args.da3_overlap),
                use_vggt_envelope=not args.no_vggt_envelope,
                vggt=VGGTEnvelopeConfig(checkpoint=args.vggt_checkpoint,
                                        max_frames=args.vggt_max_frames,
                                        confidence_threshold=args.vggt_confidence_threshold,
                                        min_valid_ratio=args.vggt_min_valid_ratio),
                target_triangles=args.target_triangles,
                sdf_resolution=args.sdf_resolution,
                samples_per_observation=args.samples_per_view,
                maximum_cumvs_patches=args.cumvs_patches,
                cumvs_patch_point_gate_voxels=args.cumvs_patch_point_gate_voxels,
                use_cumvs=not args.no_cumvs,
                cumvs_patch_ids=tuple(args.cumvs_patch_id),
                reuse_cumvs_run=args.reuse_cumvs_run,
                minimum_cumvs_crop_pixels=args.cumvs_min_crop,
                cumvs_executable=args.cumvs_executable,
                reuse_da3_run=args.reuse_da3_run,
                reuse_vggt_run=args.reuse_vggt_run,
                force_coarse_sdf_extraction=args.force_coarse_sdf_extraction,
                surface_taubin_iterations=args.surface_taubin_iterations,
                use_vggt_surface_fit=(not args.no_vggt_surface_fit and
                                      not args.no_vggt_envelope),
                vggt_fit_max_correspondence_voxels=
                    args.vggt_fit_max_correspondence_voxels,
                vggt_fit_max_displacement_voxels=
                    args.vggt_fit_max_displacement_voxels,
                vggt_fit_data_weight=args.vggt_fit_data_weight,
                vggt_fit_differential_weight=args.vggt_fit_differential_weight,
                vggt_fit_laplacian_weight=args.vggt_fit_laplacian_weight,
                cumvs_fusion_mode=args.cumvs_fusion_mode,
                cumvs_fit_max_distance_voxels=args.cumvs_fit_max_distance_voxels,
                cumvs_fit_max_displacement_voxels=
                    args.cumvs_fit_max_displacement_voxels,
                use_openmvs_refine=not args.no_openmvs_refine,
                openmvs_refine_gradient_step=args.openmvs_refine_gradient_step,
                openmvs_refine_regularization_weight=
                    args.openmvs_refine_regularization,
                write_detail_diagnostics=args.detail_diagnostics,
                detail_baseline_run=args.detail_baseline_run),
            scale)
    print(json.dumps(value, indent=2, default=str))


if __name__ == "__main__":
    main()
