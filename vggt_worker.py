"""VGGT worker entry point — Phase 7 of VGGT-RECONSTRUCTION-PLAN.md.

run_vggt_job(job_dir, params) is the whole public surface. Requires an
existing job_dir that already has selected_frames/normalized/ from a prior
COLMAP-path run (ValidateInput -> NormalizeImages at minimum) — this module
never re-implements frame extraction/scoring/selection, it reads that
directory directly, exactly the "accepts the orbit frames already produced
by my existing pipeline" requirement.

Reuses Ctx/StageError/jwrite from reconstruction_pipeline.py read-only (those
were already generic, ctx-only classes before this track existed — nothing
there is modified). Everything VGGT-specific comes from the standalone
vggt_* modules (vggt_infer, vggt_confidence, vggt_fusion, vggt_scale,
vggt_mesh_export), none of which import or alter reconstruction_pipeline.py's
stage functions.

New error codes (extends the design doc's §15 table; E7xx was unused):
  E701 — precondition failed (no selected_frames/normalized/ yet)
  E702 — too few frames survived confidence filtering, or GPU OOM ladder exhausted
  E703 — STL gate failed (mirrors E602's "badge, not job failure" philosophy)

Run for real against phoenix01 on Modal 2026-07-10 (via vggt_worker_modal.py):
first attempt failed E702 (see the mask-alignment note above and the
confidence_mode default note in vggt_fusion.py — both were real bugs found
and fixed against this actual run, not synthetic data).
"""

import time
from pathlib import Path

from reconstruction_pipeline import Ctx, StageError, jwrite
from vggt_fusion import VGGT_DEFAULTS, integrate_tsdf
from vggt_mesh_export import clean_and_export_vggt
from vggt_scale import apply_scale_calibration, write_scale_calibration_arbitrary, write_scale_calibration_two_point

VGGT_PROGRESS = {"VGGTInference": 40, "FilterConfidence": 5, "TSDFFusion": 30,
                 "CleanMeshVGGT": 15, "ExportSTLVGGT": 10}
VGGT_USER_LABELS = {"VGGTInference": "Running VGGT", "FilterConfidence": "Running VGGT",
                    "TSDFFusion": "Building geometry", "CleanMeshVGGT": "Building geometry",
                    "ExportSTLVGGT": "Packaging files"}


def _compute_foreground_masks(frames_dir: Path, preds) -> list:
    """Fresh rembg (isnet-general-use — same model reconstruction_pipeline.py's
    GenerateMasks stage uses) on the exact frames VGGT consumed, then warped
    into VGGT's 518x518 grid via vggt_cameras.warp_mask_through_square_pad.
    Deliberately not reusing reconstruction_pipeline.py's masks/ directory —
    see run_vggt_job's comment on why that's a different pixel space."""
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    from vggt_cameras import warp_mask_through_square_pad

    session = new_session("isnet-general-use")
    masks = []
    for name, coords_row in zip(preds.frame_names, preds.square_pad_coords):
        try:
            img = Image.open(frames_dir / name).convert("RGB")
            raw_mask = np.asarray(remove(img, session=session, only_mask=True)) > 127
            masks.append(warp_mask_through_square_pad(raw_mask, coords_row, preds.image_size[0]))
        except Exception:
            masks.append(None)  # this frame integrates without a mask rather than killing the job
    return masks


def run_vggt_job(job_dir: Path, params: dict) -> dict:
    job_dir = Path(job_dir)
    frames_dir = job_dir / "selected_frames" / "normalized"
    if not frames_dir.exists():
        raise StageError("E701", "Run the standard scan first — VGGT reconstruction needs the "
                                  "selected frames from an existing job.",
                         dev=f"missing {frames_dir}")

    ctx = Ctx(job_dir, params)
    vggt_cfg = dict(VGGT_DEFAULTS, **(params.get("vggt") or {}))
    max_frames = vggt_cfg.get("max_frames", 50)
    timings = {}

    import vggt_infer  # deferred: only this module needs torch/vggt to import

    debug_dir = ctx.d("debug", "vggt")
    t0, attempt = time.time(), 0
    while True:
        try:
            preds = vggt_infer.infer_from_frame_dir(
                frames_dir, debug_dir, max_frames=max_frames,
                precision=vggt_cfg.get("precision", "auto"),
                checkpoint=vggt_cfg.get("checkpoint", vggt_infer.VGGT_CHECKPOINT))
            break
        except Exception as e:  # noqa: BLE001 — deliberately broad: torch's OOM exception type
                                # has changed across versions (RuntimeError vs
                                # torch.cuda.OutOfMemoryError); match on message instead.
            attempt += 1
            is_oom = "out of memory" in str(e).lower()
            if is_oom and attempt < 2:
                max_frames = max(max_frames // 2, 10)
                ctx.warn(f"Reduced VGGT frame count to {max_frames} after a GPU memory "
                        f"error and retried.")
                continue
            raise StageError("E702", "VGGT reconstruction ran out of GPU memory for this capture.",
                             dev=str(e), transient=is_oom) from e
    timings["VGGTInference"] = round(time.time() - t0, 1)

    # NOT reusing the COLMAP path's masks/ (confirmed empirically 2026-07-10:
    # generate_masks() runs rembg on dense/workspace/images — COLMAP's
    # *undistorted* crop — a different pixel space than selected_frames/
    # normalized). Instead, run rembg FRESH on the exact frames VGGT
    # consumed, then warp that mask through the same square-pad+resize
    # composition VGGT's own preprocessing used (vggt_cameras.
    # warp_mask_through_square_pad) so it lands on the right pixel grid.
    #
    # This mask is load-bearing, not optional: confirmed on two different
    # real objects (phoenix, sneaker) that WITHOUT it, a large static
    # background surface reconstructs more solidly/consistently across
    # views than the actual object and dominates the TSDF's volume budget —
    # the object came out as a thin raised relief on a big flat slab both
    # times, regardless of material (so not a specularity-specific issue).
    existing_masks = _compute_foreground_masks(frames_dir, preds)
    if not any(m is not None for m in existing_masks):
        ctx.warn("Foreground segmentation found nothing on any VGGT frame; running "
                "without a foreground mask.")
        existing_masks = None

    t0 = time.time()
    try:
        raw_mesh, tsdf_stats = integrate_tsdf(
            preds.depth_maps, preds.confidence_maps, preds.extrinsics, preds.intrinsics,
            preds.image_size, cfg=vggt_cfg, existing_masks=existing_masks)
    except RuntimeError as e:
        raise StageError("E702", "This capture didn't have enough confident depth for a VGGT "
                                  "reconstruction.", dev=str(e)) from e
    timings["TSDFFusion"] = round(time.time() - t0, 1)

    scale_ref = params.get("scale_ref")
    if scale_ref:
        calibration = write_scale_calibration_two_point(
            job_dir, scale_ref["point_a"], scale_ref["point_b"], scale_ref["distance_mm"])
    else:
        calibration = write_scale_calibration_arbitrary(job_dir, params.get("target_size_mm", 100.0))
    target_size_mm = apply_scale_calibration(raw_mesh, calibration)
    ctx.params = dict(ctx.params, target_size_mm=target_size_mm)

    t0 = time.time()
    mesh_dir, exports_dir = ctx.d("mesh"), ctx.d("exports")
    try:
        cleanup_report = clean_and_export_vggt(
            ctx, mesh_dir, exports_dir, raw_mesh, export_tris=vggt_cfg.get("export_tris", 300_000))
    except Exception as e:
        raise StageError("E703", "We couldn't produce a printable STL from the VGGT "
                                  "reconstruction.", dev=str(e)) from e
    timings["CleanMeshVGGT"] = round(time.time() - t0, 1)

    if not cleanup_report["stl_ok"]:
        ctx.warn("VGGT reconstruction: this scan isn't sealed enough for 3D printing (E703).")

    report = {
        "pipeline": "vggt",
        "status": "complete" if cleanup_report["stl_ok"] else "complete_with_warnings",
        "warnings": ctx.warnings,
        "timings_s": timings,
        "n_frames_used": max_frames,
        "tsdf": {k: v for k, v in tsdf_stats.items() if k != "per_frame"},
        "confidence_per_frame": tsdf_stats.get("per_frame"),
        "cleanup": cleanup_report,
        "scale_calibration": calibration,
    }
    jwrite(job_dir / "reports" / "quality_vggt.json", report)
    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--target-size-mm", type=float, default=100.0)
    a = ap.parse_args()
    params = {"target_size_mm": a.target_size_mm}
    if a.max_frames:
        params["vggt"] = {"max_frames": a.max_frames}
    result = run_vggt_job(a.job_dir, params)
    print(f"{result['pipeline']}: {result['status']} — {result['cleanup']['stl']}")
