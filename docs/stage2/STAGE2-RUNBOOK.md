# Stage 2 local runbook

This runbook reflects the verified local setup after the fresh Phoenix
`hybrid_fast_hq` run on 2026-07-15.

The fast profile is no longer the recommended HQ path. Its uniform 256 binary
SDF remains visibly terraced after the completed fitting/refinement ablations.
For the next implementation read
[`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md). For the
known-good classical artifact and exact recovery commands read
[`HQ-500K-RECOVERY.md`](../recovery/HQ-500K-RECOVERY.md).

## Environment

- Windows workspace: `C:\Users\Ben\Desktop\3d Model Pipeline Worker`
- WSL distribution: `Ubuntu-24.04`
- Python: `/home/ben/photo3d-pipeline/.venv/bin/python`
- GPU: RTX 5070 Ti, 16 GB
- CUDA: 13.3, native architecture `sm_120`
- DA3 source: `/home/ben/Depth-Anything-3`
- CUMVS source: `/home/ben/cuda-multi-view-stereo`
- CUMVS executable:
  `/home/ben/cuda-multi-view-stereo/build-sm120/samples/app_patch_match_mvs`
- CUDA OpenCV: `/home/ben/opencv-cuda-4.13`

OpenCV 4.13 includes the official CUDA 13.2+ contrib fix commit `f2854f4` in
this local build.

## Current paths

### Classical path

```text
video -> frames -> COLMAP sparse -> COLMAP PatchMatch/fusion -> Poisson
      -> cleanup/texture/export
```

This remains the fallback surface-quality control but its Phoenix dense stage
took about 106 minutes.

### `hybrid_fast_hq`

```text
video -> lossless selected frames -> COLMAP sparse cameras and masks
  -> DA3 depth -> VGGT conservative envelope -> coarse SDF
  -> coherent CUMVS crops -> master SDF
  -> post-SDF CasDiff disagreement routing -> optional CasDiff witnesses
  -> final SDF -> adaptive extraction -> record-only evaluation -> GLB/STL
```

ReconViaGen is not part of this profile. CasDiff has no cleared local runtime
or checkpoint and therefore currently contributes nothing. GLUEMAP is invoked
only by camera diagnostics and was not needed on Phoenix.

Use this profile when a fast coarse/fallback candidate is useful. Do not use it
as the current HQ surface-quality reference.

### Planned `masked_colmap_hq`

```text
full-frame sparse solve -> 48/64 solved-pose view selection
  -> native undistorted masks and object crops
  -> COLMAP PatchMatch -> native masked StereoFusion
  -> screened Poisson/repair -> 500K evaluation STL
```

This profile is documented but not implemented yet. It adds no backend and
removes the uniform SDF from final geometry authority.

## Shell setup

From PowerShell use `wsl.exe -d Ubuntu-24.04`, then:

```bash
cd "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker"
export PYTHONPATH="$PWD/colmap-trellis"
PY=/home/ben/photo3d-pipeline/.venv/bin/python
```

## Dependency audit

```bash
$PY -m stage2.cli audit-dependencies
$PY -m stage2.cli audit-dependencies --production
```

## Start from a new video

Use a new job directory and run ID:

```bash
$PY reconstruction_pipeline.py \
  --input /path/to/capture.mov \
  --job-dir jobs-ai/my-stage2-job \
  --tier print \
  --stage2-lossless-frames \
  --stage2-execute \
  --stage2-profile hybrid_fast_hq \
  --stage2-run-id hybrid-first \
  --stage2-target-triangles 500000 \
  --stage2-sdf-resolution 256 \
  --stage2-evidence-per-view 25000
```

The current WSL adapter auto-discovers the CUMVS executable at
`~/cuda-multi-view-stereo/build-sm120/samples/app_patch_match_mvs`; the old
handoff limitation saying the parent CLI could not run CUMVS is obsolete.
Always inspect `steps/cumvs_patches/report.json` to confirm that a discovered
executable actually produced accepted witnesses.

## Run on an existing sparse job

```bash
JOB="jobs-ai/stage2-phoenix-fresh-hybrid-v1"
RUN="phoenix-detail-ablation-01"

$PY -m stage2.cli run-hybrid "$JOB" "$RUN" \
  --heldout-source-run phoenix-fresh-hybrid-hq-v1 \
  --target-triangles 500000 \
  --sdf-resolution 256 \
  --samples-per-view 25000 \
  --da3-resolution 504 \
  --da3-window 16 \
  --da3-overlap 4
```

Use a new run ID for every quality experiment. Only reuse an ID to test resume
or cache behavior with identical inputs and configuration.

## Verified Phoenix result

```text
Job: jobs-ai/stage2-phoenix-fresh-hybrid-v1
Run: stage2/runs/phoenix-fresh-hybrid-hq-v1
Customer path: 315.9 s (5:16)
Evaluation: 81.7 s
Triangles: 251,182
Held-out IoU: 0.7549 / 0.8474 / 0.8024 / 0.7032
```

The STL is also copied to:

```text
C:\Users\Ben\Desktop\Phoenix_Stage2_HQ.stl
```

This fast hybrid file is not the smoother classical HQ 500K control. The exact
classical files are `phoenix_stage2_HQ_500k.stl` and `.glb`; verify and recover
them using `HQ-500K-RECOVERY.md` rather than relying on similar filenames.

## Outputs

```text
<job>/stage2/runs/<run_id>/
  manifest.json
  scale.json
  summary.json
  aliases/candidate.json
  candidates/<candidate_id>/candidate.json
  steps/<step_name>/step.json
  steps/<step_name>/report.json
  evidence/*.npz
  metrics/<candidate_id>.json
  debug/turntable.png
  debug/*_confidence.ply
  exports/model_hq.glb
  exports/model_normalized.stl  # unknown physical scale
  exports/model.stl             # only with measured millimetre scale
```

Trust `summary.json` for final paths and each step report for actual optional
backend influence. A `succeeded` optional step may legitimately contribute
zero geometry.

## Detail-quality comparison protocol

The Phoenix none/all/eight-single-patch matrix can be resumed safely with:

```bash
bash colmap-trellis/run_stage2_detail_ablations.sh
```

The script skips runs that already contain `summary.json`. The aggregate is:

```text
jobs-ai/stage2-phoenix-fresh-hybrid-v1/stage2/analyses/
  phoenix-detail-cumvs-v1/REPORT.md
  phoenix-detail-cumvs-v1/report.json
```

`run-hybrid` now supports `--no-cumvs`, repeatable `--cumvs-patch-id`, exact
`--reuse-da3-run` / `--reuse-vggt-run` / `--reuse-cumvs-run`,
`--force-coarse-sdf-extraction`, `--detail-diagnostics`, and
`--detail-baseline-run`. Reused CUMVS witnesses are accepted only when their
routed face IDs exactly match the active patch. The default two-voxel
`--cumvs-patch-point-gate-voxels` prevents crop points from rebuilding geometry
outside routed support.

The present held-out evaluator is strong for silhouette/background cleanup but
does not establish fine surface fidelity. For the next detail pass compare:

- aligned VGGT envelope, coarse SDF, master SDF, final SDF, and STL clay
  renders;
- CUMVS disabled, all patches, and one-patch-at-a-time ablations;
- local normal variation, curvature spectrum, and surface deviation;
- changes outside each routed patch;
- all four held-out silhouette IoUs and boundary distances;
- watertightness, components, winding, repair delta, and self-intersections;
- core runtime separately from record-only evaluation.

Do not choose by the quality score, triangle count, point count, ICP residual,
watertightness, or process exit alone. The current score of 83 is dominated by
silhouette/boundary and does not contradict the visibly grainy STL.

## Run tests

```bash
cd "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker"
PYTHONPATH="$PWD/colmap-trellis" \
  /home/ben/photo3d-pipeline/.venv/bin/python \
  colmap-trellis/tests/test_stage2_core.py
```

Last verified result: 47 passing tests.

## Troubleshooting

### CUMVS unavailable

Confirm the executable and libraries:

```bash
export LD_LIBRARY_PATH="/home/ben/opencv-cuda-4.13/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
/home/ben/cuda-multi-view-stereo/build-sm120/samples/app_patch_match_mvs --help
```

### Optional step succeeded but contributed nothing

Inspect:

```text
steps/camera_route/route.json
steps/vggt_envelope/report.json
steps/cumvs_patches/report.json
steps/casdiff_uncertainty_route/report.json
steps/casdiff_patches/report.json
steps/master_sdf/report.json
```

### STL is `model_normalized.stl`

That is correct without a supplied known distance and two picked mesh points.
Do not rename it to imply millimetres.
