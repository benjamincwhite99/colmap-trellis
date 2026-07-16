# `masked_colmap_hq` implementation plan

Updated 2026-07-15.

Status: planned pivot, not yet implemented or benchmarked. This is the next
quality-first Stage 2 path. It keeps the customer input to one ordinary phone
video and does not add a new reconstruction backend.

## Decision

Make measured COLMAP depth the final geometry authority again, but prevent the
background from entering dense reconstruction. Keep full frames for sparse SfM
and bundle adjustment, then run dense MVS on masked, native-resolution object
crops. Fuse with COLMAP's native mask support and mesh the fused measured cloud
directly. Do not pass the accepted HQ mesh through the uniform 256 binary SDF.

```text
one phone video
  -> full-frame COLMAP SfM + bundle adjustment
  -> coverage-selected solved views (first A/B: 48 versus 64)
  -> native undistorted images
  -> aligned object masks
  -> object crops with corrected PINHOLE intrinsics
  -> COLMAP PatchMatch
  -> masked StereoFusion
  -> screened Poisson + existing repair/normalization/export
  -> held-out geometry evaluation
```

This is a real representation pivot from `hybrid_fast_hq`: the measured dense
surface is authoritative and the quantizing uniform SDF is absent from the
final path.

## Why this is the next experiment

- The known-good classical HQ 500K artifact already has smooth measured relief
  and a Phoenix mean held-out silhouette IoU of `0.7794807`.
- The fast hybrid reached comparable coarse silhouette quickly, but its binary
  256 SDF destroyed surface continuity before post-processing could help.
- VGGT carrier fitting, localized CUMVS residuals, continuous Poisson from an
  open VGGT envelope, and OpenMVS RefineMesh did not remove the broad terraces.
- Segmentation before dense matching should cut wasted background work while
  retaining the solved full-frame camera geometry.

## Verified local COLMAP capability

The installed local COLMAP 4.2 help was checked on 2026-07-15:

- `patch_match_stereo` does not expose a mask option;
- `stereo_fusion` does expose `--StereoFusion.mask_path`.

Therefore the first implementation should not rewrite binary depth maps.
PatchMatch runs on object crops and native aligned masks are supplied directly
to fusion. Any manual depth masking is a later A/B only if native masked fusion
leaks.

## Required pipeline changes

### 1. Split dense-workspace construction from PatchMatch

`reconstruction_pipeline.py` currently puts undistortion/workspace creation and
PatchMatch in `run_dense_reconstruction`, while `GenerateMasks` occurs after
that stage. Split it into explicit stages:

1. `BuildDenseWorkspace`
2. `GenerateDenseMasks`
3. `SelectDenseViews`
4. `BuildMaskedCropWorkspace`
5. `RunPatchMatch`
6. `RunMaskedFusion`

Keep the existing classical stage graph intact for its current profiles. Add
the split graph only for `masked_colmap_hq` until the new path passes its gates.

### 2. Keep full images for camera solving

Run feature extraction, matching, mapping, and bundle adjustment on normal
full frames. Background texture can help camera estimation and should not be
removed before SfM. Reserve held-outs before any dense view selection.

The existing `coverage_selection` code currently records a warning rather than
changing the reconstruction. Make it select solved training views after bundle
adjustment. The first controlled matrix is exactly 48 versus 64 selected views.

### 3. Generate masks in undistorted coordinates

Start with the existing rembg mask plus the existing SAM2 refinement path. The
mask used for a dense image must be pixel-aligned with that undistorted image.
Record the source mask, every resize/crop transform, and a mask-overlay preview.

Do not add video propagation, a new segmenter, or a new MVS backend in the first
implementation. Those are separate ablations after this baseline exists.

### 4. Build native object crops

Extend `stage2/dense_workspace.py` with a masked-crop workspace builder:

- compute the tight nonzero mask box;
- add 12% padding for the first run and 15% for the paired A/B;
- clamp to the undistorted image bounds;
- never upscale a crop;
- cap oversized crops at a 1600-pixel maximum dimension;
- export each crop as its own `PINHOLE` camera entry.

For a crop whose top-left corner in the undistorted image is `(x0, y0)` and
whose optional downscale is `s`, update intrinsics as:

```text
fx' = s * fx
fy' = s * fy
cx' = s * (cx - x0)
cy' = s * (cy - y0)
```

Crop the RGB image and mask with the identical integer box and scale. Write an
audit record containing the original size, crop box, scale, old/new intrinsics,
mask area, and output hashes.

### 5. Run PatchMatch and native masked fusion

Generate `stereo/patch-match.cfg` from only the selected training images. Use
one strict, fixed PatchMatch/fusion preset for the 48/64 comparison. Do not tune
multiple axes at once.

Pass the crop-mask directory to:

```text
colmap stereo_fusion --StereoFusion.mask_path <aligned-mask-directory> ...
```

Fail closed if a selected image has no mask, a mask dimension differs from its
image, or a held-out image appears in the dense config.

### 6. Mesh without the uniform SDF

Use the existing screened-Poisson, cleanup, hole-repair, normalization, and STL
export path on the masked fused point cloud. Preserve a 500K-triangle evaluation
artifact for direct comparison with `phoenix-core-hq500k-v1`.

VGGT and CUMVS remain out of the first masked baseline. If the baseline wins,
VGGT may later fill explicitly detected unobserved regions and CUMVS may repair
small measured patches. Neither may become global geometry authority without a
new promotion result.

## Proposed profile

Add `masked_colmap_hq` with explicit, recorded parameters:

| Setting | First value / A/B |
|---|---|
| customer input | one ordinary phone video |
| sparse images | full, lossless selected frames |
| dense views | 48 versus 64 coverage-selected training views |
| mask source | existing rembg + SAM2 refinement |
| crop padding | 12% versus 15% only after the view-count result |
| crop scaling | no upscale; max dimension 1600 |
| dense preset | one strict fixed preset |
| fusion | native `StereoFusion.mask_path` |
| mesh | existing screened Poisson and repair |
| target artifact | watertight 500K STL |
| SDF authority | none |

The normal runtime target is under 45 minutes and the hard target is under 50
minutes. These are planning gates, not measured claims.

## File and symbol map

Expected implementation surface:

- `reconstruction_pipeline.py`: add the profile and split dense stages; activate
  solved-pose view selection; preserve the old graph for other profiles.
- `stage2/dense_workspace.py`: build audited native masked crops and corrected
  per-crop cameras.
- the existing mask module/stage: emit undistorted, crop-aligned masks before
  PatchMatch and fusion.
- the COLMAP command adapter: emit selected-view PatchMatch config and
  `--StereoFusion.mask_path`.
- Stage 2 contracts/evaluation: record crop transforms, mask leakage, selected
  views, timings, and the classical-control comparison.

## Required artifacts

Each run should retain:

```text
dense_full/
  images/ sparse/ masks/ mask_overlays/
dense_masked/
  images/ masks/ sparse/ stereo/ crop_manifest.json
fusion/
  fused.ply fusion_report.json
mesh/
  raw_poisson.ply filled_highpoly.ply model_500k.ply
evaluation/
  heldout_metrics.json clay_turntable/
exports/
  model_normalized.stl model_hq.glb
```

## Tests before a full run

1. Crop-intrinsics projection round-trip on synthetic cameras.
2. Exact image/mask dimension and crop-box agreement.
3. No crop is upscaled and every oversize crop respects the cap.
4. Only coverage-selected training views appear in `patch-match.cfg`.
5. No held-out frame enters PatchMatch, fusion, fitting, or tuning.
6. Fusion command contains the expected native mask path.
7. Missing/misaligned masks fail closed.
8. A tiny real workspace produces depth maps and a masked fused cloud.
9. The final mesh remains watertight, winding-consistent, and one component.

## Phoenix A/B and promotion gates

Freeze the source video, sparse solution, held-outs, scale, orientation,
evaluation raster size, mesh triangle target, and Poisson/repair settings.
Compare:

1. immutable `phoenix-core-hq500k-v1` classical control;
2. `masked_colmap_hq`, 48 views;
3. `masked_colmap_hq`, 64 views.

Promotion requires all of the following:

- no visible terrace/voxel stair-step pattern in matched clay renders;
- mean held-out silhouette at least approximately the classical `0.7795`
  control without a material boundary-distance regression;
- fused background fraction below 0.5%;
- watertight, winding-consistent, one-component printable STL;
- visible relief/crease preservation, not merely a high triangle count;
- normal runtime below 45 minutes, with 50 minutes as a hard ceiling.

If both 48 and 64 views miss the geometry gates, diagnose the dense masks,
crop calibration, and fusion evidence before introducing another backend.

## Non-goals for the first implementation

- no new reconstruction backend;
- no uniform SDF in the accepted geometry path;
- no VGGT global replacement or generative completion;
- no CUMVS global fusion;
- no depth-map binary rewriting unless native masked fusion is proven
  insufficient;
- no broad parameter sweep before the 48/64 controlled result.
