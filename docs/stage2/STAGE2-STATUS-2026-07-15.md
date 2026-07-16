# Stage 2 status - 2026-07-15

## End-of-session decision update

The detail-quality pass is now complete beyond the first Taubin result described
later in this file. The fast path is useful for a roughly five-minute coarse
printable candidate, but the current `DA3 -> uniform 256 binary SDF` carrier is
not an HQ geometry path. Post-processing improved metrics and normals without
removing the broad visible terraces or restoring measured relief.

The quality-first next path is the planned `masked_colmap_hq` profile. It keeps
full frames for COLMAP SfM/BA, runs dense MVS on native masked object crops,
uses COLMAP's native masked fusion, and meshes the measured fused cloud without
the uniform SDF. See
[`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md).

The known-good classical 500K control has been traced to immutable exports and
documented in [`HQ-500K-RECOVERY.md`](../recovery/HQ-500K-RECOVERY.md),
including exact SHA-256 hashes and a
recovery command.

This is the factual handoff after the first fresh Phoenix
`hybrid_fast_hq` video-to-model run. It distinguishes implemented code,
runtime-qualified components, geometry influence, and promotion status.

## Current outcome

Stage 2 has two executable candidate stacks:

1. `classical_core` consumes parent COLMAP dense reconstruction, builds
   evidence, fits/extracts a candidate, and evaluates held-out views.
2. `hybrid_fast_hq` stops the parent after sparse cameras and masks, then runs
   DA3, a VGGT envelope, CUMVS crop witnesses, master-SDF fusion, a post-SDF
   CasDiff uncertainty route, adaptive extraction, and record-only evaluation.

The hybrid is now a real fresh-video-to-STL path and removes the 106-minute
COLMAP PatchMatch stage. On Phoenix its coarse silhouette matched the classical
control at a 5:16 customer-path runtime. A guarded Taubin-5 regularization pass
now removes much of the extraction terracing without changing topology, adding
triangles, or materially changing volume. Fine relief is still poor, so the
path is not promoted and is not yet a quality replacement for the classical
surface.

All current Stage 2 gates are `record_only`.

## Executed hybrid DAG

```text
camera_route
  -> da3_depth
  -> vggt_envelope
  -> coarse_sdf
  -> cumvs_route
  -> cumvs_patches
  -> master_sdf
  -> casdiff_uncertainty_route
  -> casdiff_patches
  -> final_sdf
  -> adaptive_extract
  -> record_only_evaluation
```

The parent graph supplied lossless frames, leakage-free held-out reservation,
COLMAP sparse cameras, bundle adjustment, sparse cloud, and aligned masks. It
skipped COLMAP dense reconstruction, Poisson, legacy decimation, texturing, and
the old export chain.

## Integration truth table

| Component | Implemented/wired | Ran fresh on Phoenix | Geometry authority/influence |
|---|---:|---:|---|
| COLMAP sparse cameras | Yes | Yes | Camera baseline |
| DA3-Base | Yes | Yes | Coarse depth and evidence |
| VGGT envelope | Yes | Yes | Conservative low-frequency envelope |
| Camera-ray coarse SDF | Yes | Yes | Coarse proxy |
| CUMVS crop witness | Yes | Yes | Experimental measured witness |
| Master/final SDF | Yes | Yes | Candidate volume authority |
| CasDiff uncertainty router | Yes | Yes | Selected 4 patches / 18,398 faces |
| CasDiffMVS inference | Adapter/gated | No checkpoint/runtime | Zero influence |
| GLUEMAP route | Adapter/diagnostic | No; COLMAP retained | Zero influence |
| Adaptive extraction | Yes | Yes | Final candidate mesh |
| ReconViaGen | Separate research path | No | Zero influence |
| Automatic promotion | Framework only | Record-only | Disabled |

VGGT now has an explicit `VGGT_NATIVE` frame, camera-center similarity
registration into `COLMAP_WORLD`, transform history, exact mask warping through
its square-pad coordinates, a commercial-checkpoint gate, and a dedicated SDF
source bit. It remains inferred low-frequency structure, not measured detail.

CUMVS now uses coherent surface patches, minimum 768-pixel HQ crops, exact crop
intrinsics, the correct camera-to-world rotation/camera-center convention, mask
filtering, and safe witness gating. The local CUDA executable is auto-discovered
from the WSL home directory.

## Fresh Phoenix benchmark

Job:

```text
jobs-ai/stage2-phoenix-fresh-hybrid-v1/
```

Run:

```text
stage2/runs/phoenix-fresh-hybrid-hq-v1/
```

Input was the original 33.046667-second 1920x1080 H.264 phone video. The run
did not reuse SfM or Stage 2 artifacts.

### Geometry and evaluation

- 251,182 triangles; 125,509 vertices.
- Watertight, winding-consistent, one component.
- Held-out frames: `f_000001.png`, `f_000061.png`, `f_000106.png`,
  `f_000197.png`.
- Silhouette IoU: `0.7549 / 0.8474 / 0.8024 / 0.7032`.
- Mean silhouette IoU: `0.7770`.
- Mean boundary distance: `3.9614 px`.
- Classical control mean silhouette IoU: approximately `0.7795`.
- Reported evidence coverage: 25.6% measured-high, 46.4% measured-low,
  28.0% prior-only.

The evidence fractions are currently derived primarily from DA3 observations,
not complete VGGT+CUMVS cross-estimator provenance. Treat them as provisional.

The quality report score is 83 (`Good`) with geometry 0.8783, but the score is
based on held-out silhouette/boundary and mesh integrity. It does not measure
fine relief, curvature noise, or held-out surface normals/depth. The user's
visual assessment that the surface is poor and grainy is therefore compatible
with the recorded metrics and is the controlling quality finding.

### Timing

- Customer path excluding record-only evaluation: 315.9 s (5:16).
- Record-only evaluation: 81.7 s.
- Pipeline-accounted wall time: 397.6 s.
- Observed command wall time: about 6:43.
- GPU time: 166.0 s.

Major parent stages: SfM 95.6 s, masks 51.1 s, Stage 2 core 190.7 s. Major
Stage 2 steps: DA3 27.8 s, VGGT 18.7 s, CUMVS route 13.3 s, CUMVS patches
23.9 s, adaptive extraction 16.3 s, and evaluation 81.7 s.

## Current surface-quality diagnosis

The matched detail pass completed after the first fresh run:

- no CUMVS: 243,734 triangles, mean IoU `0.773161`;
- all original CUMVS patches: 251,182 triangles, mean IoU `0.776513`;
- eight one-patch runs: `0002` and `0005` added the most geometry and reduced
  mean IoU; `0003` had the best single-patch IoU delta (`+0.002287`);
- locality-gated CUMVS: 243,910 triangles, mean IoU `0.773812`, 1,063 accepted
  points across three patches, and 97.5% of changed vertices inside a
  four-voxel support feather.

The aligned VGGT-to-uniform-256-SDF transition introduces the dominant visible
stair-stepping before CUMVS. Original CUMVS crop clouds also failed spatial
locality because mask filtering retained object points outside routed support;
the new two-voxel point gate fixes that safety defect.

The first offline representation matrix rejected direct scalar-SDF extraction
(non-watertight and geometrically divergent), VGGT reprojection (3.0-6.2%
volume inflation), and subdivision to the 500k ceiling (more triangles without
new geometry). Five Taubin passes were the least-destructive deblocking choice:

- `phoenix-detail-taubin5-none-v1`: 243,734 triangles, mean IoU `0.773565`,
  mean boundary distance `4.0813 px`, p95 normal variation `44.5441` degrees;
- `phoenix-detail-taubin5-local-v1`: 243,910 triangles, mean IoU `0.774241`,
  mean boundary distance `4.0745 px`, p95 normal variation `44.5668` degrees,
  and `-0.0842%` regularization volume drift.

The latter is the current hybrid winner. It improves smoothness and slightly
improves held-out accuracy over locality-gated CUMVS without regularization,
but remains below the classical control mean IoU near `0.7795`. This is a safe
representation cleanup, not recovered physical relief.

- SDF resolution 256 gave a voxel size near `0.00915` COLMAP-world units on
  Phoenix. This is a likely hard quantization/stair-step ceiling for shallow
  detail.
- CUMVS contributes sparse points with estimated normals through oriented-point
  fusion. Noisy mid-frequency witnesses may be creating surface grain.
- The 500,000-triangle setting is a ceiling. Extraction produced 251,182
  triangles and the current conforming decimator only reduces; it does not
  subdivide to allocate unused triangles to supported relief.
- Silhouette-only held-out evaluation cannot distinguish a smooth faithful
  surface from a grainy surface with the same outline.

Those proposed ablations were subsequently completed. Their outcome is
recorded below and supersedes the old next-pass recommendation.

## Late detail-quality ablations

### Bounded VGGT carrier fitting

- The first unguarded fit failed the volume gate at `+1.1059%` and remains an
  immutable failed run.
- A safe low-strength fit reached mean IoU `0.774268` but moved the surface too
  little to matter visually.
- A stronger fit covered 54.9% of the carrier and required volume-bias
  correction to finish at the 1% limit. It reached mean IoU `0.774017`, mean
  boundary `4.08977 px`, and normal p95 `44.1656` degrees. Terraces remained.

Conclusion: bounded fitting is safe engineering, but vertex motion cannot
restore continuous topology already quantized by the binary SDF. Revisit only
after changing the carrier.

### Local CUMVS residual fitting

`phoenix-detail-vggt-fit-cumvs-residual-v1` retained 1,063 locality-gated
points, supported 796 vertices (`0.6535%`), and produced only `0.0104%` volume
change. Mean IoU was `0.773983`. This is the correct safe/local architecture,
but it lacks global coverage. Preserve it for future small measured repairs;
do not treat it as the base-surface solution.

### Continuous base from the open VGGT envelope

Screened-Poisson depth-9/depth-10 candidates were roughly 500K triangles but
non-watertight and about `+215%` in volume. The open envelope produced a large
unsupported closing surface behind the bird. Reject this route unless a closed,
visibility-constrained envelope becomes available.

### OpenMVS RefineMesh

The adapter was repaired for the local sparse layout, OPENCV-to-undistorted
PINHOLE export, scene working directory, and full output capture. Source review
also established that `--gradient-step 20.02` encodes 20 iterations at a 0.2
step, while integer `20` is a zero-step no-op.

- forced remeshing collapsed 243,910 faces to 10,396 and regressed normal p95
  to `65.91` degrees with `-4.217%` volume drift;
- topology-preserving 0.1 refinement: mean IoU `0.7751843`, boundary
  `4.0702707 px`, normal p95 `34.8196` degrees, volume `-0.5883%`;
- displacement-guarded 0.2 refinement: mean IoU `0.7758404`, boundary
  `4.0448484 px`, normal p95 `34.0294` degrees, volume exactly at the `-1%`
  guard.

All topology-preserving candidates retained 243,910 faces, watertightness,
winding, and one component. The numerical improvement is real, but matched clay
inspection still shows the same broad stepped carrier. Keep this as an optional
evaluation-only post-refine after a better carrier; OpenMVS remains AGPL and
requires a product legal decision.

The optional `openmvs_refine` step is wired after adaptive extraction and has
unit coverage. The offline Phoenix A/B completed, but a fresh end-to-end parent
run exercising the newly wired step was interrupted before completion. Do not
describe it as a completed fresh integrated benchmark.

## Validation status

The last verified Stage 2 suite passed 47 tests in WSL:

```bash
cd "/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker"
PYTHONPATH="$PWD/colmap-trellis" \
  /home/ben/photo3d-pipeline/.venv/bin/python \
  colmap-trellis/tests/test_stage2_core.py
```

## Important artifacts

```text
jobs-ai/stage2-phoenix-fresh-hybrid-v1/
  reports/quality.json
  stage2/runs/phoenix-fresh-hybrid-hq-v1/
    manifest.json
    summary.json
    metrics/cand_b9d8a7b3813b91d1.json
    debug/turntable.png
    exports/model_hq.glb
    exports/model_normalized.stl
```

Desktop STL copy:

```text
C:\Users\Ben\Desktop\Phoenix_Stage2_HQ.stl
C:\Users\Ben\Desktop\Phoenix_Stage2_Smooth_Locality_Gated.stl
```

Do not overwrite this run. All detail ablations need new immutable run IDs.
