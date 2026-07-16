# Stage 2 next steps

Updated 2026-07-15 after the full fast-path detail-quality pass.

## Decision

Stop treating `hybrid_fast_hq` as the likely HQ geometry path. Preserve it as a
fast outline/fallback/research branch, but do not spend another iteration on
smoothing or locally refining its current uniform-256 binary-SDF carrier.

The next quality-first implementation is `masked_colmap_hq`, documented in
[`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](../plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md).
It uses full frames for camera solving, native masked object crops for COLMAP
PatchMatch, native masked fusion, and the existing Poisson/repair/export path.
Measured COLMAP depth is the geometry authority; the uniform SDF is not in the
accepted final path.

## What this session ruled out

| Experiment | Result | Why it did not solve the defect | Revisit? |
|---|---|---|---|
| no-CUMVS and per-patch CUMVS ablations | Grain already present without CUMVS | Primary terracing begins at the authoritative uniform 256 SDF | Keep the locality gate; do not pursue global CUMVS fusion |
| five-pass guarded Taubin | Large normal-variation improvement, little volume drift | Deblocks facets but cannot recreate relief/topology removed upstream | Keep as a safe optional cleanup, not a detail solution |
| bounded VGGT carrier fit | Safe and measurable, visually negligible even when strengthened | The carrier topology is already quantized; vertex motion cannot restore missing continuity | Only after replacing the carrier |
| locality-gated CUMVS residual fit | 1,063 points and 0.65% vertex support; globally negligible | Correctly local but far too sparse to repair the whole surface | Later as a small measured repair layer |
| direct screened Poisson from open VGGT envelope | About 500K triangles but non-watertight and roughly +215% volume | Open/inferred envelope closes through unsupported space | Only with a closed visibility-constrained envelope |
| OpenMVS forced remesh | Collapsed 243,910 faces to 10,396 and damaged normals/volume | Remeshing was destructive on this carrier | No for this carrier |
| OpenMVS topology-preserving refine | Best guarded A/B reached mean IoU `0.7758404`, boundary `4.04485` px, normal p95 `34.0294` degrees | Improves photo consistency and normals, but broad terraces remain visible | Optional evaluation-only post-refine after a better carrier |
| higher triangle count/subdivision | Heavier mesh with the same steps | Sampling density cannot restore information removed by quantization | No |

## Technical conclusion

The whole idea of fast learned geometry is not disproven. The current branch is
exhausted at its representation boundary:

```text
DA3 / VGGT / sparse CUMVS evidence
  -> uniform 256 binary SDF
  -> quantized carrier
  -> smoothing/refinement cannot recover lost continuous detail
```

There is genuinely more to gain only if that middle representation changes to
a continuous, adaptive, measured carrier. Building that is a larger research
project and is now lower priority than testing whether masked measured COLMAP
can keep the known HQ surface while cutting background work.

## Priority 0 - preserve the known-good control

Use [`HQ-500K-RECOVERY.md`](../recovery/HQ-500K-RECOVERY.md) to protect and recover the
byte-exact `phoenix_stage2_HQ_500k` STL/GLB. Do not regenerate it merely to get
another copy. Freeze its held-outs and metrics as the Phoenix control.

For all new promoted runs, record:

- clean source commit;
- exact command and resolved configuration;
- input, intermediate, and export hashes;
- immutable run ID;
- held-out split and evaluation environment.

## Priority 1 - implement the minimal masked-COLMAP profile

Follow the implementation document without adding a backend:

1. split dense workspace creation from PatchMatch;
2. generate masks in native undistorted coordinates before PatchMatch/fusion;
3. activate solved-pose coverage selection after bundle adjustment;
4. create native object crops with corrected per-crop `PINHOLE` intrinsics;
5. run PatchMatch on selected crops;
6. pass aligned masks through COLMAP's `StereoFusion.mask_path`;
7. use the existing screened-Poisson/repair/export stack directly.

Keep full frames for SfM. Never upscale the object crops. Fail closed on mask
or calibration mismatches.

## Priority 2 - run one narrow Phoenix matrix

Freeze everything except selected dense-view count:

1. immutable classical HQ 500K control;
2. `masked_colmap_hq` with 48 coverage-selected views;
3. `masked_colmap_hq` with 64 coverage-selected views.

Use one strict PatchMatch/fusion preset, 12% crop padding, native crops capped
at 1600, identical Poisson/repair settings, 500K evaluation meshes, and the
same four held-outs. Do not start with a broad sweep.

## Priority 3 - evaluate geometry rather than proxy scores

Required evidence:

- matched clay renders and close-ups of broad curved surfaces, creases, thin
  parts, and negative spaces;
- held-out silhouette IoU and boundary distance;
- adjacent-face normal variation and curvature continuity;
- background fused-point fraction;
- watertightness, winding, component count, self-intersection checks, and
  volume drift;
- phase timings and peak memory;
- final relief/crease comparison against the known-good control.

Triangle count, internal quality score, and smooth shading do not establish HQ
geometry.

## Promotion and kill gates

Promote the masked path only if it has no visible terraces, retains real relief,
matches approximately the classical `0.7795` mean silhouette control without a
material boundary regression, fuses under 0.5% background, remains printable,
and runs under 45 minutes normally / 50 minutes hard.

If both 48 and 64 views fail, inspect crop calibration, mask alignment, source
coverage, and fusion support. Do not immediately add VGGT, CUMVS, another MVS
backend, or a learned completion system.

## Deferred work and revisit criteria

- **VGGT fill:** only for explicitly detected unobserved regions after the
  masked measured baseline wins; inferred geometry must retain provenance.
- **CUMVS:** only for small coverage-qualified residual repairs; locality gate
  remains mandatory.
- **OpenMVS RefineMesh:** evaluation-only because of AGPL; try only on a
  continuous measured carrier and keep the external deviation/volume guard.
- **continuous/adaptive learned carrier:** revisit if masked COLMAP misses the
  runtime target despite meeting quality, or cannot cover a repeatable surface
  class. It needs a closed carrier and a real anti-quantization design.
- **new backends:** explicitly deferred until the masked COLMAP baseline is
  measured.

## Validation state

The Stage 2 suite last passed 47 tests in the WSL project environment. The
optional `openmvs_refine` step is implemented and unit-tested, and the offline
Phoenix A/B completed. A fresh end-to-end parent run exercising the newly wired
step was interrupted before completion; do not describe that integration as a
completed fresh-video benchmark.
