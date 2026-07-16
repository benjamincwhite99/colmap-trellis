# COLMAP + TRELLIS for Printable Smartphone Scans

**Current status, 2026-07-15:** the constrained-hybrid work includes a shared
Stage 2 package, a completed classical Phoenix candidate, and a fresh-video
fast candidate using sparse COLMAP cameras, DA3, VGGT, locality-gated CUMVS,
and an authoritative uniform 256 binary SDF. The fast customer path completed
in 5:16, but the full detail-quality pass showed that the SDF carrier is the
dominant visible terrace/detail ceiling. Taubin smoothing, bounded VGGT and
CUMVS fits, direct Poisson from the open VGGT envelope, and guarded OpenMVS
RefineMesh did not restore HQ geometry. Preserve this path as a fast coarse
fallback/research branch, not the current HQ target.

The next quality-first implementation is `masked_colmap_hq`: full images for
COLMAP camera solving, native masked object crops for dense MVS, native masked
fusion, and the existing Poisson/repair path with no uniform SDF authority. No
new backend is part of the first implementation. Read
[`STAGE2-STATUS-2026-07-15.md`](docs/stage2/STAGE2-STATUS-2026-07-15.md),
[`MASKED-COLMAP-HQ-IMPLEMENTATION.md`](docs/plans/MASKED-COLMAP-HQ-IMPLEMENTATION.md),
[`HQ-500K-RECOVERY.md`](docs/recovery/HQ-500K-RECOVERY.md), and
[`STAGE2-NEXT-STEPS.md`](docs/stage2/STAGE2-NEXT-STEPS.md) before using this older strategy
memo. The full 15-30-object structured-light benchmark is still outstanding.

Research and product-direction memo, July 2026.

**Superseded status, 2026-07-14**: the "constrained hybrid" (this memo's Path C) has now
been substantially attempted — see
[`VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`](docs/plans/VGGT-RECONVIAGEN-HYBRID-PIPELINE.md)
(initial build), [`UPGRADES.md`](docs/research/UPGRADES.md) and
[`SESSION-2026-07-14-TRANSFER-UPGRADES.md`](docs/sessions/2026-07/SESSION-2026-07-14-TRANSFER-UPGRADES.md)
(detail-transfer fixes), and [`STAGE-2-UPGRADES.md`](docs/research/STAGE-2-UPGRADES.md)
(what's next, including
production-readiness gaps). The full 15-30-object structured-light benchmark
this memo calls for has not been run — everything so far is single/few-object
validation (phoenix01, img1929). Treat the strategic framework and risk list
below as still current; treat the specific proposed architecture/experiment
as partially executed, not hypothetical.

## Executive conclusion

Using a learned 3D prior is a smart response to the current pipeline's poor surface geometry. COLMAP and dense multi-view stereo reconstruct what can be supported by photometric correspondence; on weakly textured, reflective, blurred, or poorly covered regions, that often means bumps, holes, noisy topology, or no surface at all. TRELLIS can instead infer a plausible continuous surface from its training prior.

The important distinction is:

- **Smart direction:** use TRELLIS as a learned geometric regularizer and completion system.
- **Unproven assumption:** synthetic renders of a flawed photogrammetry proxy will reliably make TRELLIS reproduce the correct physical object.
- **Unsafe production choice:** allow unconstrained TRELLIS to replace all measured geometry without detecting changed or invented features.

This direction deserves a controlled benchmark. It does not yet justify replacing the production geometry path.

## Product goal

The target is a handheld smartphone-video pipeline whose primary deliverable is a printable STL. Priorities are:

1. Clean, convincing printable geometry.
2. Watertight and manifold output.
3. Smooth intended surfaces without photogrammetry noise.
4. Preservation of distinctive features and proportions.
5. Fine geometric detail where the source capture genuinely supports it.
6. Reasonable runtime.

Photorealistic textures are secondary and must not be used to judge STL geometry.

## Current pipeline reality

The current `photo3d-pipeline` geometry path is approximately:

```text
Video/photos
  -> frame scoring and selection
  -> COLMAP feature extraction and SfM
  -> COLMAP PatchMatch depth
  -> geometric stereo fusion
  -> mask-based point filtering
  -> Open3D screened Poisson meshing
  -> cleanup, hole repair, smoothing and decimation
  -> OpenMVS TextureMesh for appearance
  -> GLB and STL export
```

Important implementation facts:

- OpenMVS is currently the texture stage, not the main geometry generator.
- Video already uses sequential COLMAP matching with overlap 10; photo sets use exhaustive matching.
- The print tier uses 100 frames and 1600-pixel dense reconstruction.
- STL output is normalized to a requested size, currently 100 mm by default. Monocular SfM does not recover true metric scale without an external constraint.
- The internal 0–100 quality score is not a surface-accuracy score. Its geometry term is fused-point count, and texture quality contributes to the score.
- Frame selection uses sharpness, perceptual-hash deduplication and temporal thinning, but not solved-pose coverage optimization.
- Photo EXIF information is recorded but not currently wired into COLMAP calibration. Photo sets also do not group same-device images under shared intrinsics.

## Why COLMAP geometry is failing the product

Photogrammetry is a measurement process, not a semantic reconstruction system. It cannot infer a clean surface when correspondence is unreliable. Common causes include:

- Low or repeated texture.
- Specular and reflective appearance.
- Motion blur and video compression.
- Rolling shutter and electronic stabilization.
- Insufficient baseline or elevation coverage.
- Mask errors near silhouettes.
- Default PatchMatch and fusion thresholds.
- Poisson meshing over a sparse or uneven point cloud.

Poisson makes surfaces continuous and often watertight, but it may inflate gaps, bridge openings and convert noisy samples into smooth-looking waves. Generic smoothing removes noise and genuine detail together. Hole filling seals topology but does not understand the intended object.

## What TRELLIS adds

TRELLIS supplies a learned semantic shape prior. In uncertain regions it can prefer:

- A flat plane over a bumpy measured approximation.
- A continuous curve over disconnected fragments.
- A complete common structure over an unexplained hole.
- A recognizable object-level form over local photogrammetry noise.

For a consumer-facing printable likeness, this may be the correct trade. A slightly idealized flat manufactured panel can be more useful than a nominally measured panel covered in waves.

However, TRELLIS can improve surface quality while reducing object fidelity. It may remove an intentional dent, erase engraving, enforce symmetry, thicken thin parts, change a handmade shape, or invent an unseen backside.

## Assessment of the proxy-render proposal

Proposed path:

```text
COLMAP/OpenMVS proxy
  -> clean synthetic RGB views
  -> multiview TRELLIS
  -> repaired printable mesh
```

### Why it could work

- Synthetic renders are clean, centered and closer to object-generator training data.
- Camera spacing, focal length, backgrounds and framing can be controlled exactly.
- The views are mutually consistent.
- TRELLIS does not have to reproduce every small proxy bump; it can reinterpret the images using its learned prior.
- The result may have much better perceived untextured surface quality.

### Why it could fail

- The renders contain no new physical observations.
- Proxy textures contain baked shadows, seams, stretched regions and projection errors.
- New lighting can double-light a texture that is not true albedo.
- A repaired proxy may show fabricated backside or closed geometry as if it were observed.
- Exact synthetic camera poses are exact only relative to the flawed proxy.
- The model may confidently replace identity-specific features with category-average geometry.

The closed-loop criticism does **not** mean improvement is impossible. It means any improvement beyond the proxy is prior-based rather than newly measured. That can be acceptable for the product, but it must be evaluated as controlled inference rather than assumed recovery.

## Real photos, proxy renders, or hybrid

### A. Real masked photographs

Likely to preserve the most identity-specific information. They also contain blur, exposure changes, inconsistent illumination and crop variation. This is the best starting point if the multiview implementation genuinely incorporates poses, intrinsics and cross-view correspondence.

### B. Synthetic proxy renders

Likely to produce the cleanest conditioning distribution and strongest idealization. They are most at risk of reinforcing proxy errors and converting texture artifacts into geometry.

### C. Constrained hybrid

This is the strongest production hypothesis:

- Real images and silhouettes remain the primary evidence.
- COLMAP defines approximate proportions, pose coverage and observed 3D structure.
- TRELLIS regularizes uncertain regions and proposes completion.
- High-confidence measured regions are protected.
- Held-out real views reject major silhouette or feature changes.

Expected ranking: **constrained hybrid > real multiview > proxy RGB alone**.

## Preferred technical architecture

```text
Guided smartphone capture + scale reference
  -> extract 250-400 candidates
  -> score blur, exposure, mask and motion
  -> low-resolution SfM with sequential matching and loop closure
  -> estimate camera coverage and confidence
  -> select 45-65 high-value dense views
  -> real-image classical or learned MVS
  -> depth, normal, silhouette and confidence fusion
  -> optional point-cloud/mesh-conditioned TRELLIS completion
  -> refinement against original real photographs
  -> metric scaling, watertight repair and printability analysis
  -> STL
```

The preferred order of TRELLIS conditioning is:

1. Measured point-cloud or coarse-geometry conditioning.
2. Pose-aware real multiview conditioning.
3. Real RGB plus proxy depth, normals, silhouettes and confidence.
4. Proxy RGB renders alone.

Direct 3D conditioning is more principled than asking an RGB encoder to reverse-engineer the measured point cloud through proxy renders.

## Relevant research

- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) is a high-capacity generative asset model using O-Voxels. Its ability to represent open surfaces, non-manifold geometry and internal structures is useful for generation but does not guarantee a printable solid.
- [Points-to-3D, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Xia_Points-to-3D_Structure-Aware_3D_Generation_with_Point_Cloud_Priors_CVPR_2026_paper.html) conditions TRELLIS on point-cloud priors and attempts to preserve observed regions while completing global geometry. This is the closest reference for the recommended hybrid branch.
- [SpaceControl](https://spacecontrol3d.github.io/) conditions TRELLIS on coarse or detailed geometry and explicitly exposes a realism-versus-geometric-fidelity tradeoff.
- [CAT3D](https://cat3d.github.io/) generates pose-targeted multiview images using ray-coordinate conditioning and reconstructs from observed and generated views.
- [GenFusion](https://arxiv.org/abs/2503.21219) learns to repair artifact-prone RGB-D reconstruction renders and cyclically fuses generated content back into 3D.
- [Difix3D+](https://research.nvidia.com/labs/toronto-ai/difix3d/) enhances novel reconstruction renders and distills the results into NeRF or Gaussian representations, primarily optimizing appearance metrics.
- [Murre, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Multi-view_Reconstruction_via_SfM-guided_Monocular_Depth_Estimation_CVPR_2025_paper.pdf) uses sparse SfM points to condition metric-depth diffusion before fusion. It is a particularly relevant learned-depth alternative.
- [MVSFormer++](https://arxiv.org/abs/2401.11673) combines calibrated views, DINOv2 features and multiview cost volumes to improve geometry without regenerating the entire object.
- [2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and [Gaussian Opacity Fields](https://github.com/autonomousvision/gaussian-opacity-fields) are more surface-oriented alternatives to ordinary appearance-focused 3D Gaussian Splatting.

The broad reconstruction-render-generation loop is therefore not novel by itself. Novelty would require a new pose-aware multimodal fusion method, confidence preservation, print-specific losses or evaluation, or a demonstrably superior commercial system.

## Multiview TRELLIS implementation questions

The worker implementation must be audited before assuming COLMAP poses are helping. Required questions:

- Are multiple images merely concatenated as DINO tokens?
- Are camera poses or per-pixel rays embedded explicitly?
- Are intrinsics used, including principal-point shifts caused by crops?
- Was the checkpoint trained or fine-tuned with simultaneous multiview conditions?
- Are view identities and correspondence retained during attention?
- Does the model understand arbitrary photogrammetric views or only canonical cameras?
- Are pose perturbations used during training?
- How are real and synthetic views normalized into the object's canonical frame?

If the implementation only concatenates image features, accurate COLMAP poses may not provide meaningful geometric constraints.

## Camera geometry requirements

COLMAP stores world-to-camera poses:

```text
x_camera = R * x_world + t
camera_center = -R^T * t
```

Its camera axes are X right, Y down, Z forward. A conventional OpenGL camera uses X right, Y up, Z backward. With `F = diag(1, -1, -1)`:

```text
R_gl = F * R_colmap
t_gl = F * t_colmap
```

Every crop and resize must update intrinsics. For a crop beginning at `(u0, v0)` followed by scaling `(sx, sy)`:

```text
fx' = sx * fx
fy' = sy * fy
cx' = sx * (cx - u0)
cy' = sy * (cy - v0)
```

Padding offsets must then be added to the principal point. Independent object-bbox crops without this update break the relationship between pixels, rays and poses.

Pose QA should include more than mean reprojection error:

- Median and p95 reprojection error.
- Track length and triangulation-angle distributions.
- Camera-center coverage by azimuth and elevation.
- Largest uncovered angular gap.
- Loop-closure inlier count.
- Intrinsic parameter stability.
- Rolling-shutter or electronic-stabilization warnings.

## Runtime conclusions

For 110 images, exhaustive matching considers 5,995 pairs. Sequential overlap 10 considers roughly 1,100 local pairs plus loop candidates. Sparse matching can therefore become much faster.

The current measured bottleneck is dense PatchMatch, approximately 34 minutes per 100 frames on an L4-class worker. Changing matching alone will not transform a 40-minute job into a 10-minute job.

Estimated same-resolution totals, subject to hardware and coverage:

| Dense views | Estimated total | Risk |
|---:|---:|---|
| 70 | 26-31 minutes | Low with coverage-aware selection |
| 60 | 23-28 minutes | Likely quality/runtime sweet spot |
| 40 | 17-23 minutes | Greater completeness and thin-feature risk |

A better optimization is to keep 80-100 images for robust low-resolution SfM, then use solved poses to choose 45-65 high-value images for expensive dense geometry.

## Additional modalities

- **Real MVS depth:** strongest additional geometric evidence.
- **Real MVS normals:** useful for fine surface orientation and refinement.
- **Silhouettes and alpha:** strong constraints on external shape.
- **Visibility and confidence:** essential for deciding where generation may override measurement.
- **Proxy depth and normals:** repeat proxy errors but can be useful if a model is trained specifically to refine corrupted proxies.
- **RGB proxy renders:** useful for semantic interpretation and training-distribution alignment, but weak as metric evidence.

Appending depth or normals to a pretrained RGB encoder will not automatically help. They require modality-specific encoders or adapters, pose alignment, suitable training data and explicit losses.

## Main product risks

1. Surface quality improves while identity quietly changes.
2. Intentional dents, engraving and asymmetry are regularized away.
3. Thin parts are removed or thickened.
4. Unseen regions become confident category-average inventions.
5. Different random seeds produce meaningfully different printable geometry.
6. Watertight repair seals an incorrect model and creates false confidence.
7. A high visual-quality score hides poor untextured geometry.
8. Arbitrary output scale is mistaken for physical scale.
9. The input video lacks sufficient resolution for the desired printed feature size.
10. Commercial dependency licenses are not reviewed end-to-end. TRELLIS.2 is MIT, while its DINOv3 encoder uses Meta's custom DINOv3 license.

## Required benchmark

Use 15-30 objects with higher-accuracy structured-light or equivalent ground truth. Include:

- Flat manufactured surfaces.
- Smooth organic forms.
- Engraving and shallow relief.
- Intentional dents and asymmetry.
- Thin protrusions and openings.
- Textureless and reflective regions.
- Repeated patterns.
- Common categories well represented in generative training.
- Unusual or handmade objects.
- Deliberately poor captures.

Compare:

1. Current COLMAP/Poisson pipeline.
2. Stronger classical refinement, including OpenMVS RefineMesh.
3. Real multiview TRELLIS.
4. Proxy-render multiview TRELLIS.
5. Real/proxy hybrid TRELLIS.
6. Point-cloud-conditioned TRELLIS.
7. Murre- or MVSFormer-style learned depth.
8. RealityScan or Metashape as a commercial baseline.

Run multiple TRELLIS seeds. Evaluate without textures using:

- Symmetric Chamfer distance in millimeters.
- p50 and p95 surface error.
- F-score at print-relevant tolerances.
- Normal consistency.
- Silhouette error on held-out real photographs.
- Bounding-box, landmark and volume error.
- Thin-feature survival.
- Watertightness, manifoldness and self-intersections.
- Minimum wall thickness and component count.
- Inter-seed geometric variance.
- Slicer acceptance and physical print success.
- Runtime and peak VRAM/RAM.

Do not rely on similarity-aligned metrics alone because similarity alignment hides scale errors.

## Production decision gate

TRELLIS should become the default geometry path only if it demonstrates:

- Clear untextured surface improvement on at least 80% of the intended object distribution.
- No meaningful held-out silhouette regression.
- Preservation of important parts in at least 95% of cases.
- Acceptably low inter-seed shape variation.
- Reliable automatic rejection of bad generations.
- Watertight repair without large unexplained volume changes.
- Better printed results, not merely better textured renders.

If it improves visual quality but fails geometric fidelity, ship it as a clearly labeled **AI-enhanced printable likeness** or **creative completion** mode rather than a faithful scan mode.

## Recommended next experiment

Start with five existing captures and produce:

1. Current STL baseline.
2. Real masked multiview TRELLIS STL.
3. Proxy-render TRELLIS STL.
4. Mixed real/proxy TRELLIS STL.
5. Point-cloud- or geometry-conditioned TRELLIS STL if feasible.

Use the same orientation, scale and output triangle budget. Render every result as an untextured clay model from identical cameras. Compare silhouettes against held-out source frames, examine cross-sections through flat areas, slice every mesh, and physically print the strongest examples.

That experiment is inexpensive relative to a production integration and will answer the real question: whether TRELLIS's cleaner surfaces are achieved without unacceptable changes to the object.
