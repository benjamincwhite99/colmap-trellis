# Stage 2 upgrades - ranked by expected STL quality gain

Originally written 2026-07-14; reorganized and expanded 2026-07-15 after a
code-level review of the current COLMAP -> ReconViaGen -> detail-transfer path.

**Implementation update, 2026-07-15:** this file remains the broad roadmap,
not the current-state ledger. Stage 2 contracts, orchestration, evidence/SDF
modules, the classical candidate, and the DA3 -> CUMVS -> master-SDF fast
candidate are now implemented. Phoenix runs proved the classical candidate is
still the quality leader; the fast stack is runtime-viable but not ready for
promotion. See `STAGE2-STATUS-2026-07-15.md`, `STAGE2-RUNBOOK.md`, and
`STAGE2-NEXT-STEPS.md`. The presence of an adapter module does not mean its
binary, checkpoint, license, or geometry contribution is qualified.

**End-of-session quality decision, 2026-07-15:** the grain-source, CUMVS,
carrier-fit, continuous-base, and OpenMVS RefineMesh ablations are complete.
They show that the current fast path is exhausted at the uniform-256 binary-SDF
representation boundary: safe post-processing improves numerical smoothness
but cannot restore continuous measured relief. The immediate rank-1 build is
now the planned `masked_colmap_hq` profile: full-frame SfM/BA, native masked
object crops, COLMAP PatchMatch and native masked fusion, followed by the
existing Poisson/repair/export path without SDF authority. This uses the same
ordinary phone video and adds no backend. See
`MASKED-COLMAP-HQ-IMPLEMENTATION.md`, `HQ-500K-RECOVERY.md`, and
`STAGE2-NEXT-STEPS.md`. The longer research ranking below remains useful only
after that measured baseline is tested.

`SESSION-2026-07-14-TRANSFER-UPGRADES.md` fixed four real ways the first hybrid
experiment discarded detail it had already measured: residual scale error,
using a decimated detail source, insufficient target vertex density, and
low-pass/outlier behavior in the transfer filter. Those are validated findings.
The unqualified items in this document remain proposals until an A/B run proves
them on real captures. Implemented items retain their roadmap rationale here,
while their actual status and measurements live in the status document.

The order below is deliberately **expected final STL geometry gain**, not ease,
runtime, product readiness, or research novelty. A rejection gate can be vital
for shipping and still add zero detail to a good mesh; metric scale can be vital
for printing and still add zero geometric resolution. Those items are kept in
separate tracks instead of inflating the detail ranking.

**Hard product constraint:** the only acquisition input is one ordinary video
recorded on a consumer phone and uploaded to the local worker. Stage 2 must not
depend on a projector, turntable, markers, controlled lights, LiDAR, RAW bursts,
focus stacks, special camera apps, or a second guided capture. Optional metadata
already embedded in the uploaded video may be used, but the RGB frames must be
sufficient on their own.

No percentage in this document is a forecast. Promotion requires the benchmark
protocol near the end of the document.

## What the current code still leaves on the table

| Current behavior | Detail being left behind | Consequence |
|---|---|---|
| `NormalizeImages` resizes to 1920 px and re-encodes JPEG; print/full PatchMatch is capped at 1600 px | Source pixels above 1600 px never reach dense geometry | Small relief can be irreversibly removed before MVS; COLMAP itself recommends higher PatchMatch resolution for weak texture |
| `fusion_strict` is the default dense profile while `patchmatch_detail` is a mutually exclusive profile | The accepted strict-fusion win is not composed with the existing larger-window/more-samples/more-iterations profile | The strongest already-coded dense settings have not been tested together |
| Accepted detail-source triangles are treated equally | COLMAP consistency/support and local noise are ignored after the binary distance/normal gates | Glossy chest pitting can be transferred at the same strength as repeatable feather relief |
| Detail is a nearest-surface lookup followed by target-normal displacement | Tangential motion, sharp creases, undercuts, thin edges, and multi-point evidence are not modeled | The result is a height field over the prior, not a full evidence-constrained surface fit |
| Midpoint subdivision is uniform | Four times the triangles are spent on flat, unsupported, and unprintable-frequency regions too | File size rises much faster than useful surface resolution |
| Registration uses vertex-mean centering, one PCA axis ordering, untrimmed one-way ICP, and stochastic surface samples | Incomplete/hallucinated regions can steer alignment; near-symmetric objects can settle in a plausible wrong basin | Registration error consumes the same 0.5%-of-diagonal budget reserved for real detail |
| ReconViaGen frame selection uses camera-center farthest-point sampling only | Optical axis, visible surface coverage, projected object pixels, blur, mask quality, and redundancy are ignored | Sixteen geometrically spread cameras can still undersample the important surface |
| Silhouette is the proposed automatic gate | Silhouette sees gross outline but not front/back depth, embossed relief, or pitting | It is necessary but insufficient for seed selection or shipping |
| OpenMVS RefineMesh was described as having a tight displacement bound | The actual CLI exposes regularity, rigidity/elasticity, image scales, gradient step, and remeshing controls, but no direct maximum displacement | Geometry protection must be implemented as an external deviation/silhouette rejection gate |
| The draft proposed a separate GLOMAP dependency | Standalone GLOMAP is deprecated and its global mapper is now in COLMAP | The experiment should use the installed/current COLMAP `global_mapper`, with view-graph calibration when intrinsics are weak |

The first four rows are the largest direct STL opportunities. The remaining
rows either improve the clean base on which detail is fitted or prevent a
quality regression.

## Ranked phone-compatible detail-gain roadmap

| Rank | Upgrade | Expected STL gain | Confidence in rank | Why it is here |
|---:|---|---|---|---|
| 1 | Preserve and improve the real capture signal | Very high | High | Detail absent from the pixels or downsampled before MVS cannot be recovered later |
| 2 | Build a per-surface measurement-confidence field | Very high | High | It lets the pipeline keep repeatable relief while refusing glossy/noisy MVS geometry |
| 3 | Replace one-shot displacement with coarse-to-fine constrained surface fitting and adaptive topology | High | Medium-high | Uses all reliable measurements without treating the target as a fixed normal-only height field |
| 4 | OpenMVS RefineMesh A/B on the hybrid prior | High if photos are photometrically usable | Medium | Adds direct multi-view photo-consistency over regions the nearest-surface gate cannot cover |
| 5 | Coverage/quality-aware conditioning plus multi-seed selection | High on bad base generations; low on already-good ones | Medium-high | A better base preserves proportions and thin parts before any measured detail is added |
| 6 | Uncontrolled-video photometric refinement | Medium-high for shallow relief; conditional | Medium-low | Tries to separate lighting, material, and fine normals from the existing moving-phone sequence without capture requirements |
| 7 | Robust global registration, then bounded low-frequency local alignment | Medium-high | High for robustness, medium for visible gain | Recovers correspondence coverage without letting non-rigid warping erase the detail signal |
| 8 | SfM front-end and mapper A/B | Medium, conditional on pose/match weakness | Medium | Better cameras benefit every later stage, but current ~0.7 px BA errors suggest this is not always the first bottleneck |
| 9 | Surface-oriented Gaussian reconstruction | Potentially high, uncertain | Low | Could model view-dependent appearance instead of baking it into geometry, at high integration cost |
| 10 | New/tiled/point-conditioned generative geometry | Potentially high, uncertain | Low | Could break the fixed representation ceiling, but availability, seams, faithfulness, and licensing remain unresolved |

---

## Worker-only ceiling breakers from the same phone video

These ideas do not change the capture contract. They extract more independent
measurements, better confidence, or better allocation of compute from frames the
user already uploaded. They are ranked by likely final STL geometry gain.

| Rank | Worker-side experiment | Expected gain | Main idea |
|---:|---|---|---|
| W1 | Keyframe SfM plus auxiliary-frame densification | Very high | Solve a stable sparse keyframe graph, then register many more video frames to fixed cameras for dense evidence |
| W2 | Patch-specific native-resolution reconstruction | Very high | Give each surface patch its sharpest, largest, least-oblique source pixels instead of one global frame set |
| W3 | Temporal restoration with geometric rejection | High | Neighboring video frames contain real subpixel samples; retain only restored frequencies supported across views |
| W4 | Dense long-term tracks and rolling video constraints | High | Use temporal continuity that pairwise image matching throws away |
| W5 | View-dependent highlight and shadow suppression | High on glossy captures | Stop appearance changes from becoming pits, bumps, or false correspondences |
| W6 | Same-video reconstruction ensemble | High for robustness; medium-high for detail | Agreement between independent estimators becomes evidence and disagreement becomes uncertainty |
| W7 | Per-object neural SDF candidate | Potentially high, experimental | Optimize a continuous surface directly against the video's posed RGB observations |
| W8 | Confidence-weighted visual hull plus master SDF | Medium-high | Preserve silhouettes and fuse all observations before extracting triangles once |

### Concrete new-software A/B shortlist

This is the current tool shortlist under the one-phone-video constraint, ordered
by expected final STL benefit rather than novelty. Every learned result is a
candidate measurement; none bypasses the evidence and held-out-view gates.

| Rank | Tool / experiment | Where it fits | Expected STL value | Product status |
|---:|---|---|---|---|
| S1 | GLUEMAP with a VGGT-family backbone | Alternative sparse cameras, intrinsics, tracks, and coarse geometry in COLMAP format | High when ordinary COLMAP has weak/repetitive texture, poor overlap, or missing cameras | Best first new-stack A/B; GLUEMAP is BSD, but every selected backbone/checkpoint needs its own audit |
| S2 | PixSfM featuremetric refinement plus RoMa dense correspondences | Subpixel track/keypoint and camera refinement after the current sparse solve | High because small pose error blurs every later dense surface | Strong commercial candidate: PixSfM is Apache-2.0; RoMa code is MIT with its DINOv2 component Apache-2.0 |
| S3 | 2DGS or Geometry Field Splatting with Gaussian Surfels | Independent surface/depth candidate trained on the same posed video | High on view-dependent or glossy appearance; uncertain elsewhere | Evaluation track until code, checkpoints, Windows/WSL integration, and all licenses are cleared |
| S4 | LIMAP point-plus-line reconstruction | Adds multi-view 3D line/crease constraints beside COLMAP points | High for manufactured objects and sharp edges; low for organic shapes | BSD-3-Clause toolbox; use only where persistent lines actually exist |
| S5 | Rolling-shutter bundle adjustment inspired by USB-NeRF | Row-time camera model for fast handheld motion | Medium-high on skewed video, zero on clean footage | Research implementation/pattern, not a drop-in production dependency |
| S6 | FFmpeg codec side-data analytics | Free block motion, frame type, timestamp, and compression diagnostics before frame selection | Medium as a quality/confidence gate, not direct geometry | Practical and cheap; codec motion vectors are encoder decisions and must never be treated as calibrated optical flow |

**S1 - GLUEMAP/VGGT is the strongest new tool lead.** GLUEMAP combines local
feed-forward reconstructions with global averaging, bundle adjustment, and track
snapping, supports sequential video pairing, and writes a COLMAP reconstruction:
<https://github.com/colmap/gluemap>. Run its cameras and coarse depth beside the
current COLMAP result, then either select the winner by held-out geometry metrics
or use disagreement as uncertainty. Do not average camera poses blindly.

Use the commercial-cleared VGGT checkpoint for a potential product path; its
repository can export COLMAP files and now distinguishes the commercial checkpoint
from the original non-commercial one: <https://github.com/facebookresearch/vggt>.
VGGT-Omega is a newer, video-capable 2026 comparison with lower long-sequence
memory growth, but its custom license/checkpoint terms require explicit review:
<https://github.com/facebookresearch/vggt-omega>.

**S2 - featuremetric micro-bundle adjustment is less flashy but may yield cleaner
STLs.** PixSfM jointly adjusts matched 2D keypoints, 3D points, and camera poses
against dense deep features and can refine an existing COLMAP model:
<https://github.com/cvg/pixel-perfect-sfm>. Feed it high-certainty RoMa matches
only where ALIKED/LightGlue is sparse; RoMa returns pixel-dense warps and certainty:
<https://github.com/Parskatt/RoMa>. This experiment should be judged by downstream
dense-depth repeatability, not sparse reprojection alone.

**S3 - use an appearance model as a specularity firewall.** 2D Gaussian Splatting
has an explicit bounded mesh extraction path, while Geometry Field Splatting uses
Gaussian surfels and a view-dependent radiance representation aimed at opaque and
specular surfaces: <https://github.com/hbb1/2d-gaussian-splatting> and
<https://github.com/RaymondJiangkw/GFSGS>. The creative use is not to ship their
mesh directly. Render their depth/normal/support into the COLMAP cameras, compare
against PatchMatch, and let agreement raise confidence while disagreement blocks
false glossy detail.

**S4 - preserve edges as geometry primitives, not dense-mesh accidents.** LIMAP
can initialize from COLMAP and build RGB-only multi-view 3D line maps using line
detectors/matchers such as DeepLSD, GlueStick, and RoMa:
<https://github.com/cvg/limap>. Add soft line-to-surface and crease-direction
constraints during adaptive fitting. This is potentially a large win for shoes,
tools, furniture, figurine bases, lettering, and machined parts, but should switch
off automatically for feathers, fur, and rounded organic surfaces.

**S5 - correct the camera model before sharpening the object.** USB-NeRF is useful
as a reference implementation for jointly estimating within-frame camera motion
under rolling shutter: <https://github.com/WU-CVGL/USB-NeRF>. A production experiment
would port the row-time pose model into local bundle adjustment rather than adopt
its full NeRF stack. Promote it only when held-out reprojection and the final STL
improve; otherwise ordinary global-shutter BA remains the result.

**S6 - mine the compressed bitstream.** FFmpeg can export codec motion vectors as
frame side data: <https://ffmpeg.org/ffmpeg-codecs.html>. Use macroblock motion,
prediction direction, I/P/B frame type, and local residual/compression structure
to flag frames or object patches likely to be smeared or heavily predicted. This
is effectively free because the worker already decodes the video. It is a frame-
quality prior only; codec vectors optimize compression, not physical camera motion.

### Three algorithmic ideas without a ready-made package

1. **Two-baseline video graph.** Build a micro-baseline graph from adjacent frames
   for denoising/subpixel fusion and a macro-baseline graph from separated views
   for triangulation. Never force one pair-selection policy to do both jobs.
2. **Palindrome reconstruction.** Run every stateful video model forward and
   backward, plus two interleaved temporal splits. Order-dependent geometry or a
   feature that disappears in one split becomes uncertainty, not STL detail.
3. **Spatial-frequency escrow.** Store low-, mid-, and high-frequency surface
   updates separately with their supporting frames and methods. ReconViaGen may
   supply unsupported low-frequency topology, MVS supplies measured mid-frequency
   form, and only repeatable multi-view evidence may enter the printable high-
   frequency band. Repair/decimation cannot silently transfer authority between
   bands.

### W1. Keyframes for poses, far more frames for geometry

Do not make one frame cap serve two unrelated jobs. A compact, non-redundant set
is good for SfM and ReconViaGen conditioning, but dense detail benefits from many
nearby observations. Use the current selected frames to solve the camera graph,
then register additional sharp frames to that fixed model with local matching and
pose refinement. Those auxiliary frames do not need to participate in global BA
or generation; they can contribute depth, consistency checks, and texture only.

This is the most important creative shift: treat video as a dense temporal sensor,
not as a bag of still photos from which the worker keeps only 100 images.

### W2. Reconstruct surface patches from their best native pixels

After a coarse mesh exists, project it into every registered frame and build a
per-patch view table containing projected pixels per millimetre, focus/sharpness,
incidence angle, occlusion, compression damage, mask confidence, and temporal
redundancy. Select a different source set for every patch.

For a high-value patch, crop the original decoded frames around its projection,
adjust intrinsics exactly, and run a local high-resolution depth/reconstruction
job in the already-solved coordinate system. Fuse the result back through camera
geometry, not ICP. This cannot create pixels that were never captured, but it
avoids shrinking the entire object merely to fit one global MVS job.

### W3. Video super-resolution only as a measured-data preconditioner

Consecutive frames provide genuine shifted samples. Evaluate a non-generative or
conservatively configured video restoration pass before MVS, with the original
frames retained as the control. BasicVSR++ and BasicSR provide useful research
baselines: <https://github.com/open-mmlab/mmagic/blob/main/configs/basicvsr_pp/README.md>
and <https://github.com/XPixelGroup/BasicSR>.

The geometry path must reject any restored frequency that fails reprojection and
independent-view consistency. The worker should emit per-pixel restoration
variance, and fall back to the original wherever motion, occlusion, compression,
rolling shutter, or highlights make fusion unstable. The purpose is denoising,
deblocking, and recovery of physically sampled subpixel detail—not plausible
texture invention.

### W4. Use the continuity unique to video

Add dense, long-lived point tracks across the uploaded sequence and use them as
another camera/visibility constraint. CoTracker is a useful evaluation baseline
for tracking arbitrary points through video, while VGGSfM is a relevant learned
SfM comparison: <https://github.com/facebookresearch/co-tracker> and
<https://github.com/facebookresearch/vggsfm>. Verify model/code licensing before
shipping either dependency.

Long tracks can detect frame-local pose failures, stabilize weakly textured
regions, measure how long an alleged surface feature persists, and expose cuts,
dropped frames, or autofocus/focal-length changes. Also parse any normal video
metadata that happens to survive upload, but never require it. Add an experimental
rolling-shutter correction only when it improves held-out reprojection error.

### W5. Treat view-dependent appearance as negative geometry evidence

For each candidate surface point, compare its color/intensity across registered
views after exposure normalization. A mark that moves with the camera is likely a
highlight or shadow, not a surface feature. Build diffuse-likelihood, saturation,
and temporal-stability channels and use them to downweight PatchMatch support and
detail transfer. A robust temporal/view median can also provide a cleaner matching
image while original pixels remain the photometric control.

This directly targets the current glossy-chest failure mode: false MVS pitting
should become low-confidence before it ever reaches the STL.

### W6. Make independent algorithms cross-examine the same video

Run at least two genuinely different dense estimators against the same calibrated
cameras—for example COLMAP PatchMatch and an ACMM-style CUMVS experiment. CUMVS
can emit depth, normals, costs, and point outputs useful for confidence fusion:
<https://github.com/fixstars/cuda-multi-view-stereo>.

Also create disjoint temporal reconstructions, such as alternating frames or
separate orbit arcs, from the one upload. Geometry repeated across those splits is
strong evidence; geometry present in only one estimator or temporal split is not.
Fuse depth rays or signed-distance observations before meshing rather than voting
on finished triangle meshes.

### W7. Train a continuous surface on each uploaded object

Evaluate a posed-video neural SDF as an additional candidate, not as an automatic
replacement for measured MVS. Neuralangelo is especially relevant because it
optimizes from RGB video with known camera poses and extracts a high-resolution
surface: <https://github.com/NVlabs/neuralangelo>. Its repository terms and GPU
requirements make it an evaluation/licensing track, not a default production
dependency. SDFStudio is another useful experimental framework:
<https://github.com/autonomousvision/sdfstudio>.

The neural result earns influence only where it beats the hybrid baseline on
held-out reprojection, silhouettes, independent temporal splits, and physical
benchmark scans. It must not be allowed to turn texture into relief merely because
that lowers training loss.

### W8. Keep one evidence-aware implicit master surface

Build a soft visual hull from the best existing masks and maintain the fused object
as a narrow-band signed-distance field with separate channels for observation
weight, estimator/split variance, source method, frequency band, and prior-only
status. OpenVDB is a suitable Apache-2.0 substrate:
<https://github.com/AcademySoftwareFoundation/openvdb>.

Perform confidence fusion, silhouette bounds, hole closure, and topology repair in
that representation. Extract a feature-aware adaptive mesh once at the end, and
keep the archival SDF/confidence volume even though STL remains the user output.

### Maximum-quality product stack to test

```text
one ordinary phone video
  -> lossless frame decode + blur/compression/focal-change audit
  -> compact keyframe SfM and bundle adjustment
  -> register sharp auxiliary frames to the fixed camera model
  -> patch-specific native-resolution views + conservative temporal restoration
  -> COLMAP dense + independent estimator/temporal-split candidates
  -> dense-track, reprojection, mask, and view-dependence confidence
  -> optional per-object neural SDF candidate
  -> ReconViaGen only for unsupported topology/regions
  -> confidence-weighted master SDF + constrained adaptive extraction
  -> truthful, validated STL
```

The key principle is evidence accounting: every part of the final surface should
say which pixels, frames, views, and estimators support it. More compute is useful
only when it extracts independent support from the same video rather than making a
single uncertain prediction look sharper.

---

## 1. Preserve and improve the real capture signal

This is the largest likely gain because the current geometry path discards
resolution before PatchMatch. `selected_frames/originals/` already exists and
the texture path already demonstrates how to rescale solved intrinsics back to
the originals. Dense geometry should get an equivalent opt-in workspace.

### 1A. Native-resolution dense A/B

1. Reuse `_fullres_texture_workspace()`'s camera-rescaling checks to create a
   full-resolution dense workspace from `selected_frames/originals/`.
2. Avoid another lossy JPEG encode. Preserve the original selected image when
   its format is supported; otherwise use a lossless intermediate.
3. Test 1600 (current), 2400, 3200, and native resolution on the same solved
   cameras. Change only `PatchMatchStereo.max_image_size` first.
4. Compose the existing `patchmatch_detail` parameters with `fusion_strict`
   instead of forcing the two profiles to compete:
   larger patch window/more samples/more iterations in PatchMatch, followed by
   the already-accepted strict reprojection/depth/normal fusion limits.
5. Record object pixels per millimeter after final scale, fused point spacing,
   runtime, memory, clay renders, and measured-reference error. Stop increasing
   resolution once the result plateaus or noise rises.

COLMAP's current FAQ explicitly says high input resolution and a larger window
can help weakly textured dense reconstruction. That supports the experiment,
not a presumption that native resolution will always win:
<https://colmap.github.io/faq.html#improving-dense-reconstruction-results-for-weakly-textured-surfaces>.

### 1B. Worker handling of imperfect phone video

The worker must assume that focus, exposure, motion blur, zoom, compression, and
lighting are not controlled. Treat those as measurable input conditions, not as
equipment or expertise the product requires from the user:

- Score sharpness and compression inside the object mask, per frame and per
  projected surface patch; reject only locally bad evidence.
- Detect autofocus/focus breathing, digital zoom, lens switching, exposure jumps,
  and likely rolling-shutter distortion. Split calibration segments when needed
  rather than asking one camera model to absorb the change.
- Preserve the full decoded frames and their timestamps. Do not re-encode the
  geometry path before evaluating native-resolution dense reconstruction.
- Estimate camera motion, object pixel coverage, elevation, incidence angle, and
  visibility. Use every usable part of the one video, including close or high/low
  views if the user happened to capture them, without requiring a prescribed pass.
- Model moving highlights and shadows as low-confidence appearance, as described
  in W5, instead of turning them into geometric detail.

The UI may offer simple filming tips, but Stage 2 promotion tests must use ordinary
handheld phone videos and cannot assume that the tips were followed.

### Promotion gate

Promote a higher-resolution/capture profile only if it improves reference
surface error or physical print inspection on both a detailed matte object and
a glossy object. More triangles or roughness alone are not detail.

---

## 2. Per-surface measurement confidence

The transfer currently asks, "is the nearest source point close and similarly
oriented?" It does not ask, "how many cameras independently support this source
surface, and do they agree?" That missing question is the cleanest response to
the phoenix result: the transfer correctly reproduced pitting that was already
in the measured mesh.

### Confidence signals already available

- COLMAP geometric consistency graphs: per depth pixel, the list/count of source
  images that agree with it.
- Per-view depth and normal maps in the dense workspace.
- Camera visibility, incidence angle, projected pixel footprint, and distance.
- Sparse-track reprojection error and track length as pose/region context.
- Local depth/normal dispersion across agreeing views.
- Local source roughness versus repeatability: high curvature supported in many
  views is detail; high curvature seen by one or two views is probably noise.
- Mask distance-to-boundary, so silhouette uncertainty is down-weighted rather
  than treated as ordinary interior surface.

COLMAP documents the dense consistency graph as the set of source images that
support each pixel, so this is recoverable evidence rather than a guessed neural
confidence score:
<https://colmap.github.io/format.html#consistency-graphs>.

### Build plan

1. Parse geometric consistency graphs and the corresponding depth/normal maps.
2. Back-project supported pixels into the COLMAP frame and aggregate them into a
   voxel or nearest-surface confidence field. Keep support count and dispersion
   separately; do not collapse everything into one opaque score too early.
3. Transfer confidence to `object_highpoly.ply` and export a colored debug PLY.
   A human should be able to see whether the phoenix chest is low-confidence and
   the feather ridges are high-confidence before the score moves any vertex.
4. Replace binary full-strength transfer with a continuous robust weight. Keep
   hard rejection for far-side normals and impossible distance, then scale the
   data term by multi-view support.
5. Make smoothing confidence-aware: suppress unsupported isolated roughness,
   preserve supported edges, and avoid spreading accepted offsets into rejected
   vertices.
6. Persist coverage histograms and the fraction of final surface that is
   measured-high-confidence, measured-low-confidence, or prior-only.

### Why this outranks "accept more correspondences"

Coverage is not quality. The current 0.5% cap and normal gate can be relaxed only
after trustworthy source regions are distinguished from noisy ones. Otherwise a
higher accepted fraction can simply reproduce more MVS failure.

---

## 3. Coarse-to-fine constrained fitting and adaptive topology

Uniform subdivision followed by a nearest-point normal displacement is a useful
prototype, but it has three hard ceilings:

1. one nearest triangle represents all source evidence;
2. motion is only along the target's pre-fit normal; and
3. all parts of the mesh receive the same triangle density.

The next version should optimize the clean ReconViaGen surface against reliable
measurements while explicitly preserving its useful low-frequency prior.

### Proposed objective

At each scale, solve for target vertex updates using:

- a robust, confidence-weighted point-to-plane data term from the measured
  surface/depth samples;
- a silhouette term only near real boundaries;
- an ARAP or differential-coordinate term that preserves the base mesh locally;
- a Laplacian-change term that prevents unsupported waviness;
- per-scale displacement limits relative to bbox diagonal and final print size;
- optional feature-line constraints for stable, repeatedly observed creases.

Use a robust loss so one bad MVS patch cannot drag a neighborhood. Start with a
coarse mesh for proportion correction, then add smaller supported residuals at
finer scales. Keep the low-, mid-, and high-frequency displacement layers
separate in debug exports so registration error cannot silently become "detail."

### Adaptive topology

- Subdivide/remesh where projected source sampling, reliable curvature, or
  silhouette complexity requires it.
- Keep large triangles on flat prior-only regions.
- Tie the finest edge length to both measured point spacing and intended printer
  capability. Geometry substantially below the nozzle/resin/pixel support is
  file size, not usable STL quality.
- Re-evaluate confidence after remeshing; do not interpolate a binary acceptance
  mask and call it new evidence.

### Feature edges and thin parts

Near a crease, target-normal displacement is ill-conditioned and can round or
pinch the edge. Use bidirectional/symmetric correspondences and allow a bounded
3D update where both sides of an edge are independently supported. Preserve the
existing far-side normal rejection for thin sheets.

### Promotion gate

Compare at the **same final triangle budget**. An adaptive method only wins if it
places error where the printer/viewer can see it better than uniform subdivision.

---

## 4. OpenMVS RefineMesh round-trip

RefineMesh remains the best ready-made classical experiment: it optimizes a mesh
against the real images and solved cameras instead of only re-sampling the
already-meshed COLMAP surface. It can therefore affect prior-only regions where
the current nearest-surface transfer correctly refuses a correspondence.

### Correct integration path

1. Use `_register()`'s full similarity transform to put the hybrid mesh back in
   the COLMAP frame.
2. Reuse the proven slim `InterfaceCOLMAP` workspace pattern already used by
   `GenerateTextures`; create an `.mvs` scene containing cameras and image paths.
3. Invoke `RefineMesh <scene.mvs> --mesh-file <hybrid_colmap.ply> ...` and write a
   separate result. Do not overwrite the only copy of the input.
4. A/B image resolution level, number of image scales, regularity weight,
   rigidity/elasticity ratio, gradient step, max views, edge sizing, and maximum
   projected face area. These are real RefineMesh controls documented in the
   upstream CLI source:
   <https://github.com/cdcseacave/openMVS/blob/develop/apps/RefineMesh/RefineMesh.cpp>.
5. Transform the accepted result back into the ReconViaGen/output frame.

### Geometry protection must be external

RefineMesh does **not** expose a direct maximum vertex displacement. Protect the
prior with post-run checks:

- robust Hausdorff/point-to-surface deviation from the input at multiple scales;
- held-out silhouette and depth regression;
- volume, thin-feature, self-intersection, and watertightness checks;
- automatic rejection when unsupported regions move beyond the allowed band.

Start with strong regularization and a matte object. The phoenix's specular
chest is deliberately a hard second test because photometric optimization can
chase the same view-dependent highlights that corrupted PatchMatch.

### License correction

OpenMVS is AGPL-3.0, not "no license risk." It is already used as an isolated CLI
for texturing in the production design, but expanding it into geometry increases
the importance of the existing commercial/legal decision. The upstream source
contains the AGPL notice, and `photo-video-to-3d-pipeline-design.md` already
documents the isolation/replacement options.

---

## 5. Coverage/quality-aware conditioning and multi-seed selection

The 2026-07-14 camera-center FPS change is a real improvement over temporal
linspace, but camera position alone is not surface coverage.

### Better 16-frame selection

Score each candidate using the solved cameras and a proxy/base mesh:

- newly visible surface area;
- projected object pixels / expected millimeters per pixel;
- viewing angle and occlusion;
- blur/contrast-normalized sharpness;
- mask confidence and distance from silhouette errors;
- redundancy with already selected frames;
- top/bottom/underside coverage, not only azimuth.

Greedily maximize new reliable surface coverage. Reserve 2-4 strong cameras as
true held-out views before selection; never choose held-out frames after seeing
the generated mesh.

### Multi-seed selection

Generate a small fixed seed set and rank it using the composite quality gate
below, not ICP residual alone. Silhouette should reject gross shape errors;
confidence-weighted depth/normal residual should choose the candidate that best
fits visible interior geometry. Keep seed count fixed during an A/B so GPU spend
does not become a hidden quality variable.

This can produce a large gain when seed variance is the failure mode, but it
cannot break the representation's intrinsic detail ceiling. That is why it sits
below measured-surface fitting.

---

## 6. Uncontrolled-video photometric refinement

Ordinary phone video still contains shading changes, but neither the light nor
the exposure is known. Treat this as an inverse-rendering experiment on the
already-solved cameras: jointly estimate per-frame exposure/illumination, a
slowly varying material/albedo field, and only the high-frequency normal residual
over a trusted coarse surface.

The useful signal is variation that is explainable across many frames after
camera motion and exposure are accounted for. Integrate a normal residual only
where it is repeatable across disjoint temporal splits and agrees with silhouette,
MVS depth, and the confidence field from item 2. This keeps the method compatible
with arbitrary uploaded video and makes it a candidate measurement rather than a
capture mode.

Specularities, cast shadows, auto exposure, spatially varying material, baked
texture, and moving environmental light can all masquerade as relief. If the
model cannot separate them, the correct result is zero added detail. Never treat
a single-view shading cue as printable truth.

---

## 7. Robust global registration, then bounded local alignment

The current similarity ladder fixed a real 4% scale error, but implementation
details still leave avoidable failure modes:

- `_normalize_params()` centers on the raw vertex mean even though later PCA/ICP
  correctly use area-uniform samples; this can retain tessellation-density bias.
- Surface sampling is not explicitly seeded for reproducibility.
- PCA tries sign flips but not axis permutations/multiple general hypotheses;
  near-symmetric shapes can have unstable eigenvalue ordering.
- ICP is one-way and untrimmed, with no robust loss or measurement confidence.

### Global upgrade

Use area centroids, deterministic samples, multiple proper-rotation hypotheses,
symmetric distance, trimmed/robust ICP, and confidence weighting. Score the
result on high-confidence overlapping regions rather than the entire incomplete
COLMAP surface versus the entire generative completion.

### Local upgrade - correction to the original proposal

Do not freely non-rigidly warp the measured source to the target and then call
the remaining residual "detail." A flexible warp can explain away real
low-frequency shape disagreement and contaminate the high-frequency signal.

Instead:

1. estimate a smooth, bounded low-frequency deformation field on mutually
   visible, high-confidence regions;
2. regularize with ARAP/embedded-graph stiffness and landmark/silhouette terms;
3. freeze that field;
4. extract and fit finer measured residuals separately using item 3;
5. report how much motion came from global similarity, local low-frequency
   alignment, and actual detail.

CPD is acceptable for a quick diagnostic, but a mesh-aware deformation graph is
the safer production direction. In either case, correspondence acceptance alone
is not a success metric; a bad warp can make acceptance approach 100%.

---

## 8. SfM front end and mapper A/B

Pose error feeds dense MVS, RefineMesh, held-out rendering, and registration.
However, the two pinned product captures currently report mean bundle-adjustment
reprojection errors around 0.7 px, so a new front end should be promoted only
when it improves real geometry, not because it is newer.

### Highest-upside learned/global comparison

Run GLUEMAP as a parallel sparse reconstruction on the same selected video frames,
configured with sequential pairing and a commercially eligible VGGT backbone where
possible. It is unusually compatible with this repo because it writes COLMAP format;
the current dense and hybrid stages can consume the alternative camera model without
being redesigned. Compare three branches: current COLMAP, GLUEMAP cameras followed by
the same dense stack, and a conservative hybrid that uses GLUEMAP only to initialize or
recover cameras that COLMAP failed to register. Keep GLUEMAP third-party/checkpoint
licensing separate from its own BSD license.

If both methods register the video well, try PixSfM on the current winning camera graph
before replacing the graph. Subpixel featuremetric refinement is more likely to improve
fine STL detail than swapping an already-correct pose estimator for a newer one.

### Lowest-risk order

1. A/B native COLMAP ALIKED + LightGlue if the installed COLMAP build has ONNX
   support. Current COLMAP supports both SIFT/ALIKED extraction and brute-force/
   LightGlue matching, so hloc is no longer required for the first learned-
   feature experiment:
   <https://colmap.github.io/faq.html#choosing-between-sift-and-aliked-features>.
2. A/B COLMAP's documented DSP-SIFT/affine-shape/guided-matching settings as the
   no-new-model baseline:
   <https://colmap.github.io/faq.html#increase-number-of-matches-sparse-3d-points>.
3. Evaluate DISK or hloc orchestration only if the native COLMAP learned path is
   insufficient or the installed build lacks ONNX. The official LightGlue
   project supports DISK and ALIKED and notes their license status:
   <https://github.com/cvg/LightGlue>.
4. Keep incremental `mapper` as the robust baseline. Test the current COLMAP
   `global_mapper` only with reliable intrinsics or `view_graph_calibrator` as
   COLMAP recommends:
   <https://colmap.github.io/cli.html>.

The standalone `colmap/glomap` repository is deprecated and migrated into
COLMAP; do not add it as a separate dependency:
<https://github.com/colmap/glomap>.

Measure registered-camera coverage, track length, held-out reprojection, dense
depth repeatability, and final reference-surface error. Sparse-point count by
itself is not an STL-quality metric.

---

## 9. Surface-oriented Gaussian reconstruction

2DGS, Geometry Field Splatting, Gaussian Opacity Fields, PGSR, RaDe-GS, and related methods remain a
plausible software response to view-dependent appearance in ordinary video. A
view-dependent appearance model can absorb specular variation instead of forcing
it into a single Lambertian surface estimate.

The first A/B should be 2DGS versus Geometry Field Splatting because both publish
surface-oriented representations and bounded mesh/depth extraction paths. Use their
rendered depth and normals as a second witness inside the confidence SDF, not as a
direct replacement for the final evidence-gated mesh.

This remains below the classical upgrades because it introduces a per-capture
training loop, surface extraction, new topology/print repair, a large evaluation
surface, and project-specific license review. Ordinary appearance-focused 3DGS
is not enough; the candidate must have a defensible surface extraction path and
must beat the same STL benchmark, not just render better.

---

## 10. New, tiled, or point-conditioned generative geometry

Three research directions from `UPGRADES.md` remain valid but unproven:

- a point-cloud/mesh-conditioned checkpoint that preserves measured geometry
  during generation rather than fitting it afterward;
- tiled regional reconstruction to spend a fixed voxel/token budget on smaller
  parts, followed by confidence-aware stitching into the base mesh;
- a higher-capacity multiview checkpoint such as a future commercially cleared
  TRELLIS/Hi3DGen/Hunyuan-class release.

Tiling can increase local representational resolution but creates seam, scale,
and cross-region consistency problems. New checkpoints can look sharper while
being less faithful. Validate license first, then exact multiview/geometry
conditioning behavior, then STL quality.

`Stable-X/vggt-object-v0-1` remains unresolved for commercial use. Do not stack
a second unresolved model dependency on top of it.

---

## Quality-safety track - necessary, but not detail gain

### Composite held-out rejection and seed-selection gate

Silhouette IoU should be one term, not the whole gate:

1. **Silhouette IoU and boundary distance** on held-out solved cameras: gross
   outline, missing appendages, and seed failures.
2. **Depth residual**: render the candidate z-buffer and compare it with reliable
   held-out COLMAP depth in confidence-supported pixels.
3. **Normal agreement**: compare rendered normals with reliable dense normals;
   this is more sensitive to relief than silhouette.
4. **Measured-support fidelity**: confidence-weighted point-to-surface residual
   over regions the real capture supports.
5. **Prior-only movement**: reject large unexplained changes in regions with no
   evidence.
6. **Print integrity**: watertightness, winding, components, self-intersections,
   minimum wall/feature size, support-plane sanity, and a successful slicer pass.
7. **Repair delta**: measure surface/volume change introduced by sealing; a
   watertight result is not automatically a correct one.

Choose thresholds from the benchmark distribution. Do not pre-commit to a
silhouette IoU number based on two objects.

### Metric scale

Absolute millimetres are not observable from unconstrained monocular RGB video
alone. Keep reconstruction and detail recovery scale-invariant, then optionally
let the user enter one known object dimension in the product after reconstruction.
If no dimension is supplied, export a normalized STL and report that physical
scale is unknown rather than inventing it. Record the scale source and uncertainty
before any printer-aware minimum-feature decision.

### Licensing

Track licenses independently for OpenMVS (AGPL), every learned feature/matcher,
surface-Gaussian implementation, and every model checkpoint/weight. "Already
installed" does not mean "cleared for shipping."

---

## Validation protocol and actual build order

The ranking above is expected visible gain. The safest build order is slightly
different because later experiments need trustworthy measurement and rejection:

1. Implement the composite held-out metrics in record-only mode.
2. Run the native-resolution + composed PatchMatch/fusion A/B.
3. Build and visualize the per-surface confidence field.
4. Upgrade transfer to confidence-weighted fitting, then adaptive topology.
5. A/B RefineMesh against that stronger baseline.
6. Upgrade conditioning/seed selection and robust/local registration.
7. Attempt uncontrolled-video photometric refinement, with a mandatory no-change
   result when illumination/material separation is unreliable.
8. Run SfM-front-end experiments only on captures whose pose/match telemetry
   indicates a real bottleneck.
9. Consider Gaussian or new generative architectures only after the classical
   evidence path plateaus.

Every promoted change must:

- run on phoenix01, img1929/sneaker, and at least one third object with different
  material/scale;
- include a matte detailed object and a glossy failure case;
- compare at the same final orientation, millimeter scale, and triangle budget;
- render untextured smooth-shaded clay from identical cameras;
- report held-out silhouette, depth, normal, and measured-support metrics;
- report watertightness, self-intersections, thin features, and repair delta;
- compare against structured-light/turntable ground truth where available;
- physically print the strongest candidates before declaring an STL win;
- stay outside the measured run-to-run variance envelope in the improving
  direction.

Triangle count, accepted-correspondence fraction, fused-point count, and a nice
textured render are diagnostics. None is sufficient evidence of STL quality.

## Explicitly not recommended

- **Any Stage 2 dependency on capture hardware or a second pass**: projectors,
  turntables, markers, controlled lighting, depth sensors, special camera modes,
  and guided recapture violate the one-phone-video product contract. They may be
  used only to create offline benchmark ground truth, never as customer input.
- **NKSR**: promising on noisy point clouds, but the known implementation/model
  licensing is not appropriate for the intended commercial path.
- **Single-frame or ungated generative super-resolution before SfM/MVS**:
  hallucinated edges can corrupt matching. Use real original-resolution frames
  first; W3 is allowed only because it uses adjacent video samples and rejects
  frequencies that fail geometric consistency.
- **Another monocular-depth residual model without clearing the existing bar**:
  `DETAIL-RECOVERY-EXPERIMENT.md` and
  `DEPTH-PRO-BENCHMARK-2026-07-03.md` already closed the naive version of this
  experiment. Reopen only for a genuinely multi-view/normal-aware method that
  passes the documented promotion criteria.
- **More uniform subdivision by itself**: it increases representational capacity,
  not evidence. Pair topology growth with reliable measured signal and a fixed
  final triangle-budget comparison.
