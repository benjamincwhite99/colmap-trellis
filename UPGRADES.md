# Upgrades — genuinely new detail-recovery directions, and how to build them

Written 2026-07-11, follow-up to `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`. That doc's
own future-upgrades list (print-tier re-run, watertight repair, wider correspondence
cap) is *more of the same levers, tuned harder*. This doc is the opposite: ideas that
attack the detail ceiling from a different mechanism entirely. Four proposed, one of
which turned out to already be tried and rejected — corrected below rather than
re-proposed, since re-running a documented dead end would waste real GPU time.

**Status, 2026-07-14**: none of items 1-3 below (point-cloud conditioning,
shape-from-shading, tiling) have been attempted — still fully open, still
valid as written. Separately, `SESSION-2026-07-14-TRANSFER-UPGRADES.md` fixed
several real bugs in the *existing* detail-transfer mechanism (registration
scale, source/target decoupling, filtering) — a third category this doc's
original framing didn't anticipate ("more of the same levers, fixed rather
than tuned harder"). `STAGE-2-UPGRADES.md` covers what's next after that fix,
including one idea adjacent to but distinct from this doc's shape-from-shading
proposal (non-rigid alignment). Read all three docs together before picking a
next direction, so effort isn't spent re-deriving something another doc
already covers.

---

## 0. Correction before anything else: monocular depth-residual recovery is a closed question, not an open one

The obvious "use a higher-res depth model" idea was already built and tested twice in
this repo, independent of everything done this session:

- `DETAIL-RECOVERY-EXPERIMENT.md` — DA-V2-Small's per-view depth residual, fit to the
  trusted mesh and fused across views with the same conservative-voting discipline
  `_carve_fringe_faces` uses for masking. **Verdict: "carries no recoverable detail."**
- `DEPTH-PRO-BENCHMARK-2026-07-03.md` — same rig, Apple's Depth Pro instead (a
  materially stronger, higher-resolution monocular model). **Same verdict**: residual
  agreement did not improve with more views (10→50→100); consistent with correlated
  model bias/edge artifacts, not a real physical signal. Explicit go/no-go
  **Promotion Bar** is documented there for any future model — vote-reject rate below
  ~40%, agreement improving with view count, offsets not clustering at the cap, holds
  on both a detailed and a smooth object.

**Implication**: don't re-run this experiment with Depth Pro again — it already
failed the bar, twice, with two different models. The full harness
(`experiments/detail-recovery/`) is real, working, and ready to point at a
*genuinely different* model if one appears later — that's the asset to keep, not the
approach to repeat. This also means idea targeting "just get a higher-res depth map"
is a dead end *specifically for monocular-depth-residual displacement*. The three
ideas below are mechanistically different from that approach, not variations on it.

---

## 1. Point-cloud-conditioned generation (attack the ceiling at its source)

**Why this is different, not more tuning**: everything tried this session pulls
detail toward ReconViaGen's mesh *after* generation. This instead changes what the
generative model is conditioned on *during* generation. `colmap-trellis/README.md`
(the original research memo) explicitly ranked this above what ReconViaGen actually
does:

> 1. Measured point-cloud or coarse-geometry conditioning.
> 2. Pose-aware real multiview conditioning. ← what ReconViaGen does

If the SS (sparse structure) stage's voxel occupancy is initialized/conditioned from
a real point cloud (COLMAP's `dense/fused.ply`) instead of purely from VGGT's image
features, the ceiling we hit (SS/SLAT resolution fixed regardless of correspondence
pressure) might not apply the same way — the model wouldn't be reconstructing shape
from image features at all for the coarse structure, it'd start from real geometry.

**How to implement:**

1. Check whether `GAP-LAB-CUHK-SZ/ReconViaGen`'s own `trellis/pipelines/
   trellis_image_to_3d.py` exposes a point-cloud-conditioning entry point directly —
   `sample_sparse_structure()`'s signature and the `coords`/`input_points` handling
   already seen in `run_refine()` are the places to check first; the refinement path
   already *partially* does this (its `input_points` come from VGGT's `point_head`,
   quantized to a 64³ grid — see the `ss_refine="deltav"` code path already exercised
   this session). The open question is whether that same mechanism can be given
   COLMAP's much denser, much more accurate point cloud instead of VGGT's own sparse
   points, and whether it can drive initial SS *sampling* (not just post-hoc
   refinement of an already-sampled structure).
2. If not directly exposed, check the cited reference implementation
   (Points-to-3D, CVPR 2026 — cited in `colmap-trellis/README.md`) for whether its
   checkpoint/code is public. This may require a different checkpoint entirely, not
   just a different call into the existing one.
3. If a usable entry point exists: quantize `dense/fused.ply` into the same 64³
   voxel grid convention already reverse-engineered this session
   (`input_points = ((input_points + 0.5).clip(0, 1) * 64 - 0.5).to(torch.int32)`,
   from `app_fine.py`), feed it as the SS-stage condition instead of / in addition to
   VGGT's own points, and compare against the baseline the same way every other
   experiment this session was validated — render, `probe_mesh.py`, watertight check.
4. **Risk**: unclear whether a public checkpoint trained to accept this conditioning
   exists at all — `Stable-X/trellis-vggt-v0-2` was trained for image-feature
   conditioning specifically. This may be a "new checkpoint required" finding, not a
   "new parameter" finding. Validate checkpoint availability *before* writing
   integration code — this is a research-availability question, not an engineering one.

**Effort**: medium-to-high, real risk the checkpoint doesn't exist in an accessible form.

---

## 2. Multi-view photometric stereo / shape-from-shading (no learned model at all)

**Why this is different, not more tuning**: monocular depth-residual recovery failed
because a *learned prior* guessing depth from a single image produces errors that
don't cancel across views (the errors are correlated with the model's own biases, not
independent noise). Shape-from-shading is not a learned prior — it recovers surface
normals directly from how pixel brightness varies with known (or estimated) lighting
and viewing geometry, using explicit reflectance physics. Its error sources are
different in kind (lighting-model mismatch, not model bias), so the same failure mode
doesn't obviously apply — genuinely untested here, not a repeat.

**How to implement:**

1. For each selected frame, you already have a solved camera pose
   (`pycolmap.Reconstruction`, `dense/workspace/sparse`) and the trusted coarse mesh
   (`object_highpoly.ply`) to render an expected normal map from, exactly like
   `DETAIL-RECOVERY-EXPERIMENT.md`'s approach anchors depth residuals to the trusted
   mesh — reuse that same anchoring principle, different signal (normals from
   shading, not depth from a learned model).
2. Estimate per-frame lighting direction. Cheapest starting point: assume distant,
   roughly-fixed lighting across the capture (reasonable for a turntable-style orbit
   capture under one indoor light) and solve for a single dominant light direction
   via least-squares against the rendered mesh normals + observed pixel intensities
   for the *already-trusted* low-frequency regions (where the coarse mesh and photo
   should already roughly agree) — this calibrates the lighting model using geometry
   you already trust, then applies it to recover normals in regions the coarse mesh
   under-resolved.
3. Classic SfS/photometric-stereo formulation from there: Lambertian reflectance
   assumption (`I = albedo · (N · L)`), solve for `N` per-pixel given estimated `L`
   and an albedo estimate (approximate via median intensity in a local neighborhood,
   or use the existing rembg-derived material assumption from `params["surface"]` —
   `smooth` vs `detailed` already exists as a user-declared prior in this codebase).
4. Convert the recovered normal field to a height/displacement field (standard
   normal-integration, e.g. Frankot-Chellappa or a Poisson-normal-integration solve),
   apply the SAME cross-view conservative-voting fusion already built in
   `experiments/detail-recovery/` (reuse that harness's fusion code directly — it's
   generic to "per-view displacement candidate, fuse across views," not specific to
   monocular depth).
5. Feed into the SAME cap-and-transfer mechanism already proven this session
   (`_transfer_highpoly_detail_wide` in `colmap_detail_transfer.py`, or the fusion
   code in `experiments/detail-recovery/stage2_demo_displace.py`).

**Risk**: the glossy/specular phoenix is close to the worst case for a Lambertian SfS
assumption (specular highlights violate `I = albedo · (N·L)` directly) — test on the
matte sneaker first, phoenix second. This is real, and mirrors why COLMAP's own dense
MVS also struggles on the phoenix specifically (documented earlier this session).

**Effort**: medium. No GPU/checkpoint dependency — this is classical CV, runs on CPU,
cheap to iterate on once the lighting-calibration step is validated.

---

## 3. Tiled reconstruction (attack the fixed voxel budget directly)

**Why this is different, not more tuning**: every ReconViaGen experiment this session
used the *whole object* as input. TRELLIS's SLAT/voxel grid is a fixed resolution
regardless of how much of the frame the object occupies (confirmed indirectly this
session — cropping tighter didn't help VGGT's confidence, but that's a different
mechanism; TRELLIS's fixed grid is architectural, not confidence-related). If the
object is reconstructed in physically smaller *pieces*, each piece gets the same
fixed voxel budget applied to less physical volume — directly increasing effective
resolution per unit of real surface.

**How to implement:**

1. Partition the capture by region, not by view count: e.g., "head + neck" and
   "body + tail" for the phoenix, using the existing frame set (`selected_frames/
   normalized/`) — pick the subset of frames where each region is large/central in
   frame (a rough manual selection, or reuse `mesh/object_highpoly.ply`'s own
   geometry to compute which COLMAP camera each region is most visible from, then
   pick frames near those cameras).
2. Run ReconViaGen's base generation (`reconviagen_test_modal.py`, already proven)
   independently on each region's frame subset. Each sub-reconstruction will come out
   in its own arbitrary coordinate frame, same as every ReconViaGen output this
   session.
3. **Reuse `colmap_detail_transfer.py`'s alignment machinery directly** — it already
   does exactly the "align two independently-produced meshes into a shared frame"
   step needed here (PCA coarse align + ICP refine), just repurposed: instead of
   aligning ReconViaGen-to-COLMAP, align each region-piece to the *whole-object*
   COLMAP mesh (which already has correct relative scale/position for every region).
   This reuses proven code, not new registration logic.
4. Merge: for each region, keep the piece's own geometry within its "core" area and
   blend/feather at the boundary with the other pieces (or with the whole-object
   base mesh in stitched-out regions) — a real, nontrivial step. Simplest starting
   version: boolean union via `trimesh`/`manifold3d`-style CSG (note: this session's
   sibling project already ruled out `manifold3d` for *non-manifold repair* — but a
   clean union of two already-watertight pieces is a different, better-supported use
   case, worth a fresh check rather than assuming the earlier finding applies here).
5. Validate the seam doesn't introduce visible artifacts the same way every other
   experiment this session was validated: render, check watertightness, check for a
   volume/proportion sanity match against the whole-object baseline.

**Risk**: seam quality is the real unknown — this is the least-proven idea of the
four, genuinely more art than the others. Start with two large, cleanly-separable
regions (head vs. body, an obvious natural seam near the neck) rather than an
aggressive fine-grained tiling.

**Effort**: medium-high. Real Modal cost (2x+ generation runs), but no new
dependencies — every tool needed (ReconViaGen driver, PCA+ICP alignment, trimesh) is
already built and proven this session.

---

## Priority, honestly

**#2 (shape-from-shading)** is the one I'd actually build next: no new checkpoint
dependency, no uncertain availability question, cheap to iterate (CPU, not GPU),
and mechanistically distinct enough from the already-failed monocular-depth approach
that a negative result would still be informative rather than a repeat.

**#1 (point-cloud conditioning)** is the more interesting long-term answer if the
checkpoint/entry-point question resolves favorably — validate availability before
writing any integration code.

**#3 (tiling)** is the most speculative and highest-effort — worth it only after #1
or #2 either pans out or gets ruled out, since it doesn't need them but competes for
the same "worth the GPU time" budget.
