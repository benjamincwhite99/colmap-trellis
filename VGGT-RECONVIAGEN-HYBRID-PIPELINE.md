# VGGT / ReconViaGen / COLMAP Hybrid — What We Built, How It Works, What's Next

Written 2026-07-11, covering the session that implemented `VGGT-RECONSTRUCTION-PLAN.md`'s
Path B1, then pivoted into a second reconstruction engine (ReconViaGen) and a hybrid
detail-transfer step. All of this is exploratory/evaluation code living in this repo's
root as standalone files — nothing here touches `reconstruction_pipeline.py` or
`pipeline_modal.py` (the production COLMAP worker), per explicit instruction. Every
finding below came from actually running things on real phoenix01/img1929 frames on
Modal, not from reading docs — several genuine bugs (listed below) were only found this way.

## TL;DR — current best files

For **phoenix01** (glossy red bird figurine) and **img1929** (sneaker), both already
have selected frames sitting on the `photo3d-jobs` Modal volume from prior COLMAP runs:

| File | What it is | Watertight | Scale |
|---|---|---|---|
| `outputs/phoenix01-vggt-model_vggt-v2.stl` | VGGT+TSDF (Path B1), masked | yes | normalized to 100mm (guessed, not measured) |
| `outputs/phoenix01-reconviagen-model.stl` | ReconViaGen base generation, 16 frames | yes | arbitrary TRELLIS units (not mm) |
| `outputs/phoenix01-hybrid-detail-v2.stl` | ReconViaGen + COLMAP measured-detail transfer | yes | arbitrary TRELLIS units (not mm) |
| `outputs/img1929-reconviagen-model-base.stl` | ReconViaGen base generation, sneaker | **no** | arbitrary TRELLIS units |
| `outputs/img1929-hybrid-detail-v2.stl` | ReconViaGen + COLMAP measured-detail transfer | **no** | arbitrary TRELLIS units |

**None of the ReconViaGen-family outputs are in real millimeters.** Only the
VGGT+TSDF path currently has any scale normalization at all (and even that is a guess,
not a measurement — see Phase 6 of `VGGT-RECONSTRUCTION-PLAN.md`, which was never
run against ReconViaGen output).

---

## Part 1 — Path B1: VGGT + Open3D TSDF (the original plan)

Implements `VGGT-RECONSTRUCTION-PLAN.md` in full. New files, all standalone (no edits
to `reconstruction_pipeline.py`):

- `vggt_cameras.py` — coordinate conversions (VGGT ↔ Open3D/COLMAP conventions),
  square-pad intrinsic/mask warping, pose sanity checks. Pure numpy, no torch.
- `vggt_confidence.py` — confidence-based depth filtering (percentile or absolute
  threshold), existing-mask reuse, morphological cleanup.
- `vggt_fusion.py` — Open3D `ScalableTSDFVolume` integration, auto voxel/truncation
  sizing from the data.
- `vggt_scale.py` — two-point scale calibration (`scale_factor = known_distance /
  reconstructed_distance`); no metric calibration existed anywhere in this codebase
  before this.
- `vggt_mesh_export.py` — standalone copies of the COLMAP path's cleanup ladder
  (`_seal_mesh_vggt`, `_export_stl_vggt`, largest-component filtering) — copied, not
  imported, so the two pipelines can never regress each other.
- `vggt_infer.py` / `vggt_infer_modal.py` — model loading, preprocessing (mirrors
  `demo_colmap.py`'s `run_VGGT` exactly), Modal wrapper.
- `vggt_worker.py` / `vggt_worker_modal.py` — the production-shaped worker, its own
  Modal app (`photo3d-vggt`), sharing only the `photo3d-jobs` volume with the COLMAP app.
- `test_vggt_*.py` — local, no-GPU unit tests (33 assertions, all passing) that caught
  a real bug (a redundant transpose in the camera-center formula) before any GPU spend.

### Real bugs found only by running it on Modal (not in any test)

1. **Confidence floor**: VGGT's confidence has a hard floor at exactly `1.0` covering
   the majority of pixels in every real frame. A percentile-based threshold is a
   silent no-op against this distribution — switched the default to the official
   `demo_colmap.py`'s own absolute threshold (`5.0`).
2. **`min_valid_ratio` too strict**: at threshold 5.0, real per-frame coverage is
   naturally sparse (4–17%). The original `0.15` floor rejected 9/10 real frames as
   "bad" when that's just normal. Lowered to `0.03`.
3. **Mask reuse was unsound**: reusing the COLMAP path's `masks/` directory seemed
   natural but is a different pixel space (COLMAP's undistorted crop vs. VGGT's own
   `selected_frames/normalized`). Disabled; a correct fix (fresh rembg + proper
   square-pad warp) was never built for this path since ReconViaGen took over.
4. **Without any foreground/background separation, background reconstructs *more*
   solidly than the actual object** across many views — confirmed on two different
   objects, one reflective (phoenix) and one matte (sneaker). Not a masking-threshold
   bug — background is legitimately easier for VGGT to be confident and consistent
   about. This is the core reason Path B1's raw output looked like "a thin object
   silhouette on a big flat slab" before any fix.

### Where Path B1 ended up

Real volume, correctly proportioned (close to COLMAP on bbox/volume), but visibly the
coarsest of the three geometry sources — VGGT's own per-pixel depth precision on a
small, detailed object is limited compared to COLMAP's dense photometric stereo. This
is a property of the VGGT-1B architecture at this object scale, not a bug (confirmed
by inspecting actual depth maps: confident-region depth values showed real but sparse
and modest variation, not literal flatness).

---

## Part 2 — ReconViaGen (VGGT-conditioned TRELLIS generation)

**What it is**: [GAP-LAB-CUHK-SZ/ReconViaGen](https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen),
"Accurate Multi-view 3D Object Reconstruction via Generation." Uses VGGT purely as a
multiview *feature encoder* (its depth/track heads are deleted after loading) to
condition a TRELLIS-style two-stage generative pipeline: **SS** (sparse structure —
coarse voxel occupancy) then **SLAT** (structured latent — fine geometry + appearance),
both sampled via flow-matching diffusion. This is architecturally *generative*, not
*measuring* — it can produce plausible-looking geometry that isn't strictly true to
the captured object. This is "Path C" from `colmap-trellis/README.md`'s own framework,
written before any of this session's work, which flagged generative completion as
needing a real benchmark before trusting it as a faithful scan.

### ⚠️ Licensing — genuinely unresolved, read before shipping anything

- ReconViaGen repo itself: MIT.
- `Stable-X/trellis-vggt-v0-2` (the checkpoint `app.py`/`app_fine.py` load): tagged MIT.
- **`Stable-X/vggt-object-v0-1`** (the actual VGGT sub-model loaded internally,
  hardcoded, no override parameter): **no license listed**, and it's a finetune of
  `facebook/VGGT-1B` — the **non-commercial** base checkpoint, not
  `facebook/VGGT-1B-Commercial`. This has not been cleared for commercial use. It
  would need direct confirmation from the Stable-X team before any commercial
  shipping of ReconViaGen-derived output.

### Environment

Separate Modal apps, separate pinned stack from the VGGT-only track (Python 3.10 +
torch 2.4.0 + CUDA 12.1, matching prebuilt wheel ABIs — flash-attn, nvdiffrast,
diff_gaussian_rasterization are all prebuilt wheel installs for this exact combo, no
source compilation needed):

- `reconviagen_test_modal.py` — base generation only (`app.py`'s code path,
  `pipeline.run()`), geometry-only export (`formats=["mesh"]`, direct
  `MeshExtractResult.to_trimesh()`, skips the Gaussian/appearance/texture-baking pass
  entirely).
- `reconviagen_refine_test_modal.py` — the refinement path (`app_fine.py`'s
  `generate_and_extract_glb`), which additionally loads MASt3R
  (`naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`) for 2D-2D correspondence
  matching, renders candidate poses, solves PnP, and optimizes the SS/SLAT latents
  toward that measured correspondence.

### Real bugs found only by running it (a long list — this took ~10 fix/retry cycles)

1. **Nested package paths**: `wheels/vggt/vggt/...` needs `wheels/vggt/` itself on
   `PYTHONPATH` (a bare `import vggt` inside it). `wheels/mast3r/` is *not* nested the
   same way — it needs `wheels/` (one level up) on the path instead. `wheels/dust3r/`
   nests like `vggt` does. All three needed individually verified, not assumed uniform.
2. Missing deps not caught by a first read of `requirements.txt`: `dreamsim`,
   `open3d`, `ninja` (all really in `setup.sh --basic`, just missed on first
   transcription), `gradio`/`gradio_litmodel3d` (imported at module level even though
   `demo.launch()` itself is safely guarded).
3. **`timm==0.6.7`** (ReconViaGen's own pin) predates `timm.layers`, which BiRefNet's
   dynamically-loaded remote background-removal code needs. Unpinned to latest.
4. **`pipeline.cuda()` doesn't move everything** — `birefnet_model` and `VGGT_model`
   need explicit `.to("cuda")` calls; confirmed via real device-mismatch errors.
5. **`low_vram=True` is a real, load-bearing lever**, not just a UI checkbox —
   `encode_image()`, `sample_sparse_structure()`, `decode_slat()`, `sample_slat()` all
   gate model placement on `getattr(self, 'low_vram', False)`. Base `pipeline.run()`
   never sets this by default; adding it took the 24-frame ceiling from OOM to 15.35GB
   peak. `vggt_feat()` (the VGGT aggregator call) does *not* check it — that stage's
   cost scales with frame count regardless.
6. **`app_fine.py` assigns `pipeline`/`mast3r_model` inside `if __name__ ==
   "__main__":`**, not at true module level (unlike `app.py`). Importing the module
   alone doesn't create them — had to replicate that init block exactly, including its
   specific device-placement choices (only `birefnet_model` eagerly on GPU).
7. **Working directory matters**: `app_fine.py` uses relative paths
   (`"assets/example_multi_image"`) at module level — needs `os.chdir()` to the repo
   root before import.
8. **The refinement step silently swallows its own exceptions**
   (`except Exception as e: print(f"Error during refinement: {e}")`, no traceback) —
   patched via a build-time `sed` (same pattern `pipeline_modal.py` already uses for
   OpenMVS) to add `traceback.print_exc()`, without which the real bugs below would
   have been undiagnosable.
9. **A real upstream bug**: `vggt/utils/load_fn.py`'s `load_and_preprocess_images`
   only appends to `alphas` when `img.mode == "RGBA"`, then unconditionally does
   `torch.stack(alphas)` — crashes on **any** plain RGB/JPEG input with no alpha
   channel. Fix: feed it `pipeline.preprocess_image()`-processed (background-removed,
   RGBA) images, which is what the real Gradio UI does anyway before this function is
   ever reached.
10. **`mesh_simplify=0.95` (the UI's own default) means "remove 95% of faces"**
    (confirmed against the real docstring and PyVista's `decimate(target_reduction)`
    semantics) — this is what made the first successful refinement result look like
    detail had been "deleted": it wasn't a refinement-quality problem, it was silent
    heavy decimation in the export path. Set to `0.0` to disable.

### VRAM / frame-count ceiling (single L4, 24GB)

| Config | Frames | Result |
|---|---|---|
| Base generation, no `low_vram` | 16 | 19.17GB, OK |
| Base generation, no `low_vram` | 24, 40 | **OOM** |
| Base generation, `low_vram=True` | 24 | 15.35GB, OK |
| Refinement (`low_vram=True` by default) | 16 | 16.7GB, OK |
| Refinement | 40 | **OOM** (right at the ceiling, 22.01/22.03GB) |

Real ceiling for the refinement pipeline is somewhere between 24 and 40 frames — not
pinned down further.

### The detail ceiling — three independent experiments, same answer

1. 10x sampling steps (300 SS / 120 SLAT vs. defaults 30/12): **no visible or
   numeric change** vs. baseline.
2. Geometric correspondence refinement (`ss_refine="deltav"`) at default strength
   (`ss_lr=0.1`, `ss_start_t=0.5`): **no visible or numeric change**.
3. Same, pushed 5x harder (`ss_lr=0.5`, `ss_start_t=0.1`, intervening much earlier in
   the diffusion trajectory): **still no visible or numeric change**
   (226,992 vs 222,690 tris, same silhouette, same artifact).

**Conclusion**: this points to a real architectural ceiling in the
`Stable-X/trellis-vggt-v0-2` checkpoint's SLAT/voxel representation resolution, not a
tuning problem. More steps or more correspondence pressure nudges structure *within*
that fixed resolution; it can't add resolution that isn't there. The only way past
this (found and validated) is Part 3 below.

### Best base-generation result

16 frames, seed 0, default steps, `mesh_simplify=0.0`:
`outputs/phoenix01-reconviagen-model.stl` / `outputs/img1929-reconviagen-model-base.stl`
— real volumetric shape, visible surface texture (feather detail on the phoenix, laces/
sole/ankle-cuff detail on the sneaker), generalizes well across a reflective and a
matte object. Not watertight on the sneaker.

---

## Part 3 — Hybrid: COLMAP measured detail → ReconViaGen mesh

`colmap_detail_transfer.py`. The actual path past the ReconViaGen detail ceiling:
pull real measured surface detail from an *existing* COLMAP high-poly mesh onto
ReconViaGen's clean, complete, well-proportioned mesh — the "constrained hybrid" from
`colmap-trellis/README.md`, using this repo's own existing, already-tested
`_transfer_highpoly_detail()` mechanism (`reconstruction_pipeline.py`, used by
`decimate_mesh()`) via a **standalone, renamed copy** (`_transfer_highpoly_detail_wide`),
not by editing that file.

### How it works

1. **Registration is the real problem**, not the detail transfer itself — COLMAP and
   ReconViaGen produce meshes in totally unrelated coordinate frames/scales.
   `_transfer_highpoly_detail`'s correspondence cap is relative to the *target* mesh's
   own bbox diagonal, so both meshes must already be in the same frame before it's
   called.
2. Normalize both meshes independently: center at centroid, scale to unit bbox
   diagonal.
3. **Coarse align via PCA principal axes**, trying all 4 sign-flip combinations that
   preserve a proper rotation (`det(R)=+1` — eigenvector sign/handedness is
   arbitrary), scored by nearest-neighbor RMS on a subsample — not just the first
   flip found.
4. **Refine with ICP** (point-to-point, Open3D).
5. Transform the COLMAP mesh through the full chain (normalize → PCA → ICP → back
   into ReconViaGen's own unnormalized frame), then call the detail-transfer function
   with COLMAP as the source.
6. Writes both the final mesh and a debug file (`*_colmap_aligned.ply` — the aligned
   COLMAP source, for visually verifying the registration itself, independent of the
   transfer result).

### A real bug this session caught (worth remembering)

The first attempt used `mesh/object_highpoly.ply` (COLMAP's *pre-cleanup* stage — before
hole-filling/Taubin smoothing) as the alignment source. It had a chunk of background
debris left thinly attached to the main body (survived the component filter by being
technically connected). That noise skewed the PCA covariance computation, producing a
genuinely wrong registration — **while `icp_fitness` still reported 0.988**, because
ICP converges to *a* locally-good fit regardless of whether the source geometry is
clean. The debug `*_colmap_aligned.ply` file visually looked like a mangled,
fragmented shape, not a phoenix — that visual check is what caught it; the numeric
fitness score alone did not. **Lesson: always render the debug alignment file, don't
trust the fitness number alone.** Fixed by switching the source to
`exports/model.stl` (the final, already-decimated, already-verified-clean COLMAP
export) — same file already used as the ground-truth comparison throughout this
session.

### Correspondence-cap experiment (tested, then reverted)

The transfer's cap (how close a correspondence must be to count as "real" and get
applied) is `0.005 × bbox_diagonal` by default in `_transfer_highpoly_detail`. Tested
`cap_frac=0.015` (3x wider): coverage went from ~46%/30% (phoenix/sneaker) to
~86%/76%, with a real but modest roughness increase and no visible new artifacts.
Pushed further to `cap_frac=0.03`: coverage hit 98%, but a small spurious spike
artifact appeared near the phoenix's feet — a real over-reach boundary, not just more
detail. **However, on visual inspection the user judged even the 0.015 result to look
worse overall than the tight default, and asked to revert.** Current state uses the
original default (`cap_frac=0.005`). The wider-cap code path still exists in
`colmap_detail_transfer.py` (`--cap-frac` flag) if revisited, but nothing currently
uses it.

### Final validated files

`outputs/phoenix01-hybrid-detail-v2.stl`, `outputs/img1929-hybrid-detail-v2.stl` —
both built against the clean `exports/model.stl` COLMAP source, default cap, visually
confirmed correct alignment on both objects.

---

## Everything still open / future upgrades

Roughly in order of what's actually worth doing next. **Status update
2026-07-14**: items 1 and 3 below are done — see
`SESSION-2026-07-14-TRANSFER-UPGRADES.md` (item 1) and
`SESSION-2026-07-12-SM120-WIFI-FIX.md` (item 3). Item 5's priority went up,
not down, once item 1's sibling work fixed the *rigid* half of registration
and exposed a bigger *non-rigid* problem underneath. Further ideas beyond
this list — including some outside the detail-transfer mechanism entirely
(photometric refinement, an automatic quality gate, capture-protocol changes,
SfM front-end upgrades) — are in `STAGE-2-UPGRADES.md`.

1. ~~**Watertight repair on the ReconViaGen-family outputs.**~~ **Done
   2026-07-14** for outputs that go through `colmap_detail_transfer.py`
   (`--seal`, default on, calls `_seal_mesh_vggt` with `taubin_iters=0` —
   repair only, no smoothing, since smoothing here would erase transferred
   detail). Not yet wired for ReconViaGen base-generation output that skips
   the transfer step entirely — still a small gap if that path ever ships
   on its own.
2. **Metric scale calibration.** Nothing in the ReconViaGen/hybrid path is in real
   mm — `vggt_scale.py`'s two-point calibration mechanism exists but was built for
   the VGGT+TSDF path and never wired up here. Same math would apply directly (pick
   two points, know the real distance, scale the mesh). Still open — see
   `STAGE-2-UPGRADES.md` item 4 for a marker-based alternative that removes the
   manual-picking step.
3. ~~**Re-run COLMAP at `print` tier instead of `preview`**~~ **Done** —
   confirmed in `SESSION-2026-07-12-SM120-WIFI-FIX.md`: `detail_moved_frac`
   went from ~0.46 (preview-tier) to 0.611 (print-tier) under the *old*
   (pre-2026-07-14) transfer code. Every 2026-07-14 measurement was already
   run against this same print-tier source — this lever is folded into the
   current baseline; re-running it again adds nothing further.
4. **Multi-seed ensemble + automatic selection using COLMAP as a quality gate.**
   ReconViaGen has real, confirmed seed-to-seed shape variance (seed 0 vs seed 1
   produced genuinely different poses/interpretations on the same input). Generating
   a few seeds and keeping whichever aligns best against the real COLMAP mesh (lowest
   ICP residual / highest correspondence coverage) would use measured data to reject
   bad generative interpretations automatically — closer to the "reliable automatic
   rejection of bad generations" criterion the original `colmap-trellis/README.md`
   memo set as a production-readiness bar, rather than just a detail boost. Still
   open — see `STAGE-2-UPGRADES.md` item 2 for a sharper version (held-out
   silhouette IoU instead of ICP residual alone).
5. **Non-rigid refinement of the hybrid transfer — priority raised 2026-07-14.**
   Current approach is rigid (PCA + scale-estimating ICP, since 2026-07-14)
   alignment followed by a per-vertex nearest-surface nudge with a hard cap.
   The 2026-07-14 session fixed the *rigid* half of this (a real 4% scale
   error was found and corrected) and, with that fixed, measured that ~21% of
   vertices still fail the correspondence gate specifically because the
   source and target surfaces disagree in shape, not alignment (a normal-
   compatibility test rejects far-side/thin-feature matches a purely
   geometric distance test can't catch). Non-rigid registration is now the
   single largest remaining lever on transfer coverage — see
   `STAGE-2-UPGRADES.md` item 3.
6. **Resolve the `Stable-X/vggt-object-v0-1` license** directly with the Stable-X
   team before any commercial use of ReconViaGen-derived output — currently a real,
   open gap, not a formality. Still unresolved as of 2026-07-14.
7. **Extend `app_fine.py`'s refinement path with a real correspondence-quality
   metric**, now that the exception-swallowing bug is patched (`traceback.print_exc()`
   sed patch in `reconviagen_refine_test_modal.py`) — could report *how well* the
   MASt3R/PnP registration actually did per-frame, not just whether it crashed.
   Still open.
8. **VGGT+TSDF path (Part 1) mask fix was never finished** — Path B1's own
   `vggt_worker.py` still runs mask-free (see bug #3 above). If that path is revisited
   independently of ReconViaGen, the same square-pad mask-warping fix already proven
   working in this session (`warp_mask_through_square_pad` in `vggt_cameras.py`) should
   be reused there too. Still open; unaffected by 2026-07-14's work (that session was
   entirely in the ReconViaGen+transfer path, not Path B1).

## File inventory (everything created this session)

```
VGGT-RECONSTRUCTION-PLAN.md          Original Path B1 plan (written before implementation)
vggt_cameras.py                      Camera/intrinsic/mask coordinate conversions
vggt_confidence.py                   Confidence-based depth filtering
vggt_fusion.py                       Open3D TSDF integration
vggt_scale.py                        Two-point metric scale calibration
vggt_mesh_export.py                  Standalone COLMAP-style mesh cleanup + STL gate
vggt_infer.py                        VGGT model loading + inference
vggt_infer_modal.py                  Modal wrapper for standalone VGGT inference
vggt_worker.py                       Production-shaped VGGT+TSDF worker
vggt_worker_modal.py                 Modal app for the VGGT+TSDF worker (photo3d-vggt)
vggt_crop_test_modal.py              One-off: does cropping frames help VGGT depth? (no)
test_vggt_cameras.py                 Local unit tests (9 assertions)
test_vggt_confidence.py              Local unit tests (9 assertions)
test_vggt_fusion.py                  Local unit tests incl. synthetic sphere validation (3)
test_vggt_scale.py                   Local unit tests (6 assertions)
reconviagen_test_modal.py            ReconViaGen base generation (Modal, geometry-only)
reconviagen_refine_test_modal.py     ReconViaGen refinement pass (Modal, MASt3R+PnP)
colmap_detail_transfer.py            Hybrid: align + transfer COLMAP detail onto ReconViaGen mesh
```
