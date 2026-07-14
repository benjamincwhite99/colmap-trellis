# VGGT Reconstruction Worker — Implementation Plan

Grounded in the actual state of this repo as of 2026-07-10, and in the real
`facebookresearch/vggt` API (verified against `README.md` and `demo_colmap.py`
on the `main` branch — see citations inline). This is Path B1 (VGGT + Open3D
TSDF). Path B2 is evaluated in Phase 8 and rejected for now.

**Status note, added 2026-07-14**: this plan was written before implementation
and was largely built as described in `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`
Part 1 — but real values measured while running it on Modal differ from what's
proposed below in ways that matter if you're reading this for *current
defaults* rather than historical design reasoning. Confidence filtering ended
up `mode="absolute"` at threshold `5.0` (not `"percentile"` at `60`, Phase 3's
proposed default) — VGGT's confidence has a hard floor at exactly 1.0 covering
most pixels in every real frame, making a percentile cutoff a silent no-op
against that distribution. `min_valid_ratio` ended up `0.03` (not `0.15`) —
real per-frame high-confidence coverage runs 3.7-17.4%, so `0.15` rejected
9/10 real frames as "bad" when that's the normal case at this threshold.
Current live defaults are in `vggt_confidence.py`'s `ConfidenceConfig` and
`vggt_fusion.py`'s `VGGT_DEFAULTS`, not here. The camera-convention reasoning,
VRAM-sizing methodology, and Phase 8 B1-vs-B2 comparison below are still
accurate and worth reading for the *why*; just not for *what number to use*.

## Corrections to the brief before you build anything

1. **There is no existing TRELLIS worker.** `colmap-trellis/` is a separate,
   untracked nested git repo (`github.com/benjamincwhite99/colmap-trellis`,
   own `.git`) containing exactly one file: `README.md`, a research memo
   arguing TRELLIS *shouldn't* be adopted yet pending a benchmark. There is
   zero TRELLIS code anywhere in this workspace. "Preserve the TRELLIS
   worker" is therefore a no-op — there's nothing to preserve or integrate
   with. `work/TripoSR/` is a *different*, unrelated single-image model
   (local experiment, not multi-view, not wired into the Modal pipeline)
   — also not a "worker" in the job-graph sense, don't confuse it with this
   task.
2. **There is exactly one production worker**: `reconstruction_pipeline.py`
   (COLMAP + OpenMVS, 1595 lines, 21 sequential stages), invoked via
   `pipeline_modal.py` on Modal (`app = modal.App("photo3d-pipeline")`,
   volume `photo3d-jobs`, GPU `L4` = 24GB). This is the thing that must keep
   working unmodified.
3. **No metric scale calibration exists anywhere in the codebase.**
   `_print_transform()` (`reconstruction_pipeline.py:1217`) rescales the
   arbitrary SfM units so the longest bbox dimension equals
   `params["target_size_mm"]` (default 100mm) — a guess, not a measurement.
   The code's own comment says so: *"Deterministic normalization, not metric
   scale... true metric scale (EXIF focal / marker) is a roadmap item."*
   Phase 6 below is not refining existing logic, it's building the first
   version of this from nothing.
4. **The design doc already flags the exact licensing risk** this plan
   depends on (`photo-video-to-3d-pipeline-design.md` §3, comparison table):
   *"DUSt3R/MASt3R weights CC-BY-NC ⚠; verify VGGT weights license before
   commercial use"*, and files VGGT-class models under "Later: use as SfM
   rescue path when COLMAP registration fails" — i.e. the prior design intent
   was VGGT-as-fallback, not VGGT-as-primary-geometry-engine. This plan
   overrides that intent per the current ask; flagging so it's a conscious
   decision, not a silently dropped constraint.
5. **A separate VGGT implementation exists in a sibling repo
   (`outputs/printbridge/vram-test/vggt/` — its own git repo, a different
   product ("FotosCraft/printbridge"), gitignored here) and this plan
   deliberately does not reuse it.** That code (`vggt_core.py`,
   `modal_vggt.py`) already has the `facebook/VGGT-1B-Commercial` gate
   working, and per prior-session notes its coordinate-convention handling
   is empirically confirmed (a resulting STL imported watertight into Bambu
   Studio with no repair prompt) — i.e. this plan's #1 listed risk (Phase
   2, camera convention) is already resolved *there*. Raised explicitly and
   the call was made to keep this plan from-scratch anyway, treating
   `photo3d-pipeline` (this repo) and `printbridge`/FotosCraft as
   intentionally separate products that each get their own VGGT
   implementation. Phase 2.5's reprojection check is therefore not
   optional busywork — it's re-deriving, on purpose, a fact the other
   codebase already established once.
6. **The commercial checkpoint is real.** Verified against the live
   `facebookresearch/vggt` README: `facebook/VGGT-1B` (non-commercial) and
   `facebook/VGGT-1B-Commercial` (commercial, excludes military use, gated —
   requires an application form "similar to LLaMA's approval workflow") both
   exist on Hugging Face today. **Access is not automatic** — the HF gate
   must be approved before any Modal function can download it. Do this
   first; it's the one step in this whole plan that isn't in your control.

---

## Phase 0 — Validate assumptions and licensing

- [ ] **0.1** Apply for `facebook/VGGT-1B-Commercial` gated access on Hugging
      Face under the account that will hold the token. This is a manual,
      possibly multi-day step — start it before writing code.
- [ ] **0.2** Once approved, create a Modal secret: `modal secret create
      hf-vggt HF_TOKEN=<token>`. Every VGGT Modal function attaches
      `secrets=[modal.Secret.from_name("hf-vggt")]` and calls
      `huggingface_hub.login(token=os.environ["HF_TOKEN"])` before
      `VGGT.from_pretrained(...)`. Fail loudly (raise, don't fall back to
      `facebook/VGGT-1B`) if the token is missing or the gate rejects — a
      silent fallback to the non-commercial checkpoint is the one failure
      mode that turns into a legal problem, not a bug report.
- [ ] **0.3** Checkpoint caching: create a **second** Modal volume, dedicated
      to model weights so it isn't subject to the `photo3d-jobs` volume's
      per-job lifecycle: `modal.Volume.from_name("vggt-models",
      create_if_missing=True)`, mounted at `/models`. Mirror the
      `_ensure_checkpoint()` pattern already proven in
      `depth_pro_benchmark_modal.py:56` (check-exists-by-size, download to
      `.tmp`, atomic rename, `volume.commit()`). `VGGT.from_pretrained`
      caches under HF's own cache dir by default — set
      `HF_HOME=/models/hf-cache` in the image `.env(...)` so the HF cache
      itself lands on the persistent volume, not container-ephemeral disk.
- [ ] **0.4** Version pins (new `pip_install` lines, add to a **new**
      requirements block — do not touch `requirements-worker.txt`, which is
      pinned for the COLMAP worker only, per WORKER-SETUP.md's explicit
      "keep in sync" contract that assumes one dependency set):
      - `torch==2.4.1`, `torchvision==0.19.1` — CUDA 12.1 wheels, confirmed
        compatible with L4 (Ada Lovelace, sm_89; any post-CUDA-11.8 wheel
        supports it). `depth_pro_benchmark_modal.py` installs `torch`/
        `torchvision` **unpinned** — don't copy that; it's exactly the kind
        of drift the OpenMVS/CGAL saga (documented in `pipeline_modal.py`'s
        own comments) already burned a night on once.
      - `huggingface_hub>=0.24,<1.0`, `einops`, `safetensors` (VGGT deps).
      - `vggt` itself: pin by commit SHA, not `pip install vggt` or a moving
        branch — `pip install
        git+https://github.com/facebookresearch/vggt.git@<pinned-sha>`.
        Record the SHA in a comment the same way `OPENMVS_COMMIT` /
        `VCG_COMMIT` are recorded in `pipeline_modal.py:37-38`. Pick the SHA
        at build time (`git ls-remote
        https://github.com/facebookresearch/vggt.git main`), don't leave it
        floating.
      - Keep `open3d==0.18.0` (already proven on Python 3.11 in this repo);
        no known conflict with torch/CUDA — Open3D's own CUDA use (if any)
        is process-isolated from torch's CUDA context in this Python
        process; verify empirically in 0.6 below rather than assume.
- [ ] **0.5** VRAM sizing — the honest version: VGGT resizes every image to a
      **fixed 518×518** internally regardless of source resolution
      (confirmed in `demo_colmap.py`: `img_load_resolution = 1024`,
      `vggt_fixed_resolution = 518`, via
      `load_and_preprocess_images_square`). This means resolution is *not*
      an independent VRAM lever the way it is for COLMAP's PatchMatch —
      **frame count is**, because the aggregator attends across the full
      frame sequence. The print tier's 100-frame, 1600px config is the
      wrong mental model here; don't assume it transfers.
      Nobody has published L4-specific numbers for this repo's actual
      target frame counts, so **task 1 (Phase 10) is an empirical VRAM
      sweep**, not a guess: run inference at frame counts {10, 20, 40, 60,
      100} on an L4 and record peak VRAM, mirroring the exact sweep
      `depth_pro_benchmark_modal.py`'s `--counts 10,50,100` already does for
      Depth Pro on this same GPU class. Starting assumption to falsify: 40-60
      frames fit comfortably in 24GB; 100 may not. Size the production
      worker's frame-count default off this measurement, not off the print
      tier's 100.
- [ ] **0.6** Smoke test: a Modal function that does nothing but `import
      torch, open3d; print(torch.cuda.is_available(),
      torch.cuda.get_device_name(), open3d.__version__)` inside the new
      image, run once before writing any real inference code. Cheapest
      possible falsification of a broken image build.

**Acceptance criteria for Phase 0**: HF gate approved and token stored as a
Modal secret; new pinned image builds and imports torch+CUDA+open3d cleanly;
VRAM sweep data exists for real frame counts on L4.

---

## Phase 1 — VGGT inference in isolation

New files, both at repo root (matching the existing flat-file convention —
`probe_mesh.py`, `render_glb.py`, `depth_pro_benchmark_modal.py` all live at
root, not in a package):

### `vggt_infer.py` (pure Python + torch, no Modal import — testable locally on CPU for shape/wiring, run for real on Modal GPU)

```python
@dataclass
class VGGTPredictions:
    extrinsics: np.ndarray       # (N, 3, 4) float32, world-to-camera (OpenCV
                                 # convention — see Phase 2 note; matches
                                 # pycolmap's cam_from_world().matrix())
    intrinsics: np.ndarray       # (N, 3, 3) float32, already rescaled to the
                                 # frames actually passed in (see 1.3)
    depth_maps: np.ndarray       # (N, H, W) float32, VGGT's native output
                                 # resolution — CONFIRM H, W empirically (1.2);
                                 # do not assume it equals 518 or the input size
    confidence_maps: np.ndarray  # (N, H, W) float32, raw/unbounded scale —
                                 # NOT a 0-1 probability (see 3.1)
    point_maps: np.ndarray | None  # (N, H, W, 3) float32; None unless
                                    # --emit-point-maps passed (memory-heavy,
                                    # debug/volume-bound use only — see Phase 4)
    image_size: tuple[int, int]  # (H, W) of depth_maps/confidence_maps
    frame_names: list[str]       # source filenames, same order as all arrays
```

This differs from the brief's suggested interface in one way: `point_maps`
is opt-in and computed via `unproject_depth_map_to_point_map` (see below),
not via a separate `model.point_head()` call — the TSDF path never needs it,
so don't spend the extra forward-pass VRAM by default.

- [ ] **1.1** `load_model(precision: str = "auto") -> VGGT`:
      `huggingface_hub.login()` (0.2) then
      `VGGT.from_pretrained("facebook/VGGT-1B-Commercial")`. `precision`:
      `"auto"` → `torch.bfloat16` on Ada/Hopper (L4 supports bf16 natively),
      `"fp32"` fallback flag for debugging numerical issues. Cache the loaded
      model at module scope inside the eventual Modal function (`@app.cls`
      or a module-level global set once per container) so repeated calls in
      the same container don't reload weights.
- [ ] **1.2** `preprocess_frames(paths: list[Path]) -> torch.Tensor`: use
      `vggt.utils.load_fn.load_and_preprocess_images_square` **directly**
      (this is a real, existing function in the pinned repo — confirmed via
      `demo_colmap.py`'s import list; do not write a custom
      resize/letterbox function, ladder rule #4). Read its docstring/source
      at the pinned commit before wiring anything downstream — you need its
      exact padding behavior (does it center-pad? what value?) because
      **Phase 2's intrinsic correction must apply the exact inverse of
      whatever this function does**, and the brief's crop/pad formula
      (`fx'=sx*fx`, `cx'=sx*(cx-u0)`, from `colmap-trellis/README.md`) only
      applies correctly if you know `(u0, v0, sx, sy)` this function actually
      used. This is real, not busywork — get it wrong and every downstream
      TSDF frame is silently misaligned.
- [ ] **1.3** `run_inference(model, images, frame_names) -> VGGTPredictions`:
      ```python
      predictions = model(images)               # aggregator forward pass
      pose_enc = predictions["pose_enc"]         # or model.camera_head() branch — CONFIRM key name against installed version
      extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])  # vggt.utils.pose_enc
      depth_map, depth_conf = predictions["depth"], predictions["depth_conf"]  # CONFIRM exact keys
      ```
      Convert all tensors to `float32` numpy on CPU before returning —
      downstream (Open3D, trimesh) is numpy-only; don't leak torch tensors
      across the module boundary.
- [ ] **1.4** Debug output writer `save_debug(preds: VGGTPredictions, out_dir:
      Path)`: per-frame depth as `.npy` + a matplotlib-colorized `.png`
      (reuse the `matplotlib` dependency already pinned for the COLMAP
      worker), same for confidence, `cameras.json` (extrinsics + intrinsics,
      human-readable), skip point_maps unless present.
- [ ] **1.5** CLI: `python vggt_infer.py --frames-dir <dir> --out-dir <dir>
      [--max-frames N] [--precision auto|fp32] [--emit-point-maps]`. Frame
      source for dev/testing: point `--frames-dir` at
      `outputs/phoenix01-full/phoenix01/selected_frames/normalized/` (100
      real frames, already on disk, zero recompute) or the smaller
      `outputs/img1929/` equivalent if present — **do not** re-run
      `ExtractVideoFrames`/`ScoreImages`/`SelectBestFrames` to get test
      frames, they already exist.

### `vggt_infer_modal.py` — Modal wrapper

Mirror `depth_pro_benchmark_modal.py` almost exactly: same `photo3d-jobs`
volume mount (read frames from an existing job's `selected_frames/
normalized/`), plus the new `vggt-models` volume (0.3) mounted at `/models`,
plus `secrets=[modal.Secret.from_name("hf-vggt")]`. One function,
`run_vggt_probe(job_id: str, max_frames: int, precision: str) -> dict`,
`gpu="L4"`, returns debug files under a size cap exactly like the existing
`process_job` return-file pattern (`pipeline_modal.py:126-134`).

- [ ] **1.6** Tests — **note these are not the free, no-GPU style of
      `test_gates.py`**; VGGT inference needs a real GPU forward pass, so
      this is a Modal-run smoke test, not a local pytest file:
      `modal run vggt_infer_modal.py --job-id phoenix01 --max-frames 10`.
      Assertions to add inside the Modal function before returning: all
      arrays are finite (`np.isfinite(...).all()`), `depth_maps.min() >= 0`,
      `confidence_maps` has non-trivial spread (not constant — a constant
      confidence map means something upstream silently returned garbage),
      `extrinsics.shape == (N, 3, 4)`, `intrinsics.shape == (N, 3, 3)`.
      Raise, don't warn, if any of these fail — this is the shape/sanity
      gate the whole rest of the plan depends on.

**Acceptance criteria for Phase 1**: `vggt_infer_modal.py` run against 10
real phoenix01 frames returns finite, correctly-shaped predictions and the
saved debug PNGs show a plausible depth map (near = dark/light per your
colormap, background = far) and a confidence map that's visibly higher on
the phoenix figurine than on background/reflective regions.

---

## Phase 2 — Normalize cameras and depth

New file `vggt_cameras.py`, pure numpy (no torch, no Modal — testable
without a GPU):

- [ ] **2.1** `vggt_intrinsics_to_o3d(K: np.ndarray, width: int, height:
      int) -> o3d.camera.PinholeCameraIntrinsic`: extract `fx=K[0,0],
      fy=K[1,1], cx=K[0,2], cy=K[1,2]`. Note VGGT's exported camera type in
      `demo_colmap.py` defaults to `SIMPLE_PINHOLE` (single shared focal
      length) — `fx` and `fy` may come back numerically identical; that's
      expected, not a bug.
- [ ] **2.2** `world_to_camera_for_open3d(extrinsic_3x4: np.ndarray) ->
      np.ndarray`: pad to 4×4 (`[[R|t],[0,0,0,1]]`). **Coordinate
      convention — confirmed, not assumed**: the VGGT README states
      extrinsics follow "OpenCV convention (camera from world)" — i.e.
      world-to-camera, X-right/Y-down/Z-forward. This is the *same*
      convention `pycolmap`'s `image.cam_from_world().matrix()` already
      uses elsewhere in this repo (`reconstruction_pipeline.py:576`,
      `:699`), and it is exactly what Open3D's
      `ScalableTSDFVolume.integrate(depth, intrinsic, extrinsic)` expects
      for its `extrinsic` argument (Open3D's convention is also
      world-to-camera, OpenCV axes). **No axis flip should be needed**
      — this is a materially better starting position than the brief's
      worked example (which describes an OpenGL Y-up/Z-back flip; that
      flip is for NeRF/viser-style visualization conventions, not for
      Open3D TSDF integration, and does not apply here). Do not port that
      flip formula into this function. Verify with 2.5 before trusting it.
- [ ] **2.3** `resize_depth_and_rescale_intrinsics(depth: np.ndarray, conf:
      np.ndarray, K: np.ndarray, from_hw: tuple, to_hw: tuple, pad_offset:
      tuple = (0, 0)) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: apply
      the exact formula from `colmap-trellis/README.md` (`fx'=sx*fx,
      fy'=sy*fy, cx'=sx*(cx-u0), cy'=sy*(cy-v0)`), using the real
      `(u0, v0, sx, sy)` determined in 1.2 from
      `load_and_preprocess_images_square`'s actual padding behavior — not
      placeholder values. Resize depth/conf with `cv2.resize(...,
      interpolation=cv2.INTER_NEAREST)` (nearest, not linear — linear
      interpolation invents fractional depth values at object silhouette
      boundaries, exactly where confidence filtering needs a clean edge).
- [ ] **2.4** `pose_validation(extrinsics: np.ndarray) -> dict`: sanity
      checks with no ground truth needed — rotation matrices are
      orthonormal (`R @ R.T ≈ I`, `det(R) ≈ 1`), no duplicate/near-identical
      camera centers (a sign the orbit order got scrambled), camera centers
      roughly describe a ring (fit a circle to `-R.T @ t` in the plane
      orthogonal to their mean normal, report residual).
- [ ] **2.5** **Reprojection sanity check against real data — the one test
      that actually validates 2.2's convention claim**: for one real
      frame from `outputs/phoenix01-full/phoenix01/`, this job's *own*
      COLMAP solve already has a camera for it at
      `dense/workspace/sparse` (undistorted PINHOLE model, produced by
      `run_dense_reconstruction`'s `image_undistorter` step). Project a
      handful of COLMAP's own `dense/fused.ply` points into that frame
      using VGGT's extrinsic/intrinsic (2.2) and compare pixel locations
      against the same projection using COLMAP's own camera (the exact
      `u = K[0,0]*Xc[0]/z + K[0,2]` math already implemented in
      `_mask_carve`, `reconstruction_pipeline.py:582-584` — reuse that
      formula, don't rewrite it). If VGGT's convention were wrong (e.g.
      needed the OpenGL flip, or extrinsic were camera-to-world instead of
      world-to-camera), this comparison would show points landing outside
      the frame or mirrored; if 2.2 is right, projected pixels should land
      within a few percent of frame size of COLMAP's projection (the two
      reconstructions have independently-solved, differently-scaled
      coordinate frames, so don't expect exact pixel match — expect
      *consistent ordering and rough alignment*, not equality).
- [ ] **2.6** Synthetic unit test (`test_vggt_cameras.py`, no GPU, follows
      `test_gates.py`'s style): construct a known camera (identity pose,
      known K), a synthetic depth plane, unproject with
      `vggt.utils.geometry.unproject_depth_map_to_point_map` (reuse the
      real VGGT utility, don't reimplement unprojection), assert the
      recovered 3D points land on the expected plane at the expected
      distance.

**Acceptance criteria for Phase 2**: 2.5's reprojection check lands within a
tolerance you define *after* looking at the actual numbers (don't
pre-commit to a threshold before you've seen one real run) and 2.6 passes
exactly.

---

## Phase 3 — Confidence filtering

New file `vggt_confidence.py`, pure numpy:

```python
@dataclass
class ConfidenceConfig:
    mode: str = "percentile"       # "percentile" | "absolute"
    percentile: float = 60.0       # used when mode == "percentile"
    absolute_threshold: float = 5.0  # used when mode == "absolute" — this
                                      # is the literal default the official
                                      # demo_colmap.py uses (--conf_thres_value
                                      # default=5.0); confidence is NOT a 0-1
                                      # probability, it's an unbounded score,
                                      # so 5.0 is a real, citable starting
                                      # point, not a guess
    per_frame_percentile: bool = True  # False = one global percentile across
                                        # all frames' confidence pooled together
    min_valid_ratio: float = 0.15
    min_depth: float = 0.0
    max_depth: float | None = None      # None = auto from data (Phase 4)
    erode_px: int = 0                   # shrink kept region inward from edges
    use_existing_mask: bool = True      # see 3.2
```

- [ ] **3.1** `filter_depth(depth, confidence, cfg, existing_mask=None) ->
      tuple[np.ndarray, np.ndarray, dict]`: returns `(filtered_depth,
      valid_mask, stats)`. `valid_mask = confidence >= threshold` where
      `threshold` is either the percentile of *this frame's* confidence
      values (`per_frame_percentile=True`) or of the pooled confidence
      across the whole selected frame set. AND with `min_depth <= depth <=
      max_depth`. `filtered_depth = np.where(valid_mask, depth, 0.0)` (0 =
      Open3D's "no depth" sentinel for its RGBD/TSDF path). If
      `valid_mask.mean() < cfg.min_valid_ratio`: return an explicit
      `frame_rejected=True` in `stats` rather than silently integrating a
      near-empty depth map — Phase 4 must skip TSDF-integrating a rejected
      frame entirely (mirrors the existing pipeline's philosophy of gating
      before spending compute, e.g. `select_best_frames`'s E201 gate).
- [ ] **3.2** `use_existing_mask` — **reuse, don't recompute**: if this
      VGGT job runs against a `job_dir` that already has `masks/*.png` from
      a prior `GenerateMasks` COLMAP stage run (rembg isnet-general-use,
      `reconstruction_pipeline.py:518`), AND its per-frame filenames line
      up with the VGGT frame set, AND with `frames_index`/naming aligned —
      multiply `valid_mask` by that mask (dilated by `erode_px` inward, same
      dilation-as-forgiveness idea already used in `_mask_carve`). This
      avoids a second rembg pass entirely for jobs that already have one.
      If masks aren't present or don't align 1:1 with the VGGT frame subset
      (VGGT may run on a different, smaller frame count than the COLMAP
      path chose), skip silently and warn — don't fail the job over a
      missing optional input.
- [ ] **3.3** Morphological cleanup: `cv2.morphologyEx(valid_mask,
      cv2.MORPH_OPEN, kernel)` then `MORPH_CLOSE` — drop isolated
      single-pixel confident specks, fill isolated single-pixel holes
      inside otherwise-confident regions. Kernel size relative to image
      size (`max(3, min(h,w)//200)`), matching the existing repo's
      bbox/frame-relative sizing convention rather than a fixed pixel
      constant.
- [ ] **3.4** `save_filtered_depth_debug(...)`: side-by-side raw depth /
      confidence heatmap / filtered depth per frame, for the `debug/`
      output tree (Phase 7).
- [ ] **3.5** Tests (no GPU): synthetic confidence map with a known
      high-confidence disc on a low-confidence background; assert
      percentile and absolute modes both recover the disc; assert
      `min_valid_ratio` correctly flags an all-low-confidence frame as
      rejected; assert erosion shrinks the kept region.

**Default values to test first (explicitly starting points, not final)**:
`mode="percentile"`, `percentile=60`, `min_valid_ratio=0.15`. Cross-check
against the reference absolute default (`5.0`) on real phoenix01 frames in
Phase 9 — if the percentile-60 and absolute-5.0 modes disagree wildly on
which pixels survive, that's a signal the confidence distribution on your
actual data doesn't match whatever distribution the official demo was tuned
against, and the default needs retuning before Phase 4, not after.

---

## Phase 4 — Path B1 TSDF fusion

New file `vggt_fusion.py`:

```python
VGGT_DEFAULTS = {   # job params dict overrides these, same pattern as
                     # ctx.tier / params["surface"] / params["target_size_mm"]
                     # elsewhere in reconstruction_pipeline.py — no new YAML
                     # config loader; this repo has no config-file convention
                     # to match, and adding one for a handful of scalars is
                     # exactly the kind of unrequested infrastructure to skip
    "checkpoint": "facebook/VGGT-1B-Commercial",
    "precision": "auto",
    "max_frames": 50,              # overridden by the Phase 0.5 VRAM sweep result
    "confidence_mode": "percentile",
    "confidence_percentile": 60.0,
    "min_valid_ratio": 0.15,
    "voxel_length": None,          # None = auto-estimate, see 4.3
    "sdf_trunc_multiplier": 4.0,
    "depth_trunc": None,           # None = auto-estimate, see 4.3
}
```

- [ ] **4.1** `to_o3d_rgbd_or_depth(depth: np.ndarray) ->
      o3d.geometry.Image`: `o3d.geometry.Image(depth.astype(np.float32))`.
      `color_type=NoColor` per the brief — VGGT's images are available for
      a later vertex-color pass (mirrors `_vertex_color_fallback` in the
      COLMAP path) but color isn't part of the TSDF geometry integration
      itself.
- [ ] **4.2** `integrate_tsdf(depths, confidences, extrinsics, intrinsics,
      image_hw, cfg=VGGT_DEFAULTS) -> tuple[o3d.geometry.TriangleMesh,
      dict]`:
      ```python
      volume = o3d.pipelines.integration.ScalableTSDFVolume(
          voxel_length=voxel_length, sdf_trunc=sdf_trunc,
          color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
      n_integrated = 0
      for depth, conf, extr, intr in zip(depths, confidences, extrinsics, intrinsics):
          filtered, valid, stats = filter_depth(depth, conf, conf_cfg)
          if stats.get("frame_rejected"):
              continue
          o3d_depth = to_o3d_rgbd_or_depth(filtered)
          o3d_intr = vggt_intrinsics_to_o3d(intr, image_hw[1], image_hw[0])
          o3d_extr = world_to_camera_for_open3d(extr)
          volume.integrate(o3d_depth, o3d_intr, o3d_extr)
          n_integrated += 1
      mesh = volume.extract_triangle_mesh()
      mesh.compute_vertex_normals()
      return mesh, {"n_integrated": n_integrated, "n_total": len(depths)}
      ```
      Reject the whole stage (raise, mirroring `StageError("E403", ...)`'s
      "empty Poisson output" pattern in `generate_mesh`) if `n_integrated <
      0.5 * n_total` or `len(mesh.triangles) == 0` — same
      degradation-vs-failure philosophy the COLMAP path already uses.
- [ ] **4.3** Auto voxel size / depth trunc from data, not a guess: compute
      the scene bounding-box diagonal from the (optional) unprojected point
      maps (`unproject_depth_map_to_point_map` on a *subsample* of
      high-confidence frames — reuse the real VGGT utility, per 2.6), or if
      point maps weren't emitted, from the filtered depth values' own
      range times the camera baseline spread. `voxel_length = diag / 512`
      (a fixed target resolution in voxels-per-diagonal, same spirit as
      `_poisson_depth_for`'s data-adaptive octree depth in
      `reconstruction_pipeline.py:596` — cite and mirror that function's
      reasoning rather than inventing a new heuristic from scratch).
      `sdf_trunc = voxel_length * cfg["sdf_trunc_multiplier"]`.
      `depth_trunc` = the 99th percentile of all filtered depth values
      across integrated frames (clips far-background outliers without a
      magic constant).
- [ ] **4.4** Frame rejection is already wired through `filter_depth`'s
      `frame_rejected` flag (4.2) — no separate mechanism needed.
- [ ] **4.5** Debug exports: write the raw TSDF mesh
      (`mesh/raw_tsdf_mesh_vggt.ply`) and a point-cloud-only view for visual
      QA before any cleanup touches it (Phase 5 mutates in place).

**Acceptance criteria for Phase 4**: running against phoenix01's real
frames produces a non-empty mesh with `n_integrated / n_total >= 0.5`, and
the raw TSDF mesh visually resembles a phoenix figurine when opened in
`render_glb.py` (reuse that existing tool for the visual check, don't write
a new viewer).

---

## Phase 5 — Mesh cleanup and STL export

**Reuse over rebuild** — the COLMAP path's cleanup ladder in
`reconstruction_pipeline.py` is already exactly what the brief asks for
(steps 1-11), it's just currently coupled to `ctx.job_dir`-fixed paths
inside stage functions rather than exposed as pure `mesh -> mesh`
functions. Two small, behavior-preserving refactors make it shareable — no
new cleanup code needs to be written:

- [ ] **5.1** **Shared change #1** (sanctioned per the brief's "unless an
      integration point explicitly requires it"): extract the repair
      sequence currently inline in `fill_holes(ctx)`
      (`reconstruction_pipeline.py:869-900`: `trimesh.repair.fill_holes` →
      guarded `pymeshfix.MeshFix` → `trimesh.smoothing.filter_taubin` →
      `trimesh.repair.fix_normals`) into a pure function:
      ```python
      def _seal_mesh(m: "trimesh.Trimesh", taubin_iters: int = 8) -> "trimesh.Trimesh":
          ...  # exact existing logic, verbatim, just no ctx/job_dir reads/writes
      ```
      `fill_holes(ctx)` becomes a 4-line wrapper that loads, calls
      `_seal_mesh`, writes `repair_report.json`, exports. **Zero behavior
      change** — `test_gates.py::test_stl_repair_ladder` and
      `test_stl_normalization` already assert the exact output shape/state
      of this ladder, so this refactor is verified by tests that already
      exist; run them before and after to confirm byte-for-byte-equivalent
      decisions. `vggt_fusion.py`'s cleanup step calls `_seal_mesh` directly.
- [ ] **5.2** **Shared change #2**: parameterize `_export_stl` (currently
      `_export_stl(ctx, exports)`, hardcoded to read
      `ctx.job_dir/"mesh"/"export.ply"` and write `exports/"model.stl"`) to
      `_export_stl(ctx, exports, mesh_path: Path | None = None, out_name:
      str = "model.stl")`, defaulting `mesh_path` to the current hardcoded
      path when `None`. Existing call site
      (`generate_exports`:`_export_stl(ctx, exports)`) and existing test
      call sites (`test_gates.py`: `_export_stl(ctx, exports)`) are
      positional-2-arg calls — both keep working unchanged. The VGGT worker
      calls `_export_stl(ctx, exports, mesh_path=job_dir/"mesh"/
      "export_vggt.ply", out_name="model_vggt.stl")` — this gets the
      **entire** existing STL gate (degenerate-face removal, watertight
      repair ladder, `_print_transform`, `_printability`,
      self-intersection check under 150k tris) for free, with no
      duplicated logic.
- [ ] **5.3** VGGT-specific cleanup sequence in `vggt_fusion.py` /
      `vggt_worker.py`, calling only functions that already exist and are
      already generic (no further refactor needed for these — verify by
      reading signatures, they don't touch `ctx`):
      1. `m.remove_unreferenced_vertices()`, `m.update_faces(m.nondegenerate_faces())`,
         `m.update_faces(m.unique_faces())` — inline trimesh calls, same
         three lines already used verbatim in `clean_mesh(ctx)`
         (`:664-673`); don't import `clean_mesh` itself since it's
         path-coupled, just copy these three stdlib-trimesh calls (they're
         one line each, not worth a shared function).
      2. Largest-component keep, copied from `remove_artifacts`'s pattern
         (`:848-861`): `trimesh.graph.connected_components(edges=
         m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)`, keep
         largest + any component ≥2% of its area, **with the same
         over-removal guard** (`kept_area >= 0.60 * m.area` or skip and
         warn) — a TSDF mesh from a clean orbit capture should have far
         fewer floaters than a noisy Poisson mesh, but the guard costs
         nothing to keep.
      3. `_seal_mesh(m)` (5.1).
      4. Decimation: reuse `_export_tri_target(tm, base)` as-is (already a
         pure function, `:903-917`) for an adaptive target, then
         `o3d`'s `simplify_quadric_decimation` exactly as `decimate_mesh`
         already does it. **Skip `_transfer_highpoly_detail`/Track B detail
         transfer for v1** — that mechanism's entire justification
         (`reconstruction_pipeline.py:933-941`) is recovering detail that
         Poisson-then-decimate loses; a direct TSDF-marching-cubes mesh
         doesn't go through that same lossy path, so there's no
         demonstrated need yet. Add it later only if a before/after
         `probe_mesh.py` comparison on a real capture shows quadric
         decimation measurably softening the VGGT mesh.
      5. `_export_stl(ctx, exports, mesh_path=..., out_name="model_vggt.stl")`
         (5.2) — steps watertightness/manifoldness/self-intersection/export
         all come from this one call.
- [ ] **5.4** Intermediate debug export: `mesh/object_vggt_precleanup.ply`
      before component-filtering/sealing (mirrors the COLMAP path's staged
      `raw_highpoly → clean_highpoly → object_highpoly → filled_highpoly`
      naming so a human comparing the two pipelines' `mesh/` folders can
      follow along).

**What NOT to do**: don't reimplement hole-filling, don't add a second
MeshFix invocation with different parameters "for VGGT," don't write a new
self-intersection checker. `_seal_mesh` + `_export_stl` already encode every
required/optional cleanup distinction the brief asks for.

**Acceptance criteria for Phase 5**: `model_vggt.stl` exists, passes the
same watertight/winding/self-intersection checks `_printability` already
reports for the COLMAP path, and `probe_mesh.py` runs against it without
modification (it's a generic mesh-file tool, confirmed by reading its
source — `probe_mesh.py:1-47` takes any `.stl`/`.ply` path as `sys.argv`).

---

## Phase 6 — Scale correction

**Confirmed via 5.2/design-doc review: nothing to inspect, there is no
existing reference-object or calibration logic to reuse.** Building this
from scratch is real, in-scope work, not a refinement.

New file `vggt_scale.py`:

- [ ] **6.1** Method A (primary, matches the brief's "two selected 3D
      points with a known real-world distance"): a small offline tool, not
      an interactive UI (no existing UI layer in this repo to hang a picker
      off of — a debug PLY/GLB opened in any point-cloud viewer, e.g. the
      exported `mesh/raw_tsdf_mesh_vggt.ply` in MeshLab/CloudCompare, or
      `render_glb.py`'s output as a visual reference, is enough to read off
      two vertex indices or approximate coordinates):
      ```bash
      python vggt_scale.py --job-dir jobs/<id> \
        --point-a 0.12,0.44,-0.03 --point-b 0.51,0.40,-0.02 \
        --distance-mm 152.4
      ```
      ```python
      def compute_scale(point_a: np.ndarray, point_b: np.ndarray,
                         known_distance_mm: float) -> float:
          reconstructed_distance = float(np.linalg.norm(point_a - point_b))
          return known_distance_mm / reconstructed_distance   # scale_factor
      ```
      Writes `metadata/scale_calibration.json`:
      `{"method": "two_point", "point_a": [...], "point_b": [...],
      "known_distance_mm": ..., "reconstructed_distance": ...,
      "scale_factor": ...}`.
- [ ] **6.2** Method B (fallback when no measurement is supplied): current
      behavior, unchanged — `params["target_size_mm"]` normalizes the
      longest bbox dimension to a guessed size, exactly as `_print_transform`
      already does for the COLMAP path. `scale_calibration.json` records
      `{"method": "arbitrary_target_size", "target_size_mm": ...}` so every
      downstream report can distinguish a *measured* STL from a *guessed*
      one — this distinction doesn't exist anywhere in the current
      `quality.json` schema and should be added for both paths, not just
      VGGT (small, additive change to `generate_quality_report`, doesn't
      change any scored value, safe to add).
- [ ] **6.3** Application point — **no change to `_print_transform`
      needed**: when Method A produced a `scale_factor`, apply it directly
      to the mesh's vertices once, right after Phase 4's TSDF extraction and
      before Phase 5 cleanup (cleanup thresholds like `_seal_mesh`'s
      implicit tolerances and `_transfer_highpoly_detail`'s `0.005 * diag`
      cap, if ever re-enabled, are bbox-diagonal-relative, so scale-then-clean
      and clean-then-scale are equivalent — doing it first means every
      debug artifact downstream is already in true mm, which makes visual
      QA in Phase 9 easier). Then compute the mesh's own longest dimension
      in millimeters (`max(m.extents)` — now meaningful, since vertices are
      genuinely scaled) and pass **that exact value** as
      `params["target_size_mm"]` into `_print_transform` (5.2/Phase 7) —
      its rescale step becomes a no-op (`scale ≈ 1.0`) rather than needing a
      third code path. This is the one-line integration: no new parameter,
      no new branch in shared code, just pass a measured number instead of
      a guessed one into the exact function that already exists.
- [ ] **6.4** Method C (documented, not built): a physical fiducial (ArUco
      marker via `cv2.aruco`, already have `opencv-python-headless` pinned)
      placed in the capture, auto-detected in one or more frames, would
      remove the manual-picking step entirely and is the more product-ready
      long-term answer. **Don't build it now** — neither reference capture
      on disk (`phoenix01`, `img1929`) has a marker in frame, so there's
      nothing to test it against yet, and it adds a capture-protocol
      requirement (users must place a marker) that's a product decision,
      not an engineering one. Revisit once a capture guideline exists that
      asks users to include a known-size object.
- [ ] **6.5** Validation test: synthetic — build a trimesh box of known
      real-world-equivalent dimensions, scale it by a known arbitrary
      factor (simulating VGGT's arbitrary SfM-like scale), run `6.1`'s
      `compute_scale` against two of its corners with the known true
      distance, assert recovered `scale_factor` un-does the arbitrary
      scaling to within float tolerance, and assert the final `max(extents)`
      after 6.3's flow matches the box's true known dimension.

**Acceptance criteria for Phase 6**: `test_vggt_scale.py`'s synthetic test
passes; `scale_calibration.json` correctly distinguishes measured vs.
guessed scale; `_print_transform` requires zero code changes.

---

## Phase 7 — Integrate as a worker

- **Worker name**: `vggt` (job report field `pipeline: "colmap" |
  "vggt"`, new — doesn't exist today since there's only ever been one
  pipeline).
- **New file `vggt_worker.py`** (pure Python, imports `vggt_infer`,
  `vggt_cameras`, `vggt_confidence`, `vggt_fusion`, `vggt_scale`, and from
  `reconstruction_pipeline`: `Ctx`, `StageError`, `jwrite`, `_seal_mesh`
  (new, 5.1), `_export_stl` (parameterized, 5.2), `_print_transform`,
  `_printability`). One entry point:
  ```python
  def run_vggt_job(job_dir: Path, params: dict) -> dict
  ```
  **Precondition, enforced by an early check, not a comment**: raises
  `StageError("E701", "Run the standard scan first — VGGT reconstruction
  needs the selected frames from an existing job.")` if
  `job_dir/"selected_frames"/"normalized"` doesn't exist. This is the
  concrete mechanism for "accepts the orbit frames already produced by my
  existing pipeline" and "reuse shared frame-selection code" — a VGGT job
  is always a *second pass* over a `job_dir` that already went through
  `ValidateInput` → `NormalizeImages` at minimum (and ideally
  `GenerateMasks`, for 3.2's mask reuse). It does not re-implement or call
  those stages; it reads their output directory directly.
- **New error codes** (extend the design doc's §15 table, same numbering
  scheme — `E7xx` is unused): `E701` (precondition above), `E702` (all
  frames confidence-rejected / `n_integrated == 0`, mirrors `E403`'s "empty
  Poisson output" framing), `E703` (STL gate failed — reuses `_export_stl`'s
  existing "return None, report" contract, badge not job-failure, same
  philosophy as `E602`).
- **Job schema addition**: extend the `params` dict `pipeline_modal.py`'s
  `process_job` already threads through — add `"run_vggt": bool = False`
  and `"vggt": {...VGGT_DEFAULTS overrides...}` and `"scale_ref": {"point_a":
  [...], "point_b": [...], "distance_mm": ...} | None`. Doesn't touch the
  existing `tier`/`surface`/`target_size_mm` keys the COLMAP path reads.
- **Output layout** — namespaced within the *same* `job_dir`, not a
  parallel job tree (this is what "coexist with COLMAP" means concretely:
  one `job_id`, one `jobs/{id}/` directory, both pipelines write into it
  without colliding on filenames):
  ```
  jobs/{job_id}/
    mesh/object_vggt_precleanup.ply
    mesh/export_vggt.ply
    mesh/raw_tsdf_mesh_vggt.ply
    exports/model_vggt.stl
    exports/model_vggt.ply          # dense-equivalent point cloud, VGGT's own
    metadata/scale_calibration.json
    metadata/vggt_cameras.json       # extrinsics/intrinsics, debug
    reports/quality_vggt.json        # separate from quality.json — different
                                      # scoring dimensions, don't force VGGT
                                      # into the COLMAP §11 rubric (its "texture"
                                      # and "alignment" dimensions don't map)
    debug/vggt/confidence_masks/
    debug/vggt/filtered_depths/
    debug/vggt/reprojection_checks/
  ```
- **Progress/logging**: reuse `Ctx` (`reconstruction_pipeline.py:89`)
  directly — it's already generic (`job_dir`, `params`, `.d()`, `.warn()`,
  `jwrite`), instantiate a second `Ctx` for the VGGT sub-run rather than
  inventing a new progress-tracking class. Stage names for the `PROGRESS`/
  `USER_LABELS` dicts: `"VGGTInference"`, `"FilterConfidence"`,
  `"TSDFFusion"`, `"CleanMeshVGGT"`, `"ExportSTLVGGT"` — small additive
  entries in those two dicts, doesn't change any existing key's value.
- **GPU cleanup / model caching**: load the VGGT model once per Modal
  container (module-level cache in `vggt_worker.py`, same idea as the
  existing image's baked-in rembg session in `generate_masks`), release
  with `torch.cuda.empty_cache()` after the last frame's inference, before
  the (CPU-only) TSDF/cleanup stages run — frees VRAM for any COLMAP job
  that might run in the same container class later if the two are ever
  scheduled on shared infrastructure.
- **Retry/degrade**: same ladder shape as `_degrade` (`:1474`) — on a
  transient failure (OOM during inference), halve `max_frames` and retry
  once, mirroring the existing `max_attempts = 2` pattern in `run_job`
  (`:1519`).
- **Cancellation**: none exists anywhere in the current codebase (Modal
  functions run to completion or timeout; no cancel plumbing in
  `pipeline_modal.py`) — don't add it here either, out of scope and not
  requested by anything except the brief's checklist template.
- **Failure messages**: same `StageError(code, user_message, dev, transient)`
  contract as the COLMAP path — reuse the class directly, don't invent a
  parallel error type.
- **Modal wiring**: add `run_vggt_job` as a **new function in the existing
  `pipeline_modal.py` app** (`app = modal.App("photo3d-pipeline")`,
  imports `vggt_worker` the same way it already does
  `.add_local_python_source("reconstruction_pipeline")` /
  `.add_local_python_source("render_glb")` — add
  `.add_local_python_source("vggt_worker")` and the sibling new files),
  sharing the one `photo3d-jobs` volume and one `job_id` namespace, plus
  the new `vggt-models` volume (0.3) and `hf-vggt` secret (0.2) attached
  only to this function — not to `process_job`, so the COLMAP path's image
  and secrets are completely untouched.

**Acceptance criteria for Phase 7**: `modal run pipeline_modal.py --input
video.mp4 --run-vggt` (or a separate `vggt run` entrypoint, your call on
CLI ergonomics) produces both `exports/model.stl` (COLMAP) and
`exports/model_vggt.stl` (VGGT) in the same `outputs/{job_id}/` download,
and re-running the existing `test_gates.py` unmodified still passes 15/15 —
proof the COLMAP path is untouched.

---

## Phase 8 — Evaluate Path B2

**Recommendation: do not build B2 now.**

| | B1 (this plan) | B2 (VGGT → COLMAP/nerfstudio export → `ns-export tsdf`) |
|---|---|---|
| New dependencies | torch, torchvision, huggingface_hub, einops, vggt (5 packages, all already needed for B1 too) | everything B1 needs **plus** nerfstudio + its transitive tree (gsplat/tiny-cuda-nn native builds, its own CLI/project-structure opinions) |
| Pose conversion complexity | ~4 small, independently-testable functions in `vggt_cameras.py` (Phase 2) | VGGT already ships `demo_colmap.py`'s `batch_np_matrix_to_pycolmap_wo_track` for exactly this — so the export step itself is close to free — **but** you still need Phase 2's conversion knowledge to trust the exported cameras, so B2 doesn't remove that work, it just relocates where it's spent |
| Depth-format compatibility | Direct: VGGT depth → Open3D depth image, one dtype cast | Indirect: depth would need to round-trip through however `ns-export tsdf` expects RGBD input, which is nerfstudio's `Cameras`/dataparser format, not a documented direct depth-map API |
| Maintenance burden | This repo already has zero nerfstudio experience/tooling; every future VGGT-path bug is debugged in 4 small files you wrote | Every future bug crosses into a large third-party framework's abstractions — the exact failure mode this repo's own history warns about (`pipeline_modal.py`'s comments: unpinned OpenMVS/CGAL/VCG versions "cost a night," twice) |
| CLI orchestration | One more Modal function, same app | A second CLI tool (`ns-export`) to shell out to and pin, on top of the Modal function |
| Debuggability | Every intermediate (depth, confidence, TSDF mesh) is a numpy array or `.ply` you already have tools for (`probe_mesh.py`, `render_glb.py`) | nerfstudio's internal representations aren't things this repo's existing debug tooling understands |
| Mesh quality | Open3D marching-cubes over the TSDF | `ns-export tsdf` also runs marching-cubes over a TSDF internally — **no expected quality difference**, same algorithm family |
| Licensing | `facebook/VGGT-1B-Commercial` only | Same, plus nerfstudio (Apache-2.0, fine) plus whatever its splat/NeRF deps pull in — more surface area to audit |

B2's only real theoretical advantage — "avoid writing pose/depth glue
code" — doesn't hold up: VGGT's own `demo_colmap.py` shows the "hard part"
(pose encoding → extrinsic/intrinsic, depth → point map) is ~3 function
calls into VGGT's own utilities either way. B2 doesn't remove that work, it
just adds nerfstudio as a second large framework this repo would need to
pin, understand, and debug, for a mesh-extraction algorithm (TSDF +
marching cubes) that Open3D already provides directly.

**Reconsider B2 if**: a future need arises for nerfstudio-specific
downstream features (interactive NeRF/splat viewing, `ns-render` camera
paths) *for reasons unrelated to this STL-export goal* — at that point
exporting VGGT poses to `transforms.json` becomes worth it because you get
those other features, not because it fuses depth better.

---

## Phase 9 — Testing matrix

Fixtures — **use what's on disk, don't recompute**, per your own
instruction. `outputs/phoenix01-full/phoenix01/` has the full intermediate
tree (100 frames in `selected_frames/normalized/`, `masks/` from rembg,
`dense/fused.ply` COLMAP point cloud, `sfm/sparse/0` COLMAP cameras) and
`outputs/img1929/` has a second real, complete reference job. These two
cover "simple real object with strong texture" (phoenix figurine) and a
second real object (sneaker) already scored 100/100 by the COLMAP path —
use its `quality.json` metrics as a rough textured-quality upper bound
without expecting VGGT to match it (different metric families, see Phase
7's `quality_vggt.json` note).

| # | Case | Input | Expected behavior | Metrics | Pass/fail |
|---|---|---|---|---|---|
| 1 | Real textured object | phoenix01, 40 frames | Mesh resembles figurine, STL watertight | tris, components, watertight, `probe_mesh.py` roughness | watertight=true, components=1 |
| 2 | Second real object | img1929, 40 frames | Same | same | watertight=true |
| 3 | Frame count sweep | phoenix01 @ {10,20,40,60,100} | VRAM scales with count (Phase 0.5); quality degrades gracefully below some N | peak VRAM, wall time, valid-depth % | no OOM crash below the chosen production default |
| 4 | Low-confidence-heavy | phoenix01 frames re-encoded at low JPEG quality (synthetic degradation) | More frames rejected via `min_valid_ratio`, warning emitted, job still completes if ≥50% integrate | `n_integrated`/`n_total` | job doesn't hard-fail unless <50% integrate |
| 5 | Incomplete orbit | phoenix01, drop frames from one 90° arc | Gap visible as a hole/thin region in that arc; `_seal_mesh` seals it without inventing major new geometry | boundary loop count pre/post seal, `probe_mesh.py` wave_amp in the sealed region | watertight after seal; no silent large-volume fabrication (compare `volume_mm3` before/after seal, flag if seal changes volume >X%) |
| 6 | Mixed resolution | phoenix01 originals (mixed sizes) vs normalized (uniform) | Since VGGT force-resizes to 518² anyway (Phase 0.5), mixed source resolution should be a non-issue — this test exists to *prove* that, not because it's expected to fail | reprojection check (2.5) still passes on both | pixel-alignment tolerance unchanged across the two input sets |
| 7 | Reversed/scrambled frame order | phoenix01 frames shuffled | VGGT's aggregator is not required to assume a specific order (unlike COLMAP's `sequential_matcher --overlap 10`, which explicitly does) — confirm this empirically, since it's a real architectural difference worth knowing before relying on it | pose_validation (2.4) ring-fit residual, reprojection check | comparable mesh quality to ordered input, or a documented finding that it isn't |
| 8 | One bad camera pose | inject one frame with an out-of-distribution image (e.g. a solid color) into an otherwise good set | That frame's confidence should be near-uniform/low across the board → 3.1's per-frame rejection should drop it | `frame_rejected` flag on that frame, final mesh unaffected | bad frame excluded, no visible artifact from it in final mesh |
| 9 | OOM behavior | push frame count deliberately past Phase 0.5's measured ceiling | `_degrade`-style ladder (Phase 7) halves `max_frames` and retries once, or fails with a clear `E9xx`-style message — not a bare CUDA OOM traceback surfaced to the job report | job status, error message clarity | no raw traceback in `quality_vggt.json`'s user-facing fields |
| 10 | No scale reference supplied | any real job, `scale_ref: None` | Falls back to Method B (Phase 6.2), `scale_calibration.json` correctly tagged `"arbitrary_target_size"` | scale method field | correct tagging, no crash |
| 11 | Scale reference supplied | any real job, real `point_a`/`point_b`/`distance_mm` | `max(extents)` after Phase 6.3 matches the known measurement | dims_mm vs. known truth | within a tolerance you set after seeing real point-picking precision (this is a manual-input method — expect picking error, not zero error) |

**Always collect**: runtime, peak VRAM, valid-depth % (from
`filter_depth`'s stats), `n_integrated`, triangle count, connected
components, watertight/winding/self-intersecting (all free from
`_printability`, reused as-is), bbox dims before/after Phase 6 scaling.
**Skipped from the brief's list, with reason**: "thin geometry," "concave
object," "reflective object," "low-texture object" test cases need
*different* source captures than what's on disk (phoenix/sneaker aren't
representative of those failure modes) — don't fabricate synthetic
stand-ins for these, they'd test the synthetic stand-in's properties, not
the real failure mode. Capture or acquire real examples of each before
writing that test, or explicitly mark it "not yet tested" in whatever
report Phase 9 produces.

---

## Phase 10 — Recommended execution order

| # | Task | Difficulty | Main risk | Depends on | Definition of done |
|---|---|---|---|---|---|
| 1 | HF gate application + Modal secret (0.1-0.2) | Low | Approval delay is out of your control — start this literally first, in parallel with everything else | none | token stored, `huggingface_hub.login()` succeeds in a throwaway Modal function |
| 2 | Pinned image + smoke test (0.3-0.6) | Low | Torch/CUDA/Open3D version conflict inside one container | 1 (for the real checkpoint) but the import-smoke-test half can start immediately with the non-commercial checkpoint for wiring purposes only, never for real inference | `torch.cuda.is_available()==True`, open3d imports, model loads |
| 3 | VRAM sweep at real frame counts (0.5, mirrors `depth_pro_benchmark_modal.py`'s `--counts`) | Medium | Might reveal 100 frames is completely infeasible on L4, forcing a rethink of the production default | 2 | a number: "N frames fits in 24GB with M GB headroom" for N ∈ {10,20,40,60,100} |
| 4 | `vggt_infer.py` + `vggt_infer_modal.py`, shape/finite tests (Phase 1) | Medium | `load_and_preprocess_images_square`'s exact padding behavior — get this wrong and everything downstream is subtly misaligned | 2 | Phase 1 acceptance criteria met on 10 real phoenix01 frames |
| 5 | `vggt_cameras.py` + reprojection check against COLMAP's own solve on the same frame (Phase 2) | **High** — this is the single riskiest assumption in the whole plan | Convention mismatch (world-to-camera vs camera-to-world, or an unexpected axis flip) silently corrupts every downstream frame; the README's "OpenCV convention" claim is a strong prior but Phase 2.5 is the only real proof | 4 | 2.5's reprojection check lands within a self-defined tolerance; 2.6 synthetic test passes exactly |
| 6 | `vggt_confidence.py` + synthetic tests (Phase 3) | Low | Percentile-60 default may not match the reference absolute-5.0 default's behavior on real data | 4 | 3.5 tests pass; a documented comparison of percentile-60 vs. absolute-5.0 on one real phoenix01 frame |
| 7 | `vggt_fusion.py` TSDF integration (Phase 4) | Medium | Voxel size/depth truncation auto-estimation producing a degenerate (too coarse/fine) mesh | 5, 6 | non-empty mesh, visually recognizable via `render_glb.py`, `n_integrated/n_total >= 0.5` on phoenix01 |
| 8 | `_seal_mesh` extraction + `_export_stl` parameterization (Phase 5.1-5.2) | Low | Regression in the existing COLMAP STL gate | none (can happen any time before step 9, in parallel with 4-7) | `test_gates.py` still 15/15 after the refactor, byte-identical decisions on the two reference jobs |
| 9 | VGGT cleanup sequence + STL export (Phase 5.3-5.4) | Low | — mostly wiring, the hard cleanup logic already exists | 7, 8 | `model_vggt.stl` passes watertight/winding/self-intersection |
| 10 | `vggt_scale.py` (Phase 6) | Low | Manual point-picking precision — an accuracy ceiling, not a bug | 9 | 6.5 synthetic test passes |
| 11 | `vggt_worker.py` + Modal wiring into `pipeline_modal.py` (Phase 7) | Medium | Accidentally coupling the new function's image/secrets to the existing `process_job` function and breaking the COLMAP path | 9, 10 | Phase 7 acceptance criteria; COLMAP path's `test_gates.py` still fully green |
| 12 | Testing matrix execution (Phase 9) | Medium | Time cost of running #3's sweep across 11 scenarios | 11 | table in Phase 9 filled in with real numbers, not placeholders |

**Do not start Phase 7 (worker integration) before step 5's reprojection
check has actually run against real data.** Everything from Phase 4 onward
silently assumes Phase 2's coordinate convention is correct; building the
mesh-cleanup and worker-integration layers on top of an unverified
assumption is exactly the kind of wasted effort the brief asks this plan to
avoid.

---

## Decision

**Build B1. Do not build B2 (Phase 8 has the full reasoning). Proceed now**,
starting with task 1 (HF gate) in parallel with task 2 (image/smoke test),
**conditioned on** getting through task 5 (the reprojection check) before
committing to Phases 4-7 — that's the one point in this plan where "proceed
now" could still turn into "stop and reconsider the coordinate-convention
assumption."

**Five highest-risk assumptions, in order, that need validating before the
full worker exists**:

1. **VGGT's extrinsic convention actually matches Open3D/COLMAP's
   world-to-camera OpenCV convention with no axis flip**, as the README
   claims. High confidence from the citation, but it's a README sentence,
   not a unit test — Phase 2.5 is the only thing that actually proves it,
   and everything downstream depends on it being right.
2. **The print tier's 100-frame assumption does not transfer to VGGT** —
   VRAM scales with frame count, not resolution (resolution is fixed at
   518² by the model itself), and nobody has measured where this repo's
   actual L4 falls over. This could force a materially lower frame-count
   default than the COLMAP path uses, which in turn affects reconstruction
   completeness on wide/complex objects.
3. **`load_and_preprocess_images_square`'s exact padding/letterbox
   behavior** — if the intrinsic-correction math in Phase 2.3 doesn't
   exactly invert whatever this function does, every frame's depth
   integrates at a subtly wrong camera position, and the failure mode is
   "slightly blurry/doubled mesh," not a crash — the kind of bug that's
   expensive to notice and easy to ship.
4. **The commercial checkpoint's approval workflow timeline** — this is a
   people/process risk, not a technical one, but it gates literally
   everything else and is outside engineering control once submitted.
5. **Confidence-map calibration on this repo's actual capture style**
   (smartphone orbit video/photos of small objects) — the reference
   `conf_thres_value=5.0` and this plan's `percentile=60` default are both
   starting points inherited from a different reference distribution
   (VGGT's own demo data). If phoenix01/img1929's actual confidence
   distributions look nothing like whatever the official demo was tuned
   against, both defaults could be silently wrong in either direction
   (over- or under-filtering) until Phase 9's real-data comparison catches it.
