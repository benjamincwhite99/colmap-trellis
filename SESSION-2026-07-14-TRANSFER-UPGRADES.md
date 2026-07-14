# Session 2026-07-14 — Hybrid detail-transfer upgrades (registration, source decoupling, subdivision, gated filtering)

Follow-up to `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md` Part 3 and `UPGRADES.md`.
Premise of this session: before adding any new mechanism, find where the
existing hybrid path was *discarding measured detail it already had*. Four
such places were found in `colmap_detail_transfer.py` + the production
`_transfer_highpoly_detail` machinery it copies; all four were fixed and
validated on real phoenix01-full data (print-tier COLMAP job + the local
sm_120 ReconViaGen base mesh from `SESSION-2026-07-12`), CPU-only, no GPU
spend. Every number below is from a real run on the WSL box, not estimated.

## TL;DR — what changed in `colmap_detail_transfer.py`

| # | Waste found | Fix | Measured effect |
|---|---|---|---|
| 1 | ICP never estimated scale; bbox-diagonal normalization is not a scale match (the generative bbox ≠ measured bbox) | ICP ladder: point-to-point **with scale** → point-to-plane 0.02 → point-to-plane 0.008, on area-uniform samples (not raw vertices) | **A real 4.0% scale error was found and corrected** (`icp_scale_correction` 0.9598). Accept coverage 0.47→0.52, post-transfer residual p50 0.00084→0.00068 vs the no-scale ladder. Baseline single-stage p2p rmse 0.0106 → fine-stage rmse 0.0042 |
| 2 | Detail source was the decimated `mesh/export.ply` (chosen for PCA robustness after the debris incident) — the exact mesh whose decimation loss the transfer exists to undo | `--align-mesh` decouples roles: **register** with clean `mesh/export.ply`, **transfer** from full-res `mesh/object_highpoly.ply` (2.16M faces, same COLMAP frame) | Costs nothing (accept 0.512 vs 0.516 with the decimated source) and the transfer now pulls from the true pre-decimation measured surface |
| 3 | Transfer displaced only the ReconViaGen mesh's own ~197k vertices — a hard Nyquist ceiling no source density can push through (why the print-tier re-run only moved coverage 0.46→0.61) | `--subdivide 1` midpoint-subdivides the target before transfer (393k→1.57M tris) | Acceptance identical (0.513 vs 0.512) at 4× receiving resolution; runtime still minutes on CPU |
| 4 | `_smooth_offsets` (2-pass 1-ring averaging) low-passed exactly the frequencies just transferred, and the binary accept/reject cap left cliffs | 1-ring **median** filter (kills lone spikes exactly, keeps coherent detail at full strength) + **normal-compatibility gate** (`--normal-cos 0.5`) + **acceptance-mask feathering** (`--feather-passes 4`) | Synthetic check: isolated spike 1.0→0.0 and coherent bump kept at 0.5 under median, vs 0.167 residue and bump halved to 0.25 under the old averaging. Normal gate exposed that **21% of all vertices geometry-accept onto the far side of thin features** (antiparallel normals) — matches the old path silently accepted and partially cancelled |

Also: output is now sealed via `vggt_mesh_export._seal_mesh_vggt(taubin_iters=0)`
(repair without the detail-destroying Taubin pass) and exported through
trimesh; `--no-icp-scale` exists for ablation.

## The normal-gate finding (worth internalizing)

With geometry gates alone (|s| ≤ cap, dist ≤ 2·cap), the dot between source
face normal and target vertex normal at accepted correspondences is strongly
bimodal on phoenix01: p10 = −0.92, p50 = +0.36, p90 = +0.97. Both meshes are
individually winding-consistent — the negative mode is **real far-side
matching on thin features** (feathers/wing edges) plus regions where the
generative surface sits between COLMAP's two sides of a thin sheet. Those
correspondences would pinch thin geometry if applied. The old path accepted
them and relied on offset averaging to partially cancel them; the gate
rejects them explicitly. Consequence: honest unambiguous-measurement coverage
on this object is ~0.23–0.38 (cap 0.005–0.015), not the baseline's headline
0.61 — that number was inflated by averaging-spread, mixed-sign residue, and
scale-misregistration compensation.

## Boundary-cliff lesson (first subdivided runs looked crumbled)

Binary accept/reject + subdivision rendered as chipped silhouettes and dark
pitted patches: an accepted vertex can sit a full cap away from its rejected
neighbor, and at 4× vertex density those cliffs dominate shading. The
production path never saw this only because its blanket averaging feathered
everything (destroying detail along the way). Fix: diffuse the 0/1
**acceptance mask** (4 passes) and multiply the offsets by it — interior
detail stays full-strength, boundaries ramp to zero. Do not judge any
transfer run without a shaded clay render (`clay_compare.py` pattern —
`render_glb.py` is flat-shaded and blind to bare-geometry detail).

## Registration ablation (phoenix01-full, no extra gates, un-subdivided)

| run | config | accept | post-residual p50 (×diag) |
|---|---|---|---|
| baseline (old code) | single p2p ICP, no scale, vertex-sampled | "0.611 moved" (inflated, see above) | n/a |
| A2 | new ladder, scale OFF | 0.473 | 0.00084 |
| A1 | new ladder, scale ON | **0.516** | **0.00068** |
| B1 | A1 + full-res detail source | 0.512 | 0.00072 |
| B3 | B1 + subdivide 1 | 0.513 | 0.00073 |

## Frame-selection upgrade (both Modal drivers + `~/run_reconviagen_base.py`)

`select_frames_pose_aware()`: farthest-point sampling on the job's solved
COLMAP camera centers (`sfm/sparse/0_txt/images.txt`, already on disk for
every COLMAP-processed job), falling back to the old linspace when no solve
exists. On phoenix01-full's 117 solved poses, minimum pairwise camera spread
for 16 frames: **1.29 (pose FPS) vs 0.63 (linspace)** — the orbit speed
varied enough that temporal selection was clustering conditioning views, and
the generative model invents whatever the views don't cover. Zero GPU cost.

Also fixed: `reconviagen_refine_test_modal.py`'s `mesh_simplify` default was
still the UI's 0.95 ("delete 95% of faces", bug #10 in the hybrid doc) in
both the function signature and the entrypoint — now 0.0 in both. The local
runner `~/run_reconviagen_base.py` (WSL) got the same pose-aware selection
plus argv overrides (`job_id n_frames seed`); its old version is at
`~/run_reconviagen_base.py.bak-20260714`.

## Validated command (phoenix01-full)

```bash
cd '/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker/colmap-trellis'
PYTHONPATH='/mnt/c/Users/Ben/Desktop/3d Model Pipeline Worker' \
~/photo3d-pipeline/.venv/bin/python colmap_detail_transfer.py \
  ~/reconviagen-model.stl \
  ~/photo3d-pipeline/jobs/phoenix01-full/mesh/object_highpoly.ply \
  <out.stl> \
  --align-mesh ~/photo3d-pipeline/jobs/phoenix01-full/mesh/export.ply
```

Defaults now = the recommended config: subdivide 1, cap 0.005, normal-cos
0.5, median 1, feather 4, seal on, ICP scale on.

## Visual verdict (phoenix01-full, clay renders)

- Registration confirmed visually correct: the aligned full-res source
  (`*_colmap_aligned.ply`) overlays the v3 result in pose and proportions.
- v3 (feathered defaults) has clean silhouettes and visibly sharper feather/
  edge detail than the baseline. Watertight, 1.57M tris.
- v3's remaining rough/pitted patches (chest, front) were traced to the
  **measured source itself**: rendering the aligned `object_highpoly.ply`
  shows the same pitting in the same regions — glossy-surface MVS noise,
  faithfully transferred under the 0.5% cap, not a transfer artifact. On a
  matte object this term should be much smaller. The knob is
  `--smooth-passes` (mild post-median low-pass at 4× vertex density —
  `v3_soft` variant) or skipping transfer entirely (`surface=smooth`), which
  is the production pipeline's own position on this exact tradeoff.
- The wide cap (0.015) remains visually worse even with all new gates —
  deep craters where the generative and measured surfaces genuinely
  disagree. Keep 0.005; the flag stays for experiments.
- `v3_soft` (defaults + `--smooth-passes 2`) is the best all-around phoenix
  result: pitting tamed, silhouettes clean, wing/feather definition still
  clearly beyond the baseline. Note 2 averaging passes at the subdivided
  (4×) density is a much gentler low-pass than the baseline's 2 passes at
  coarse density — that's why it keeps detail the baseline lost.

## Final outputs

`outputs/phoenix01-hybrid-v3.stl` (detailed), `outputs/phoenix01-hybrid-
v3-soft.stl` (recommended for glossy objects), `outputs/phoenix01-hybrid-
v3-wide.stl` (reference only), `outputs/phoenix01-hybrid-v3_colmap_aligned.ply`
(registration QA), all watertight, 1.57M tris; Desktop copies of v3, v3-soft
and the clay comparison sheet (`phoenix01-hybrid-v3-compare.png`).

## Still open
- Sneaker (img1929) not re-run — its job data lives on the Modal volume, not
  the WSL box. Same command applies once a local copy exists.
- Non-rigid refinement (open item #5 in the hybrid doc) is the next rung: the
  4% scale fix was the rigid-misregistration win; residual *non-rigid*
  generative-vs-measured disagreement is now the dominant coverage limiter
  (the ~21% far-side/in-between matches).
- Licensing status of `Stable-X/vggt-object-v0-1` unchanged (still unresolved).
- See `STAGE-2-UPGRADES.md` for what's next beyond this transfer mechanism
  entirely — photometric refinement (OpenMVS RefineMesh), an automatic
  quality/rejection gate, non-rigid alignment (the item above, expanded), and
  capture-protocol changes.
