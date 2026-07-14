# Stage 2 Upgrades — beyond the detail-transfer rework

Written 2026-07-14, same day as `SESSION-2026-07-14-TRANSFER-UPGRADES.md` (which
fixed how much of the *already-measured* COLMAP detail survives the transfer into
ReconViaGen's mesh — registration scale, source/target decoupling, subdivision,
gated filtering). This doc is the next layer: sources of error the transfer
rework structurally cannot reach, plus the production-readiness gaps that block
turning this into the shipping pipeline (per the user's stated direction —
replacing `reconstruction_pipeline.py`'s COLMAP-only path, not just running the
hybrid path alongside it).

**Important distinction from every other doc in this repo**: everything below is
a *proposal*, not a validated finding. Nothing here has been run yet. Do not cite
any number in this doc as measured — validate each idea the same way every prior
experiment in this repo was validated (run on real phoenix01/img1929 data, render
a shaded clay comparison per `SESSION-2026-07-14-TRANSFER-UPGRADES.md`'s own
lesson, check watertightness) before trusting it.

## Priority order

| # | Idea | Effort | New deps | Why this order |
|---|---|---|---|---|
| 1 | OpenMVS RefineMesh round-trip | Medium | None (already installed) | Biggest untried lever; classical, no model/license risk |
| 2 | Held-out silhouette rejection gate | Low-Medium | None | Production blocker per README's own decision gate; also enables #3's seed selection |
| 3 | Non-rigid alignment | Medium-High | probreg or libigl/Open3D ARAP | Directly targets the 21% non-rigid-disagreement finding from 2026-07-14 |
| 4 | Capture protocol: polarization + matte spray + scale marker | Low (physical, not code) | None | Attacks the root cause of the phoenix's specular MVS noise instead of post-processing it; also solves metric scale |
| 5 | SfM front end: hloc (ALIKED/DISK + LightGlue) + GLOMAP | Medium-High | hloc, GLOMAP | Improves pose accuracy feeding every downstream stage; bigger lift, evaluate after 1-2 land |
| 6 | Surface-oriented Gaussian splatting (2DGS/GOF/PGSR) as a PatchMatch alternative | High | New training loop | Only worth it if #4 isn't viable for the product (users won't spray objects) |
| 7 | Generative-checkpoint upgrades (TRELLIS.2, Hi3DGen) | Watch, don't build | Unresolved licensing | `vggt-object-v0-1`'s license is still unresolved — don't add a second unresolved-license dependency on top of it |

---

## 1. OpenMVS RefineMesh round-trip

**What it is**: OpenMVS's variational photometric mesh refinement — moves mesh
vertices to maximize photo-consistency against the real source images and solved
COLMAP cameras. This is genuinely new measured evidence per-pixel, not a
re-derivation of anything already in the point cloud. Named as comparison
baseline #2 in `README.md`'s required benchmark list; never actually run against
any hybrid output.

**Why it matters now specifically**: the 2026-07-14 transfer rework's own honest
accounting is that only ~25-38% of vertices get a valid measured correspondence
(the normal-compatibility gate rejects the rest as ambiguous). RefineMesh doesn't
have that ceiling — it's a photo-consistency objective over the *whole* surface,
so it can add real detail in the ~65-75% the transfer gate correctly refuses to
touch.

**How to build it**:
1. `colmap_detail_transfer.py`'s `_register()` already produces the exact rigid
   transform between ReconViaGen's frame and COLMAP's frame (`T_total`). Apply
   its inverse to the hybrid output mesh to bring it into COLMAP's frame — the
   frame RefineMesh needs, since it works from COLMAP's own camera poses and
   undistorted images.
2. Export that transformed mesh in OpenMVS's expected format (`.mvs` project
   referencing the same `dense/workspace` scene RefineMesh has always run
   against for the production COLMAP path — see how `reconstruction_pipeline.py`
   invokes OpenMVS's texturing stage for the CLI-invocation pattern to mirror).
3. Run `OpenMVS/RefineMesh` with tight displacement bounds (start conservative —
   the generative mesh's topology/completeness is the asset being protected;
   RefineMesh should sculpt surface detail, not rewrite proportions). OpenMVS
   binaries are already at `/opt/openmvs/build/bin` on the WSL box per
   `[[photo3d-wsl-dev-loop]]` memory — must be on PATH.
4. Transform the refined mesh back into ReconViaGen's frame via the forward
   `T_total`.
5. Validate exactly like every other experiment: shaded clay render vs. the
   hybrid-transfer-only baseline, watertight check, and a volume/proportion
   sanity comparison (RefineMesh with loose bounds can drift geometry —
   `README.md`'s risk list flags exactly this failure mode for any mesh-fitting
   step).

**Risk**: displacement bounds too loose could let RefineMesh chase specular
highlights on the phoenix the same way COLMAP's own PatchMatch does — test on a
matte object (sneaker) first if available locally, same ordering logic as the
shape-from-shading proposal in `UPGRADES.md`.

---

## 2. Held-out silhouette rejection gate

**What it is**: render the final candidate mesh from solved COLMAP cameras that
were *not* used as ReconViaGen conditioning frames, compare the rendered
silhouette against that frame's rembg mask (already computed, already on disk),
score IoU. This is the "reliable automatic rejection of bad generations"
criterion `README.md`'s own production decision gate requires and nothing
currently implements.

**Why now**: this session made frame *selection* pose-aware, which improves the
input; it did nothing about detecting a *bad output* regardless of input
quality. ReconViaGen has confirmed seed-to-seed shape variance (documented in
`VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`) — a wrong interpretation on a bad seed
currently ships with no automatic check.

**How to build it**:
1. Offscreen render of the candidate mesh from a COLMAP camera pose — nvdiffrast
   is already a working dependency in the ReconViaGen environment (used for the
   Gaussian/texture-baking pass this repo's mesh-only path currently skips), or
   `pyrender`/`trimesh`'s own raytracing renderer for a simpler CPU-only version
   given this is a binary silhouette, not appearance.
2. Reserve 2-4 solved-but-not-selected frames per job specifically for this
   (pose-aware selection already knows the full solved camera list — held-out
   frames should be chosen for good angular coverage of regions the 16
   conditioning frames under-sample, not randomly).
3. IoU against the existing rembg mask for those frames. Threshold empirically
   on real data — don't pre-commit to a number before seeing the real
   distribution (same discipline the VGGT confidence-threshold work used).
4. This doubles as the multi-seed selector already flagged as open item #4 in
   `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`: generate N seeds, keep the one with
   best held-out IoU. Both are the same mechanism at different call sites.

**Risk**: a mesh can match silhouette while still being wrong on the *far* side
(the classic photo-hull ambiguity) — this gate catches gross misinterpretation,
not subtle backside hallucination. Worth stating explicitly in whatever
production documentation cites this gate, so it isn't oversold.

---

## 3. Non-rigid alignment

**What it is**: replace the current rigid (PCA + scale-estimating ICP) transform
with a non-rigid one — an embedded deformation graph with ARAP (as-rigid-as-
possible) stiffness regularization, or coherent point drift (CPD) — so the
COLMAP source mesh can locally bend to match the generative mesh's actual shape
before detail transfer, not just globally rotate/scale/translate.

**Why now specifically**: this is a direct, numbers-driven follow-on to
2026-07-14's finding. That session fixed the *rigid* registration error (a real
4% scale bug, now corrected) and, with that fixed, measured that **~21% of
vertices still fail the correspondence gate specifically because of shape
disagreement, not alignment** — the normal-compatibility test rejects far-
side/thin-feature matches that no rigid transform can fix, because they're not
a rigid-transform problem. This was open item #5 in
`VGGT-RECONVIAGEN-HYBRID-PIPELINE.md` before any of this was measured; the
2026-07-14 numbers promote it from "an idea" to "the largest remaining lever on
transfer coverage."

**How to build it**:
1. Start from the current rigid alignment (`_register()`'s output) as the
   non-rigid method's initialization — don't start non-rigid registration from
   scratch, the rigid stage already does the coarse work correctly.
2. `probreg` (Python CPD implementation) is the lower-effort path if a pure
   point-cloud-to-point-cloud deformation is enough. For a mesh-aware version
   that preserves the *target's* (ReconViaGen's) topology while deforming the
   *source* (COLMAP) to match it, an ARAP-regularized embedded deformation graph
   (Open3D has utilities for building one; libigl is the more complete
   reference implementation) keeps local rigidity so thin features don't
   collapse under the deformation.
3. After non-rigid deformation, re-run the existing `_transfer_detail()` gates
   unchanged — the normal-compatibility test and median filter are still
   correct safeguards, they should just pass far more vertices once the source
   and target actually agree in local shape.
4. Validate with the same before/after correspondence-acceptance-fraction and
   clay-render comparison used throughout `SESSION-2026-07-14-TRANSFER-UPGRADES.md`.

**Risk**: this is the one item on this list with real engineering complexity —
non-rigid registration can overfit and introduce non-physical local warping if
under-regularized, or barely improve over rigid if over-regularized. Expect
real tuning time, not a one-shot win.

---

## 4. Capture protocol: polarization, matte spray, scale marker

**What it is**: three physical (not software) capture-time changes that attack
error sources no amount of downstream processing can fully undo.

- **Cross-polarization**: a linear polarizer film over the capture's light
  source plus a CPL filter on the phone lens, rotated to extinction, removes
  specular highlights at the point of capture. This is the actual root cause of
  the phoenix's chest pitting that `SESSION-2026-07-14-TRANSFER-UPGRADES.md`
  traced to the measured COLMAP source itself (real MVS noise on a glossy
  surface, faithfully transferred, not a transfer bug) — no transfer-side fix
  addresses a problem that starts at the sensor.
- **Matte scanning spray** (AESUB-style vanishing spray, or a cheap dry-shampoo
  substitute) is the standard industrial-scanner workaround for the same
  problem when polarization isn't practical for a given object.
- **A physical scale reference in frame** (ArUco marker or a known-size object
  like a credit card) is `VGGT-RECONSTRUCTION-PLAN.md` Phase 6's already-
  designed-but-explicitly-not-built "Method C" — auto-detectable via
  `cv2.aruco` (already an available dependency, `opencv-python-headless` is
  pinned). This is also a hard blocker for production printing independent of
  geometry quality: nothing in the ReconViaGen/hybrid path is in real
  millimeters today (confirmed still open in both
  `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md` and 2026-07-14's session doc).

**Why grouped together**: all three are capture-protocol changes rather than
code changes, and a production capture-guidelines update is the natural place
to introduce all three at once rather than three separate product changes.

**Risk**: this changes the user-facing capture instructions, which is a product
decision, not a pure engineering one — same caveat `VGGT-RECONSTRUCTION-PLAN.md`
raised when it explicitly deferred building Method C for exactly this reason
("adds a capture-protocol requirement... that's a product decision").

---

## 5. SfM front end: hloc (ALIKED/DISK + LightGlue) + GLOMAP

**What it is**: replace COLMAP's default SIFT feature extraction/matching with
learned features (ALIKED or DISK) matched via LightGlue, orchestrated through
the `hloc` toolbox (which writes directly into a COLMAP-format database — this
is meant to be closer to a drop-in front-end swap than a pipeline rewrite).
Separately, `GLOMAP` (the COLMAP team's own global-SfM successor) is a
near-drop-in replacement for the incremental `mapper` step, typically much
faster with comparable-or-better accuracy on the same features.

**Why it matters for the hybrid path specifically**: pose accuracy is the
foundation every downstream stage assumes — dense MVS, the detail transfer's
registration, RefineMesh (item 1 above), and the silhouette gate (item 2 above)
all inherit whatever error is in the solved cameras. Learned features are
better than SIFT specifically on the failure modes this repo has already
identified as hard (low/repeated texture, motion blur, reflective surfaces —
`README.md`'s own list of "why COLMAP geometry is failing the product").

**How to build it**: swap the feature-extraction/matching stage in
`reconstruction_pipeline.py`'s `run_sfm`-equivalent call sequence for the
hybrid path's own COLMAP invocation (not the production path, per this repo's
standing rule of not touching `reconstruction_pipeline.py`) — `hloc` writes a
compatible `database.db` that the rest of the existing COLMAP dense/mesh
pipeline should consume unchanged.

**Risk**: bigger lift than items 1-4; verify licenses per component (hloc is
Apache-2.0; GLOMAP is BSD-family; ALIKED/DISK/LightGlue license terms should be
checked individually before shipping, same discipline this repo already
applies to every model dependency). Evaluate after 1-2 land, since pose
accuracy improvements are hard to isolate from the other changes if done
simultaneously.

---

## 6. Surface-oriented Gaussian splatting as a PatchMatch alternative

**What it is**: reconstruction via a surface-oriented Gaussian-splat variant
(2DGS, Gaussian Opacity Fields, PGSR, RaDe-GS — all already cited as "more
surface-oriented alternatives to ordinary appearance-focused 3DGS" in
`README.md`'s research list) instead of COLMAP PatchMatch + Poisson. These
optimize a global appearance model with view-dependent color, so specular
highlights get absorbed into the appearance term instead of corrupting the
recovered geometry — directly targeting the same phoenix-chest failure mode
item 4 addresses physically.

**Why lower priority than item 4**: this is the software answer to a problem
item 4 solves for free at capture time. Only worth building if physical
capture-protocol changes turn out to be impractical for the product (a
reasonable outcome — asking users to spray their objects or buy a polarizer
is real friction most consumer capture flows won't accept).

**Effort**: high. New per-capture training loop (minutes of GPU, not the
current pipeline's classical-CV cost profile), new mesh-extraction step from
the splat representation, and this repo has zero existing tooling or
experience with any splatting framework — expect a real ramp-up cost similar
to what ReconViaGen's own environment took to get running (see
`SESSION-2026-07-12-SM120-WIFI-FIX.md` for how much of that was version/kernel
compatibility work, not modeling work).

---

## 7. Generative-checkpoint upgrades — watch, don't build yet

TRELLIS.2 (O-Voxels, higher capacity, already cited in `README.md`) and the
Stable-X team's own Hi3DGen (normal-bridged generation — image → normal map →
normal-conditioned geometry, reportedly sharper surfaces, same team as the
currently-used `trellis-vggt-v0-2` checkpoint) are both plausible successors to
the architectural SS/SLAT resolution ceiling confirmed in
`VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`. Multiview-conditioned Hunyuan3D releases
are also worth periodic checking.

**Why not now**: `Stable-X/vggt-object-v0-1`'s license is *still unresolved*
(open item #6 in `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`, unchanged as of
2026-07-14) — adding a second unresolved-license generative dependency on top
of an already-unresolved one compounds a real production blocker instead of
reducing it. Chase the existing licensing question to ground before evaluating
any new checkpoint. Validate license terms first, capabilities second, for
whichever checkpoint is considered next.

---

## Explicitly not recommended

- **NKSR** (NVIDIA's neural surface reconstruction) — genuinely stronger than
  Poisson on noisy point clouds, but non-commercial license; same blocking
  reason as item 7.
- **Frame super-resolution before SfM** — upsampling source frames before
  feature extraction risks hallucinated texture detail that corrupts matching
  more than low resolution already does; this is a different failure mode from
  the "more measured evidence" items above, not a milder version of it.
- **Further monocular-depth-residual experiments** — closed question, twice
  over (`UPGRADES.md`'s §0 correction, citing `DETAIL-RECOVERY-EXPERIMENT.md`
  and `DEPTH-PRO-BENCHMARK-2026-07-03.md`). Do not re-run this with a new model
  without first clearing the documented promotion bar in the Depth Pro
  benchmark doc.
