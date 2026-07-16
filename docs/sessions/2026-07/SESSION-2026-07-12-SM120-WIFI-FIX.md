# Session 2026-07-12 — Wi-Fi fix, sm_120 (Blackwell) rebuild, first successful local run

Covers the session that unblocked the ReconViaGen base-generation run that got
interrupted by a Wi-Fi drop on 2026-07-11 (mid-download of the
`Stable-X/trellis-vggt-v0-2` checkpoint), then discovered and fixed a second,
unrelated blocker: the local RTX 5070 Ti (Blackwell, `sm_120`) has no compiled
kernels in ReconViaGen's pinned `torch==2.4.0+cu121` stack at all. Everything
below was validated by actually running it end to end on real phoenix01
frames, not by reasoning about compatibility in the abstract.

## TL;DR — what actually works now

- Both ReconViaGen checkpoints (`Stable-X/trellis-vggt-v0-2`,
  `Stable-X/vggt-object-v0-1`, ~13.3GB total) are fully cached in
  `~/.cache/huggingface/hub` on the WSL box. No further downloads needed to
  run base generation again.
- A new, working venv exists at `~/.venvs/reconviagen-sm120` (separate from
  the original `~/.venvs/reconviagen`, which is torch 2.4.0/cu121 and **will
  never run on this GPU** — its kernels don't cover `sm_120` at all).
- `~/run_reconviagen_base.py` (16 phoenix01-full frames, base generation,
  mesh-only) runs end to end, fully offline, in well under a minute of GPU
  time: load 29.6s, run 28.7s, peak VRAM 12.99GB, 393,544 tris / 196,772
  verts, watertight.
- The hybrid detail-transfer (`colmap_detail_transfer.py`, Part 3 of
  `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`) was re-run against phoenix01-full's
  **print-tier** COLMAP mesh (`mesh/export.ply`, 1600px dense_max — the
  earlier session's phoenix01/img1929 references were preview-tier, 1000px).
  Result: `icp_fitness` 0.999, `detail_moved_frac` 0.611 (vs. ~0.46 at
  preview-tier in the prior session) — the denser COLMAP source measurably
  increased real-detail coverage.
- All run outputs now land in `colmap-trellis-drops/` at the repo root (a
  sibling of this `colmap-trellis/` folder) — see "Output convention" below.

## Why last night failed (two unrelated problems, not one)

1. **Wi-Fi drop during checkpoint download.** Same root cause as
   `aiworker/setup_env.sh` already documented: Hugging Face's Xet transport
   opens many parallel range connections and can wedge this workstation's
   Wi-Fi driver under a multi-GB download. The interrupted run had no
   download guard at all.
2. **sm_120 incompatibility**, discovered only *after* fixing (1) and
   actually re-running the job. `~/.venvs/reconviagen` (torch 2.4.0+cu121,
   chosen to match Modal's L4 workers and ReconViaGen's own prebuilt
   flash-attn/nvdiffrast/diff_gaussian_rasterization wheels) has zero
   compiled kernels for Blackwell. This was never hit before because the
   Wi-Fi drop always happened first, during checkpoint loading, before the
   pipeline ever got far enough to launch a real CUDA kernel.

Fixing (1) without knowing about (2) would have looked like a second,
inexplicable failure. Worth remembering: **a download interruption can mask
a completely unrelated downstream bug.** Don't assume "fixed the network
issue" means "fixed the run."

## How to prevent further Wi-Fi errors

### The guard pattern (proven twice now — TRELLIS.2 in `aiworker/setup_env.sh`, and this session)

```bash
export HF_HUB_DISABLE_XET=1          # the actual fix — avoids the many-parallel-connections
export HF_HUB_DOWNLOAD_TIMEOUT=300   # behavior that wedges the Wi-Fi driver
export HF_HUB_ETAG_TIMEOUT=30

# WSL-only bandwidth cap, temporary, auto-restored on exit/failure/Ctrl+C —
# belt-and-suspenders on top of the Xet fix above, not the fix itself.
iface="$(ip route show default | awk '/default/ {print $5; exit}')"
qdisc="$(tc qdisc show dev "$iface" 2>/dev/null || true)"
restore_qdisc=""
if echo "$qdisc" | grep -q '^qdisc mq '; then restore_qdisc="mq"
elif [ -z "$qdisc" ] || echo "$qdisc" | grep -q '^qdisc noqueue '; then restore_qdisc="delete"; fi
trap 'if [ "$restore_qdisc" = "mq" ]; then sudo -n tc qdisc replace dev "$iface" root mq 2>/dev/null || true; else sudo -n tc qdisc del dev "$iface" root 2>/dev/null || true; fi' EXIT INT TERM
sudo -n tc qdisc replace dev "$iface" root tbf rate 40mbit burst 1mbit latency 500ms

python -c "
from huggingface_hub import snapshot_download
snapshot_download('<repo_id>', max_workers=1)   # single worker, not the library default
"
```

Reusable copies of this pattern from this session:
`download_reconviagen_ckpts.sh` (the two ReconViaGen checkpoints) and
`download_birefnet.sh` (BiRefNet matting model) — both in this repo.

### The gap this session found: not everything respects `HF_HUB_OFFLINE`

`HF_HUB_OFFLINE=1` only blocks Hugging Face Hub downloads. It does **not**
cover `torch.hub.load(...)`, which several dependencies use directly against
GitHub/`fbaipublicfiles.com`, completely outside the Xet-avoidance guard:

- DINOv2 image-conditioning backbone: `dinov2_vitl14_reg4_pretrain.pth`
  (~1.1GB), pulled via `torch.hub` on first `encode_image()` call.
- dreamsim's own backbones (`dino_vitbase16_pretrain.pth` ~0.7GB, plus one
  further ~0.33GB checkpoint), pulled the same way.

These downloaded successfully, unguarded, at full speed (20-25MB/s) with no
Wi-Fi issue this session — the earlier drops look specifically tied to Xet's
connection pattern, not raw throughput. But they're an open risk if it
happens again. They're now cached under `~/.cache/torch/hub/` and won't
re-download unless that cache is cleared. **If it's ever cleared, wrap the
first run with the same `tc` bandwidth cap manually** (the Xet-disable env
var doesn't apply here since these aren't HF downloads at all) rather than
assuming `HF_HUB_OFFLINE=1` covers everything.

## The sm_120 (Blackwell / RTX 5070 Ti) rebuild

New venv: `~/.venvs/reconviagen-sm120`. Build script: `build_reconviagen_sm120.sh`
(idempotent, stamped steps — same pattern as `aiworker/setup_env.sh`, safe to
re-run after fixing a failed step).

Scope was narrower than `aiworker`'s TRELLIS.2 build: base generation
(`formats=["mesh"]`, no Gaussian/texture-baking pass) never needs
`diff_gaussian_rasterization`, and `flash-attn` turned out to be avoidable
too (see below) — so neither was rebuilt from source.

| Component | Original pin (`~/.venvs/reconviagen`) | sm_120 fix | Why |
|---|---|---|---|
| torch | 2.4.0+cu121 | **2.12.1+cu132** | Same build `aiworker` already proved works on this exact GPU. The old build has zero compiled kernels for `sm_120` — real `CUDA error: no kernel image is available`, not a config issue. |
| spconv / cumm | `spconv-cu120==2.3.6` / `cumm-cu120==0.4.11` | **`spconv-cu126==2.3.8` / `cumm-cu126==0.8.2`**, `--no-deps` | The old pin doesn't just fail to run — it **crashes with SIGFPE** inside a real conv kernel launch on `sm_120` (a genuine gap in that old cumm build's per-arch launch-parameter tables). The newer `cu126` release works cleanly — confirmed with a live `SparseConv3d` smoke test. `--no-deps` is required so pip doesn't drag in a mismatched cu12.6 cublas/cudnn next to the pinned cu132 torch stack. |
| nvdiffrast | prebuilt wheel (cp310, old ABI) | **built from source**, v0.4.0, `TORCH_CUDA_ARCH_LIST=12.0` | Not needed for rendering in this pipeline path, but `trellis/pipelines/samplers/flow_euler.py` → `trellis.utils` → `postprocessing_utils.py` imports `nvdiffrast.torch` eagerly at module level, so it's required just to `import trellis` at all. Same source build `aiworker/setup_env.sh` already validated. |
| xformers | `0.0.27.post2` (prebuilt, cu121) | **0.0.35**, built for `TORCH_CUDA_ARCH_LIST=12.0` (auto via `pip install xformers` against the pinned torch — no prebuilt cu132 wheel existed, so it source-built) | The old pin has zero `sm_120` support in any kernel (`fa3F`/`cutlassF-pt` both report "requires device with capability <= (9,0) but your GPU has capability (12,0) (too new)"). The freshly-built 0.0.35 genuinely supports `sm_120` for fp16/bf16 (`fa2F`, `cutlassF-pt` both `available` per `python -m xformers.info`). |
| flash-attn | prebuilt wheel (cp310, cu121/torch2.4 ABI) | **skipped entirely** | Base generation only needs it if `ATTN_BACKEND=flash_attn`; `xformers` works instead once rebuilt (see attention-backend section below). Rebuilding flash-attn from source for `sm_120` was never attempted — turned out to be unnecessary. |
| diff_gaussian_rasterization | prebuilt wheel | **skipped entirely** | Only imported lazily by `trellis/renderers/__init__.py` (`__getattr__`-based), never touched by the mesh-only base-generation path. |

### Attention backend — two separate, independently-configured code paths

This tripped up several retries, worth documenting precisely:

1. **`trellis/modules/sparse/attention/full_attn.py`** (trellis's own sparse
   SS/SLAT transformer attention) reads `SPARSE_ATTN_BACKEND` or
   `ATTN_BACKEND`, but **only accepts `'xformers'` or `'flash_attn'`** — no
   `'sdpa'` option. Passing `ATTN_BACKEND=sdpa` silently falls through to the
   hardcoded default (`'flash_attn'`), which isn't installed →
   `ModuleNotFoundError: No module named 'flash_attn'`.
2. **DINOv2's vendored `attention.py`** (the image-conditioning backbone,
   cached under `~/.cache/torch/hub/facebookresearch_dinov2_main/`) has its
   own, completely separate xformers auto-detection — it imports
   `memory_efficient_attention` unconditionally whenever `xformers` is
   importable, with **no runtime capability/dtype check**. It calls that op
   with `fp32` tensors, which none of xformers's `sm_120`-available kernels
   support (`fa2F` explicitly rejects `fp32`; the kernels that do accept
   `fp32` explicitly cap out at `sm_90`, "too new" for this GPU) →
   `NotImplementedError: No operator found for memory_efficient_attention_forward`.

**The fix is both, together, not either alone:**

```bash
ATTN_BACKEND=xformers XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=~/reconviagen ~/.venvs/reconviagen-sm120/bin/python ~/run_reconviagen_base.py
```

- `ATTN_BACKEND=xformers` satisfies trellis's own sparse-attention module
  (which needs one of the two accepted values, and the rebuilt xformers
  genuinely works for its fp16/bf16 tensors).
- `XFORMERS_DISABLED=1` is DINOv2's own official env-var escape hatch
  (`os.environ.get("XFORMERS_DISABLED")`, checked in its vendored
  `attention.py`) — it makes DINOv2 fall back to plain
  `torch.nn.functional.scaled_dot_product_attention` instead, which handles
  `fp32` on any modern GPU fine. This env var is DINOv2-specific; it does
  **not** affect trellis's own `ATTN_BACKEND` selection, so the two settings
  don't conflict.

### Full known-good run command

```bash
export LIBRARY_PATH=/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
cd ~/reconviagen
ATTN_BACKEND=xformers XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=~/reconviagen ~/.venvs/reconviagen-sm120/bin/python ~/run_reconviagen_base.py
```

(`LIBRARY_PATH`/`LD_LIBRARY_PATH` additions are for WSL's CUDA driver library
discovery, same reason `aiworker/setup_env.sh` needs them — extension builds
link `-lcuda` and need `/usr/lib/wsl/lib`'s unversioned `libcuda.so.1`.)

## Output convention going forward

All `colmap-trellis` run outputs (base-generation STLs, hybrid
detail-transfer results, debug alignment files, etc.) now land in
`colmap-trellis-drops/` at the repo root (sibling of this `colmap-trellis/`
folder, **not** inside it — kept out of this git repo since it's meaningful
binary output, not code/docs). A copy of the latest result also gets dropped
on the Desktop for quick access. `colmap-trellis/outputs/` and
`colmap-trellis/__pycache__/` are gitignored (see `.gitignore`) — they're
local scratch, not something to track here.

## Still open (status as of 2026-07-14, see `SESSION-2026-07-14-TRANSFER-UPGRADES.md`)

At the time this session ran (2026-07-12), nothing here touched the
substantive open items from `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`. Since
then: watertight repair on hybrid-transfer outputs is done (2026-07-14,
`colmap_detail_transfer.py --seal`), and this session's own print-tier
re-run (the TL;DR above) turned out to be the last free win on that lever —
its coverage numbers are folded into the 2026-07-14 baseline, no need to
repeat it. Metric scale calibration, multi-seed/automatic-rejection,
non-rigid refinement, and the `Stable-X/vggt-object-v0-1` licensing question
are all still open — see `VGGT-RECONVIAGEN-HYBRID-PIPELINE.md`'s updated
open-items list and `STAGE-2-UPGRADES.md` for what's next.
