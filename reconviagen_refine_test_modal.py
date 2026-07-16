"""One-off test of ReconViaGen's REFINEMENT pass (app_fine.py) — the actual
mechanism that pulls the generated mesh toward measured VGGT/MASt3R
correspondence, which is what the earlier "correspondence weight" question
was really asking about. Real parameters (verified against the actual repo,
not guessed): trellis_stage{1,2}_lr / trellis_stage{1,2}_start_t control how
strongly the optimization pulls toward the measured constraint vs. the
generative prior — not a single named "guidance_scale".

This imports app_fine.py's own top-level function `generate_and_extract_glb`
directly and calls it with real arguments, rather than hand-reconstructing
its ~300-line render->MASt3R-match->PnP->ICP refinement loop — that loop is
intricate enough that a transcription mistake would fail silently, not
loudly, so reusing their exact, already-working implementation is safer.

launch() in app_fine.py is guarded by `if __name__ == "__main__":`, so
importing it as a module is safe (confirmed by reading the raw file) — no
Gradio server starts, just the pipeline/model loads at module import time.

Needs an ADDITIONAL model beyond app.py's: MASt3R
(naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric), used for 2D-2D
correspondence matching between rendered and real views. Refinement also
inherently needs the Gaussian/appearance pass (it renders novel views to
match against real photos), so "geometry only, skip appearance" — possible
for the base generation — is NOT possible here by construction.

low_vram=True (the UI's own default) offloads models between stages; this is
likely necessary, not optional, to fit under the L4's 24GB, and is a real
speed/memory tradeoff already built into the base repo.

Usage:
  modal run reconviagen_refine_test_modal.py --job-id phoenix01 --n-frames 16
"""

from pathlib import Path

import modal

app = modal.App("photo3d-reconviagen-refine-test")
jobs_volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)
models_volume = modal.Volume.from_name("reconviagen-models", create_if_missing=True)

RECONVIAGEN_COMMIT = "f6720923260927333e22761fa722144d214733d9"  # see reconviagen_test_modal.py


def _legacy_select_frames_pose_aware(job_dir: Path, paths: list, n: int) -> tuple:
    """Deliberate copy of reconviagen_test_modal.py's helper (same standalone-
    copies pattern as the rest of this repo — Modal serializes each driver
    module independently). See that file for the rationale: FPS on solved
    COLMAP camera centers beats evenly-spaced-in-time selection whenever the
    orbit speed varied; falls back to linspace when no solve exists."""
    import numpy as np

    def _linspace():
        idx = np.linspace(0, len(paths) - 1, min(n, len(paths))).round().astype(int)
        return [paths[i] for i in sorted(set(idx))], "linspace"

    txt = job_dir / "sfm" / "sparse" / "0_txt" / "images.txt"
    if not txt.exists():
        return _linspace()
    by_name = {p.name: p for p in paths}
    names, centers = [], []
    for line in txt.read_text().splitlines():
        if line.startswith("#"):
            continue
        f = line.split()
        if len(f) != 10 or f[9] not in by_name:
            continue
        qw, qx, qy, qz = (float(x) for x in f[1:5])
        t = np.array([float(f[5]), float(f[6]), float(f[7])])
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ])
        names.append(f[9])
        centers.append(-R.T @ t)
    if len(centers) < min(n, len(paths)):
        return _linspace()
    c = np.stack(centers)
    sel = [int(np.argmax(np.linalg.norm(c - c.mean(0), axis=1)))]
    d = np.linalg.norm(c - c[sel[0]], axis=1)
    while len(sel) < min(n, len(c)):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(c - c[i], axis=1))
    return sorted((by_name[names[i]] for i in sel), key=lambda p: p.name), "pose_fps"


from stage2.frame_selection import select_frames_pose_aware

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.4.0", "torchvision==0.19.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "timm", "pillow==10.4.0", "imageio==2.36.1", "imageio-ffmpeg==0.5.1",
        "tqdm==4.67.1", "easydict==1.13", "opencv-python-headless==4.10.0.84", "ninja",
        "scipy==1.14.1", "rembg==2.0.60", "onnxruntime==1.20.1", "trimesh==4.5.3", "open3d",
        "xatlas==0.0.9", "pyvista==0.44.2", "pymeshfix==0.17.0", "igraph==0.11.8",
        "transformers==4.46.3", "einops==0.8.1", "huggingface_hub==0.33.4",
        "lpips==0.1.4", "kornia==0.8.2", "pydantic==2.10.6", "dreamsim==0.2.1",
        "gradio==4.44.1", "gradio_litmodel3d==0.0.1", "spaces==0.37.1",  # app_fine.py's
                               # module-level `import gradio as gr` etc. always run on
                               # import even though demo.launch() itself is guarded
        "roma", "matplotlib",  # mast3r/dust3r typically need these; added preemptively
                               # (roma for rotation math) — will surface a clear
                               # ImportError to fix forward if incomplete
        "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
    )
    .pip_install("xformers==0.0.27.post2", extra_index_url="https://download.pytorch.org/whl/cu121")
    .pip_install(
        "spconv-cu120",
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.0.post2/"
        "flash_attn-2.7.0.post2+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl",
        "https://huggingface.co/spaces/JeffreyXiang/TRELLIS/resolve/main/wheels/"
        "nvdiffrast-0.3.3-cp310-cp310-linux_x86_64.whl",
        "https://huggingface.co/spaces/JeffreyXiang/TRELLIS/resolve/main/wheels/"
        "diff_gaussian_rasterization-0.0.0-cp310-cp310-linux_x86_64.whl",
    )
    .run_commands(
        f"git clone https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen.git /root/reconviagen "
        f"&& cd /root/reconviagen && git checkout {RECONVIAGEN_COMMIT} && mkdir -p tmp "
        # app_fine.py's refinement step swallows its own exception (`except
        # Exception as e: print(f\"Error during refinement: {{e}}\")`, no
        # traceback) — patch in a real traceback print so a failure is
        # diagnosable instead of a silent fallback to the unrefined mesh.
        r'&& sed -i '
        r'"s/print(f\"Error during refinement: {e}\")/print(f\"Error during refinement: {e}\"); import traceback; traceback.print_exc()/" '
        r"app_fine.py"
    )
    .env({
        "HF_HOME": "/models/hf-cache",
        # Same nested-package issue as vggt (confirmed for wheels/vggt in
        # reconviagen_test_modal.py). Verified directory structure (not
        # guessed): wheels/mast3r/ IS the mast3r package directly (needs
        # wheels/ itself, one level up, on the path), while wheels/dust3r/
        # contains a NESTED dust3r/ subdir matching vggt's pattern (needs
        # wheels/dust3r/ itself on the path).
        "PYTHONPATH": ("/root/reconviagen:/root/reconviagen/wheels:"
                       "/root/reconviagen/wheels/vggt:/root/reconviagen/wheels/dust3r"),
        "SPCONV_ALGO": "native",
    })
    .add_local_dir("stage2", remote_path="/root/stage2")
)


class _FakeRequest:
    session_hash = "modal-test"


@app.function(
    image=image,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=30 * 60,
    volumes={"/data": jobs_volume, "/models": models_volume},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_refine_test(job_id: str, n_frames: int, seed: int, mesh_simplify: float = 0.0,
                     ss_refine: str = "No", ss_lr: float = 1e-1, ss_start_t: float = 0.5) -> dict:
    # mesh_simplify default 0.0, NOT the UI's 0.95: that parameter means
    # "remove this fraction of faces" (bug #10 in
    # VGGT-RECONVIAGEN-HYBRID-PIPELINE.md) — 0.95 silently deletes 95% of the
    # geometry this test exists to evaluate.
    import os
    import sys
    import time

    import numpy as np
    import torch
    from PIL import Image

    # app_fine.py's own module-level code uses relative paths (e.g.
    # "assets/example_multi_image") — it expects cwd at the repo root.
    os.chdir("/root/reconviagen")
    sys.path.insert(0, "/root/reconviagen")
    import app_fine  # noqa: this executes app_fine.py's module-level pipeline/mast3r loads

    # app_fine.py assigns `pipeline`/`mast3r_model` inside `if __name__ ==
    # "__main__":` (unlike app.py, where `pipeline` is true module level) —
    # confirmed by reading the raw source, not guessed — so importing the
    # module alone does not create them. Replicating that exact block
    # (including its own device-placement choices — only birefnet_model is
    # eagerly moved to GPU; everything else is managed by low_vram mode).
    app_fine.pipeline = app_fine.TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    app_fine.pipeline._device = torch.device("cuda")
    app_fine.pipeline.low_vram = True
    app_fine.pipeline.birefnet_model.cuda()
    app_fine.mast3r_model = app_fine.AsymmetricMASt3R.from_pretrained(
        "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric").eval()

    fake_req = _FakeRequest()
    app_fine.start_session(fake_req)  # creates tmp/{session_hash}/ — required
                                      # before generate_and_extract_glb, confirmed
                                      # by reading its source (just an os.makedirs)

    job_dir = Path("/data/jobs") / job_id
    frames_dir = job_dir / "selected_frames" / "normalized"
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() == ".jpg")
    paths, frame_selection = select_frames_pose_aware(job_dir, paths, n_frames)
    # PIL Images WITH an alpha channel, pre-background-removed via
    # pipeline.preprocess_image() — confirmed via the real vggt/utils/load_fn.py
    # source: load_and_preprocess_images() does `img = img[0]` (so each
    # multiimages item genuinely is (Image.Image, str), my first attempt's
    # format was right) but only appends to `alphas` when img.mode=="RGBA",
    # then unconditionally does torch.stack(alphas) — a real upstream bug
    # that crashes on any plain RGB input with no alpha channel. The
    # generate_and_extract_glb call passes preprocess_image=False to
    # pipeline.run(), meaning it expects images already background-removed
    # (RGBA, transparent bg) via the separate preprocess_image() Gradio
    # callback beforehand — exactly what the base app.py test did correctly
    # and this refine test skipped. Fixed here: run preprocess_image() on
    # each frame first, which both supplies real alpha data and matches how
    # the real UI actually feeds this function.
    raw_images = [Image.open(p).convert("RGB") for p in paths]
    processed_images = [app_fine.pipeline.preprocess_image(img) for img in raw_images]
    multiimages = [(img, p.name) for img, p in zip(processed_images, paths)]

    t0 = time.time()
    result_state, video_path, glb_path, _ = app_fine.generate_and_extract_glb(
        multiimages=multiimages,
        seed=seed,
        ss_guidance_strength=7.5, ss_sampling_steps=30, ss_guidance_rescale=0.7, ss_rescale_t=5.0,
        slat_guidance_strength=7.5, slat_sampling_steps=12, slat_guidance_rescale=0.5, slat_rescale_t=3.0,
        multiimage_algo="multidiffusion",
        mesh_simplify=mesh_simplify, texture_size=1024,
        refine="Yes", ss_refine=ss_refine,
        registration_num_frames=min(20, len(paths)),
        trellis_stage1_lr=ss_lr, trellis_stage1_start_t=ss_start_t,
        trellis_stage2_lr=1e-1, trellis_stage2_start_t=0.5,
        low_vram=True,
        req=fake_req,
    )
    run_s = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 2**30

    return {
        "job_id": job_id, "n_frames": len(paths), "run_s": round(run_s, 1),
        "frame_selection": frame_selection,
        "frames": [p.name for p in paths],
        "peak_vram_gb": round(peak_vram_gb, 2),
        "glb_bytes": Path(glb_path).read_bytes(),
    }


@app.local_entrypoint()
def main(job_id: str = "phoenix01", n_frames: int = 16, seed: int = 0,
         mesh_simplify: float = 0.0, ss_refine: str = "No", ss_lr: float = 1e-1,
         ss_start_t: float = 0.5, tag: str = ""):
    result = run_refine_test.remote(job_id, n_frames, seed, mesh_simplify, ss_refine, ss_lr, ss_start_t)
    suffix = f"-{tag}" if tag else ""
    out_path = Path("outputs") / f"{job_id}-reconviagen-refined{suffix}.glb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result.pop("glb_bytes"))
    print(result)
    print(f"GLB written to {out_path}")
