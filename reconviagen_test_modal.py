"""One-off A/B experiment (NOT part of the production VGGT worker): does
GAP-LAB-CUHK-SZ/ReconViaGen (VGGT-conditioned TRELLIS generation, "Path C" in
colmap-trellis/README.md's own framework) produce better surface geometry
than the direct VGGT+TSDF path in vggt_worker.py, on the same real frames?

This is a fully separate, standalone test — a different Modal app, a
different pinned Python/torch version (3.10 / 2.4.0, matching ReconViaGen's
own prebuilt-wheel ABI requirements exactly), no shared code with
vggt_worker.py or reconstruction_pipeline.py. It does not touch either.

IMPORTANT — licensing, unresolved: the checkpoint this pipeline actually
loads internally (`Stable-X/vggt-object-v0-1`, a finetune of the
NON-commercial `facebook/VGGT-1B`) has no license listed on its HF model
card. The outer wrapper checkpoint (`Stable-X/trellis-vggt-v0-2`) is tagged
MIT, and the ReconViaGen repo itself is MIT, but that does not resolve the
unlicensed VGGT sub-model's status. Treat this run as evaluation-only, not
cleared for commercial output, until confirmed directly with Stable-X.

Geometry-only: requests formats=["mesh"] only (skips the "gaussian" format
and therefore the nvdiffrast/diff_gaussian_rasterization texture-baking path
entirely for this test) and exports straight from
MeshExtractResult.to_trimesh() rather than postprocessing_utils.to_glb() —
skips the appearance pass per the original ask.

Usage:
  modal run reconviagen_test_modal.py --job-id phoenix01 --n-frames 16
"""

from pathlib import Path

import modal

app = modal.App("photo3d-reconviagen-test")
jobs_volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)
models_volume = modal.Volume.from_name("reconviagen-models", create_if_missing=True)


def _legacy_select_frames_pose_aware(job_dir: Path, paths: list, n: int) -> tuple:
    """Pick n conditioning frames by farthest-point sampling on the job's own
    solved COLMAP camera centers (sfm/sparse/0_txt/images.txt, already on the
    volume for every job that ran the COLMAP pipeline) instead of evenly-
    spaced-in-time linspace: if the capture orbit speed varied, temporal
    spacing clusters in azimuth and leaves angular gaps — and the generative
    model invents whatever the conditioning views don't cover. Falls back to
    the old linspace selection when no solve exists.

    Returns (selected_paths, mode) with mode in {"pose_fps", "linspace"}."""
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
        # Image lines have exactly 10 fields ending in the filename; points
        # lines have 3*N fields (never 10) and empty lines have 0.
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
        centers.append(-R.T @ t)  # camera center in world coords
    if len(centers) < min(n, len(paths)):
        return _linspace()
    c = np.stack(centers)
    # Deterministic farthest-point sampling: seed with the camera farthest
    # from the rig centroid, then greedily maximize min-distance coverage.
    sel = [int(np.argmax(np.linalg.norm(c - c.mean(0), axis=1)))]
    d = np.linalg.norm(c - c[sel[0]], axis=1)
    while len(sel) < min(n, len(c)):
        i = int(np.argmax(d))
        sel.append(i)
        d = np.minimum(d, np.linalg.norm(c - c[i], axis=1))
    return sorted((by_name[names[i]] for i in sel), key=lambda p: p.name), "pose_fps"


# Shared implementation is bundled into the Modal image below.  Keep the
# legacy helper temporarily for old pickled Modal functions, but do not call it.
from stage2.frame_selection import select_frames_pose_aware

# Pinned 2026-07-10 via `git ls-remote https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen.git HEAD`
RECONVIAGEN_COMMIT = "f6720923260927333e22761fa722144d214733d9"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    # Exact versions from ReconViaGen's own requirements.txt / setup.sh
    # (cu121 + torch 2.4.0 branch — every heavy extension below is a
    # prebuilt wheel for this exact combination, no source compilation).
    .pip_install(
        "torch==2.4.0", "torchvision==0.19.0",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "timm",  # ReconViaGen's own requirements.txt pins 0.6.7, which predates
                 # timm.layers — BiRefNet's dynamically-loaded remote code
                 # (pulled at runtime via AutoModelForImageSegmentation) needs a
                 # modern timm; unpinned here to get whatever's current instead.
        "pillow==10.4.0", "imageio==2.36.1", "imageio-ffmpeg==0.5.1",
        "tqdm==4.67.1", "easydict==1.13", "opencv-python-headless==4.10.0.84",
        "scipy==1.14.1", "rembg==2.0.60", "onnxruntime==1.20.1", "trimesh==4.5.3",
        "xatlas==0.0.9", "pyvista==0.44.2", "pymeshfix==0.17.0", "igraph==0.11.8",
        "transformers==4.46.3", "einops==0.8.1", "huggingface_hub==0.33.4",
        "lpips==0.1.4", "kornia==0.8.2", "pydantic==2.10.6", "dreamsim==0.2.1",
        "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
    )
    .pip_install(
        "xformers==0.0.27.post2", extra_index_url="https://download.pytorch.org/whl/cu121",
    )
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
        f"&& cd /root/reconviagen && git checkout {RECONVIAGEN_COMMIT}"
    )
    .env({"HF_HOME": "/models/hf-cache",
         # wheels/vggt/vggt/models/vggt.py does an ABSOLUTE `import vggt` —
         # only resolves if wheels/vggt/ itself (not just the repo root) is
         # on the path, since it's a nested copy of the vggt package.
         "PYTHONPATH": "/root/reconviagen:/root/reconviagen/wheels/vggt",
         "SPCONV_ALGO": "native"})
    .add_local_dir("stage2", remote_path="/root/stage2")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=30 * 60,
    volumes={"/data": jobs_volume, "/models": models_volume},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_reconviagen_test(job_id: str, n_frames: int, seed: int,
                          ss_steps: int = 30, slat_steps: int = 12) -> dict:
    import time

    import numpy as np
    import torch
    from PIL import Image

    from trellis.pipelines import TrellisVGGTTo3DPipeline

    job_dir = Path("/data/jobs") / job_id
    frames_dir = job_dir / "selected_frames" / "normalized"
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() == ".jpg")
    paths, frame_selection = select_frames_pose_aware(job_dir, paths, n_frames)
    images = [Image.open(p).convert("RGB") for p in paths]

    t0 = time.time()
    pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    # low_vram=True (not pipeline.cuda()): confirmed via the real
    # trellis_image_to_3d.py source that encode_image()/sample_sparse_
    # structure()/decode_slat()/sample_slat() all gate their model placement
    # on `getattr(self, 'low_vram', False)`, offloading each stage's models
    # back to CPU right after use instead of holding everything on GPU at
    # once — this is exactly the stage (decode_slat -> flexicube mesh
    # extraction) that OOM'd at 24/40 frames in the first pass. Setting
    # _device directly (not calling pipeline.cuda(), which would eagerly
    # move everything and defeat the point) matches app_fine.py's own real
    # __main__ initialization.
    pipeline._device = torch.device("cuda")
    pipeline.low_vram = True
    # These two still need an explicit move — confirmed empirically
    # (device-mismatch RuntimeErrors without this): vggt_feat() doesn't
    # check low_vram at all, and birefnet_model is meant to stay on GPU
    # permanently per app_fine.py's own comment ("small model").
    if hasattr(pipeline, "birefnet_model"):
        pipeline.birefnet_model.to("cuda")
    if hasattr(pipeline, "VGGT_model"):
        pipeline.VGGT_model.to("cuda")
    load_s = time.time() - t0

    processed = [pipeline.preprocess_image(img) for img in images]

    t0 = time.time()
    outputs, _, _ = pipeline.run(
        image=processed,
        seed=seed,
        formats=["mesh"],  # geometry only — skip the gaussian/appearance pass entirely
        preprocess_image=False,
        sparse_structure_sampler_params={
            "steps": ss_steps, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0],
            "guidance_rescale": 0.7, "rescale_t": 5.0,
        },
        slat_sampler_params={
            "steps": slat_steps, "cfg_strength": 7.5, "cfg_interval": [0.6, 1.0],
            "guidance_rescale": 0.5, "rescale_t": 3.0,
        },
        mode="multidiffusion",
    )
    run_s = time.time() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated() / 2**30

    mesh_result = outputs["mesh"][0]
    tm = mesh_result.to_trimesh()
    out_path = Path("/tmp/reconviagen_out.stl")
    tm.export(out_path)
    models_volume.commit()

    return {
        "job_id": job_id, "n_frames": len(paths),
        "frame_selection": frame_selection,
        "frames": [p.name for p in paths],
        "load_s": round(load_s, 1), "run_s": round(run_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "tris": len(tm.faces), "verts": len(tm.vertices),
        "extents": tm.extents.tolist(),
        "watertight": bool(tm.is_watertight),
        "stl_bytes": out_path.read_bytes(),
    }


@app.local_entrypoint()
def main(job_id: str = "phoenix01", n_frames: int = 16, seed: int = 0,
         ss_steps: int = 30, slat_steps: int = 12, tag: str = ""):
    result = run_reconviagen_test.remote(job_id, n_frames, seed, ss_steps, slat_steps)
    suffix = f"-{tag}" if tag else ""
    out_path = Path("outputs") / f"{job_id}-reconviagen-model{suffix}.stl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(result.pop("stl_bytes"))
    print(result)
    print(f"STL written to {out_path}")
