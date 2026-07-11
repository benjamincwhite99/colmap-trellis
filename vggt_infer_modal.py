"""Modal wrapper for standalone VGGT inference (Phase 1's real-GPU smoke
test). Mirrors depth_pro_benchmark_modal.py's pattern: mounts the existing
photo3d-jobs volume read-only-in-spirit (frame source only, an existing job's
selected_frames/normalized/), plus a new vggt-models volume for checkpoint
caching, plus the hf-vggt secret for the gated commercial checkpoint.

Deliberately a SEPARATE modal.App from pipeline_modal.py's "photo3d-pipeline"
— this track does not modify pipeline_modal.py or reconstruction_pipeline.py
at all; the only thing shared with the COLMAP worker is the photo3d-jobs
volume (same job_id namespace), so a VGGT job can read frames a COLMAP run
already produced.

Setup required before this can run for real (Phase 0):
  1. Apply for facebook/VGGT-1B-Commercial access on Hugging Face.
  2. modal secret create huggingface HF_TOKEN=<your token>
  3. modal volume create vggt-models   (or it auto-creates on first run)

Usage:
  modal run vggt_infer_modal.py --job-id phoenix01 --max-frames 10
"""

import json
from pathlib import Path

import modal

app = modal.App("photo3d-vggt-probe")
jobs_volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)
models_volume = modal.Volume.from_name("vggt-models", create_if_missing=True)

# Pin by commit SHA, not a moving branch — same discipline pipeline_modal.py
# already applies to OpenMVS/VCG (OPENMVS_COMMIT/VCG_COMMIT). Re-pin
# deliberately (`git ls-remote https://github.com/facebookresearch/vggt.git main`),
# don't let this silently float.
VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"  # facebookresearch/vggt@main, pinned 2026-07-10

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84", "pillow==12.3.0",
        "trimesh==4.12.2", "scipy==1.17.1", "open3d==0.18.0", "matplotlib==3.9.4",
        "torch==2.4.1", "torchvision==0.19.1",
        "huggingface_hub>=0.24,<1.0", "einops", "safetensors",
        f"git+https://github.com/facebookresearch/vggt.git@{VGGT_COMMIT}",
    )
    .env({"HF_HOME": "/models/hf-cache"})
    .add_local_python_source("vggt_infer")
    .add_local_python_source("vggt_cameras")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=32768,
    timeout=30 * 60,
    volumes={"/data": jobs_volume, "/models": models_volume},
    secrets=[modal.Secret.from_name("huggingface")],  # provides HF_TOKEN for the gated commercial checkpoint
)
def run_vggt_probe(job_id: str, max_frames: int, precision: str) -> dict:
    import vggt_infer

    job_dir = Path("/data/jobs") / job_id
    frames_dir = job_dir / "selected_frames" / "normalized"
    if not frames_dir.exists():
        raise FileNotFoundError(
            f"missing {frames_dir} — run the COLMAP pipeline for this job_id first "
            f"(this probe reuses its frame selection, it doesn't reimplement it)")

    out_dir = Path("/tmp/vggt_probe") / job_id
    preds = vggt_infer.infer_from_frame_dir(frames_dir, out_dir, max_frames=max_frames,
                                            precision=precision)
    models_volume.commit()

    files = {}
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            files[str(f.relative_to(out_dir))] = f.read_bytes()

    return {
        "job_id": job_id,
        "n_frames": len(preds.frame_names),
        "depth_shape": list(preds.depth_maps.shape),
        "confidence_mean": float(preds.confidence_maps.mean()),
        "confidence_std": float(preds.confidence_maps.std()),
        "files": files,
    }


@app.local_entrypoint()
def main(job_id: str = "phoenix01", max_frames: int = 10, precision: str = "auto"):
    result = run_vggt_probe.remote(job_id, max_frames, precision)
    out_dir = Path("outputs") / f"{job_id}-vggt-probe"
    for rel, blob in result["files"].items():
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
    print(f"debug outputs written to {out_dir}/")
