"""Modal wiring for the production VGGT worker (Phase 7). A SEPARATE
modal.App from pipeline_modal.py's "photo3d-pipeline" — per explicit
instruction, this track does not modify pipeline_modal.py or
reconstruction_pipeline.py. The only thing shared with the COLMAP worker is
the photo3d-jobs volume (same job_id namespace): a VGGT job reads an existing
job's selected_frames/normalized/ (and masks/, if present) and writes its own
namespaced outputs (mesh/*_vggt.*, exports/model_vggt.stl,
reports/quality_vggt.json, debug/vggt/) into that same job_dir — both
pipelines' outputs coexist in one jobs/{job_id}/ tree without collision.

Setup required before this can run for real (Phase 0): see
vggt_infer_modal.py's docstring (HF gate, huggingface secret, vggt-models volume).

Usage:
  modal run vggt_worker_modal.py --job-id phoenix01 --max-frames 40
  modal run vggt_worker_modal.py --job-id phoenix01 --target-size-mm 120
  modal run vggt_worker_modal.py --job-id phoenix01 \\
      --scale-point-a 0.1,0.2,-0.1 --scale-point-b 0.4,0.2,-0.1 --scale-distance-mm 150
"""

import json
from pathlib import Path

import modal

app = modal.App("photo3d-vggt")
jobs_volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)
models_volume = modal.Volume.from_name("vggt-models", create_if_missing=True)

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"  # see vggt_infer_modal.py — keep these two in sync

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84", "pillow==12.3.0",
        "trimesh==4.12.2", "scipy==1.17.1", "open3d==0.18.0", "matplotlib==3.9.4",
        "networkx==3.6.1", "pymeshfix==0.18.1",
        "rembg==2.0.69", "onnxruntime==1.27.0",  # fresh foreground masks — see
                                                   # _compute_foreground_masks in vggt_worker.py
        "torch==2.4.1", "torchvision==0.19.1",
        "huggingface_hub>=0.24,<1.0", "einops", "safetensors",
        f"git+https://github.com/facebookresearch/vggt.git@{VGGT_COMMIT}",
    )
    # Bake the isnet-general-use weights in (same model reconstruction_pipeline.py's
    # GenerateMasks uses) — avoids a ~180MB download per container, mirrors pipeline_modal.py.
    .run_commands('python -c "from rembg import new_session; new_session(\'isnet-general-use\')"')
    .env({"HF_HOME": "/models/hf-cache"})
    # reconstruction_pipeline.py is imported (read-only: Ctx/StageError/jwrite)
    # by vggt_worker.py, so it needs to be on the image too — this does NOT
    # give the VGGT app its own copy of the COLMAP stage functions to run,
    # only the small generic helpers those already were.
    .add_local_python_source("reconstruction_pipeline")
    .add_local_python_source("vggt_infer")
    .add_local_python_source("vggt_cameras")
    .add_local_python_source("vggt_confidence")
    .add_local_python_source("vggt_fusion")
    .add_local_python_source("vggt_mesh_export")
    .add_local_python_source("vggt_scale")
    .add_local_python_source("vggt_worker")
)


@app.function(
    image=image,
    gpu="L4",
    cpu=8.0,
    memory=32768,
    timeout=2 * 3600,
    volumes={"/data": jobs_volume, "/models": models_volume},
    secrets=[modal.Secret.from_name("huggingface")],  # provides HF_TOKEN for the gated commercial checkpoint
)
def process_vggt_job(job_id: str, params: dict) -> dict:
    from vggt_worker import run_vggt_job
    from reconstruction_pipeline import StageError

    job_dir = Path("/data/jobs") / job_id
    try:
        report = run_vggt_job(job_dir, params)
    except StageError as e:
        report = {"pipeline": "vggt", "status": "failed",
                 "error": {"code": e.code, "user_message": e.user_message}}
        jobs_volume.commit()
        return report
    jobs_volume.commit()
    models_volume.commit()
    return report


@app.local_entrypoint()
def main(job_id: str, max_frames: int = 0, target_size_mm: float = 100.0,
         scale_point_a: str = "", scale_point_b: str = "", scale_distance_mm: float = 0.0):
    params = {"target_size_mm": target_size_mm}
    if max_frames:
        params["vggt"] = {"max_frames": max_frames}
    if scale_point_a and scale_point_b and scale_distance_mm:
        params["scale_ref"] = {
            "point_a": [float(x) for x in scale_point_a.split(",")],
            "point_b": [float(x) for x in scale_point_b.split(",")],
            "distance_mm": scale_distance_mm,
        }

    result = process_vggt_job.remote(job_id, params)
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") == "failed":
        raise SystemExit(f"VGGT job {job_id} failed: {result['error']['user_message']}")
    print(f"\nOutputs on the Modal volume: jobs/{job_id}/exports/model_vggt.stl")
    print(f"  modal volume get photo3d-jobs jobs/{job_id}/exports ./outputs/{job_id}-vggt")
