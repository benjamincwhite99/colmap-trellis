"""One-off experiment (not part of the production worker): does cropping each
frame tightly around the object before VGGT inference fix the flat/undifferentiated
depth problem observed on phoenix01?

Hypothesis: the bird fills only ~15-20% of each 518x518 working-resolution
frame, so most of VGGT's fixed depth-map resolution is spent on background it
then discards via confidence anyway. Cropping tight around the object before
resizing to VGGT's working resolution should let it "see" the object at
effectively higher resolution.

Uses rembg (isnet-general-use, same model reconstruction_pipeline.py's
GenerateMasks stage uses) run FRESH on the exact selected_frames/normalized/
images VGGT will consume — deliberately not reusing the COLMAP path's masks/
directory (that one is in a different pixel space, see vggt_worker.py's
comment on the same issue) — so there is no cross-pipeline alignment risk
here, just a same-image crop.

Usage:
  modal run vggt_crop_test_modal.py --job-id phoenix01 --n-frames 4
"""

from pathlib import Path

import modal

app = modal.App("photo3d-vggt-crop-test")
jobs_volume = modal.Volume.from_name("photo3d-jobs", create_if_missing=False)
models_volume = modal.Volume.from_name("vggt-models", create_if_missing=True)

VGGT_COMMIT = "a288dd0f14786c93483e45524328726ab7b1b4ce"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84", "pillow==12.3.0",
        "trimesh==4.12.2", "scipy==1.17.1", "open3d==0.18.0", "matplotlib==3.9.4",
        "rembg==2.0.69", "onnxruntime==1.27.0",
        "torch==2.4.1", "torchvision==0.19.1",
        "huggingface_hub>=0.24,<1.0", "einops", "safetensors",
        f"git+https://github.com/facebookresearch/vggt.git@{VGGT_COMMIT}",
    )
    .run_commands('python -c "from rembg import new_session; new_session(\'isnet-general-use\')"')
    .env({"HF_HOME": "/models/hf-cache"})
    .add_local_python_source("vggt_infer")
    .add_local_python_source("vggt_cameras")
)


def _crop_to_object(img, mask, pad_frac: float = 0.25):
    """Tight bbox around the mask, padded by pad_frac of the bbox's own size,
    clamped to the image. Returns the cropped PIL image."""
    import numpy as np

    ys, xs = np.where(np.asarray(mask) > 127)
    if len(xs) == 0:
        return img  # no foreground found — fall back to the uncropped frame
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad_x, pad_y = int((x1 - x0) * pad_frac), int((y1 - y0) * pad_frac)
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(img.width, x1 + pad_x), min(img.height, y1 + pad_y)
    return img.crop((x0, y0, x1, y1))


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=20 * 60,
    volumes={"/data": jobs_volume, "/models": models_volume},
    secrets=[modal.Secret.from_name("huggingface")],
)
def run_crop_test(job_id: str, n_frames: int, precision: str) -> dict:
    import numpy as np
    from PIL import Image
    from rembg import new_session, remove

    import vggt_infer

    job_dir = Path("/data/jobs") / job_id
    frames_dir = job_dir / "selected_frames" / "normalized"
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() == ".jpg")
    idx = np.linspace(0, len(paths) - 1, min(n_frames, len(paths))).round().astype(int)
    paths = [paths[i] for i in sorted(set(idx))]

    session = new_session("isnet-general-use")
    crop_dir = Path("/tmp/cropped")
    mask_dir = Path("/tmp/masks_debug")
    crop_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    crop_boxes = {}
    for p in paths:
        img = Image.open(p).convert("RGB")
        mask = remove(img, session=session, only_mask=True)
        mask.save(mask_dir / p.name)
        before = img.size
        cropped = _crop_to_object(img, mask, pad_frac=0.25)
        crop_boxes[p.name] = {"original_size": before, "cropped_size": cropped.size,
                             "mask_fg_frac": float((np.asarray(mask) > 127).mean())}
        cropped.save(crop_dir / p.name, quality=95)

    out_cropped = Path("/tmp/out_cropped")
    out_uncropped = Path("/tmp/out_uncropped")
    preds_cropped = vggt_infer.infer_from_frame_dir(crop_dir, out_cropped, precision=precision)
    preds_uncropped = vggt_infer.infer_from_frame_dir(frames_dir, out_uncropped,
                                                       max_frames=n_frames, precision=precision)
    models_volume.commit()

    files = {}
    for tag, out_dir in (("cropped", out_cropped), ("uncropped", out_uncropped)):
        for f in sorted(out_dir.rglob("*.png")):
            files[f"{tag}/{f.relative_to(out_dir)}"] = f.read_bytes()
    for f in sorted(crop_dir.glob("*")):
        files[f"crop_input/{f.name}"] = f.read_bytes()
    for f in sorted(mask_dir.glob("*")):
        files[f"mask_debug/{f.name}"] = f.read_bytes()

    def _stats(preds):
        per_frame = []
        for i in range(len(preds.frame_names)):
            d, c = preds.depth_maps[i], preds.confidence_maps[i]
            valid = c >= 5.0
            per_frame.append({
                "frame": preds.frame_names[i],
                "valid_frac": float(valid.mean()),
                # The real question: does depth vary meaningfully WITHIN the
                # confidently-identified object region, or is it flat there?
                # Normalized by the object region's own bbox diagonal (in
                # pixels) so cropped/uncropped frames of different apparent
                # object size are comparable — a genuinely volumetric object
                # should show std that's a non-trivial fraction of its own
                # apparent size, a flat/silhouette-only depth should not.
                "depth_std_within_valid": float(d[valid].std()) if valid.any() else None,
                "depth_mean_within_valid": float(d[valid].mean()) if valid.any() else None,
            })
        return {
            "depth_std_overall": float(preds.depth_maps.std()),
            "confidence_mean": float(preds.confidence_maps.mean()),
            "per_frame": per_frame,
        }

    return {"job_id": job_id, "n_frames": len(paths), "crop_boxes": crop_boxes,
           "cropped_stats": _stats(preds_cropped), "uncropped_stats": _stats(preds_uncropped),
           "files": files}


@app.local_entrypoint()
def main(job_id: str = "phoenix01", n_frames: int = 4, precision: str = "auto"):
    result = run_crop_test.remote(job_id, n_frames, precision)
    out_dir = Path("outputs") / f"{job_id}-vggt-crop-test"
    for rel, blob in result["files"].items():
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)
    print("cropped:  ", result["cropped_stats"])
    print("uncropped:", result["uncropped_stats"])
    print("crop boxes:", result["crop_boxes"])
    print(f"debug images written to {out_dir}/")
