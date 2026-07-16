"""GLUEMAP experiment adapter; no pose-graph averaging."""

from pathlib import Path

from .base import run_command


def reconstruct(config: Path, image_dir: Path, output_dir: Path,
                backbone: str, checkpoint_licenses: dict[str, str] | None,
                executable: str = "gluemap-demo", intrinsics_mode: str = "SHARED") -> dict:
    required = {"backbone", "retrieval", "tracker"}
    licenses = checkpoint_licenses or {}
    missing = sorted(required - {name for name, value in licenses.items() if value})
    if missing:
        raise RuntimeError(f"GLUEMAP checkpoints are not license-cleared: {', '.join(missing)}")
    if intrinsics_mode not in {"SHARED", "PER_FOLDER", "PER_CAMERA"}:
        raise ValueError("unsupported GLUEMAP intrinsics mode")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_command([executable, "--config", str(config),
                 "--images_path", str(image_dir), "--write_path", str(output_dir),
                 "--intrinsics_mode", intrinsics_mode, "--chosen_model", backbone])
    candidates = [output_dir / "sparse", output_dir / "sparse" / "0", output_dir]
    model = next((path for path in candidates
                  if (path / "cameras.bin").is_file() and (path / "images.bin").is_file()), None)
    if model is None:
        raise RuntimeError("GLUEMAP produced no COLMAP sparse model")
    return {"output": str(output_dir), "backbone": backbone, "pairing": "sequential",
            "checkpoint_licenses": licenses, "intrinsics_mode": intrinsics_mode,
            "model": str(model), "pose_graph_averaged_with_colmap": False}


def branch_policy() -> tuple[str, ...]:
    return "colmap", "gluemap_dense", "gluemap_recover_missing_colmap"
