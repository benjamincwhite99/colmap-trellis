"""PixSfM existing-model refinement adapter."""

from pathlib import Path

from .base import run_command


def refine(input_model: Path, output_model: Path, image_dir: Path) -> dict:
    output_model.mkdir(parents=True, exist_ok=True)
    run_command(["python", "-m", "pixsfm.refine_colmap", str(input_model),
                 str(output_model), str(image_dir)])
    return {"input_model": str(input_model), "output_model": str(output_model),
            "image_dir": str(image_dir)}
