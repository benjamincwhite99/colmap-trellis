"""LIMAP line-map adapter."""

from pathlib import Path

from .base import run_command


def reconstruct_lines(colmap_model: Path, image_dir: Path, output_dir: Path,
                      config: Path | None = None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    command = ["python", "-m", "limap.runners.line_triangulation",
               "--colmap_path", str(colmap_model), "--image_path", str(image_dir),
               "--output_dir", str(output_dir)]
    if config:
        command += ["--config", str(config)]
    run_command(command)
    return {"output": str(output_dir), "camera_source": "colmap"}


def activation_report(line_support_counts, projected_lengths) -> dict:
    """Record inputs only; activation threshold is benchmark-calibrated."""
    return {"line_count": len(line_support_counts),
            "support_counts": list(line_support_counts),
            "projected_lengths": list(projected_lengths),
            "activation": "pending_benchmark_threshold"}
