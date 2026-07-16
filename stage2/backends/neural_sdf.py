"""Per-object neural SDF evaluation adapter."""

from pathlib import Path

from .base import run_command


def train(config: Path, logdir: Path, gpus: int = 1) -> dict:
    logdir.mkdir(parents=True, exist_ok=True)
    run_command(["torchrun", f"--nproc_per_node={gpus}", "train.py",
                 "--logdir", str(logdir), "--config", str(config)])
    return {"backend": "neural_sdf", "logdir": str(logdir), "gpus": gpus,
            "authoritative_mesh": False}


def export_observations(command: list[str], output: Path) -> dict:
    run_command(command)
    if not output.exists():
        raise RuntimeError("neural SDF export did not produce the requested observation archive")
    return {"output": str(output), "channels": ["sdf", "depth", "normal", "support"]}
