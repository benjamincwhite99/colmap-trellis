"""Surface-Gaussian training/render adapters used only as secondary witnesses."""

from pathlib import Path

from .base import run_command


def train_2dgs(dataset: Path, output: Path, extra: list[str] | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    run_command(["python", "train.py", "-s", str(dataset), "-m", str(output), *(extra or [])])
    return {"backend": "2dgs", "output": str(output), "authoritative_mesh": False}


def render_2dgs(dataset: Path, model: Path, output: Path) -> dict:
    run_command(["python", "render.py", "-s", str(dataset), "-m", str(model),
                 "--skip_train", "--skip_test", "--output", str(output)])
    return {"backend": "2dgs", "output": str(output),
            "imports": ["depth", "normal", "support"], "authoritative_mesh": False}


def train_gfsgs(dataset: Path, output: Path, command_module: str,
                extra: list[str] | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    run_command(["python", "-m", command_module, "--source", str(dataset),
                 "--output", str(output), *(extra or [])])
    return {"backend": "gfsgs", "output": str(output), "authoritative_mesh": False}
