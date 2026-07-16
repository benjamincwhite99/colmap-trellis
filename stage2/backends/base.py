"""Safe subprocess adapter base."""

from dataclasses import dataclass
from pathlib import Path
import subprocess


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str
    stderr: str


def run_command(command: list[str], cwd: str | Path | None = None,
                timeout: float | None = None) -> CommandResult:
    proc = subprocess.run([str(x) for x in command], cwd=cwd, capture_output=True,
                          text=True, timeout=timeout)
    result = CommandResult([str(x) for x in command], proc.returncode, proc.stdout, proc.stderr)
    if proc.returncode:
        output = "\n".join(part for part in (proc.stdout[-3000:], proc.stderr[-3000:]) if part)
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(result.command)}\n{output}")
    return result
