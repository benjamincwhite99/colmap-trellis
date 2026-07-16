"""Safe, atomic storage for isolated Stage 2 experiment artifacts."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

import numpy as np

from .contracts import CandidateSurface, EvaluationReport, ScaleRecord, SurfaceEvidence


class ArtifactError(RuntimeError):
    pass


def hash_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class RunArtifacts:
    def __init__(self, job_dir: str | Path, run_id: str):
        if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id):
            raise ArtifactError("run_id may contain only letters, digits, '-' and '_'")
        self.job_dir = Path(job_dir).resolve()
        self.root = (self.job_dir / "stage2" / "runs" / run_id).resolve()
        if self.job_dir not in self.root.parents:
            raise ArtifactError("run root escaped the job directory")
        for name in ("candidates", "evidence", "metrics", "debug", "steps", "aliases"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    def resolve(self, relative: str | Path) -> Path:
        path = (self.root / relative).resolve()
        if path != self.root and self.root not in path.parents:
            raise ArtifactError(f"artifact path escaped run root: {relative}")
        return path

    def write_json(self, relative: str | Path, value: Any) -> Path:
        path = self.resolve(relative)
        _atomic_bytes(path, json.dumps(value, indent=2, sort_keys=True, default=str).encode())
        return path

    def read_json(self, relative: str | Path) -> Any:
        return json.loads(self.resolve(relative).read_text())

    def write_scale(self, record: ScaleRecord) -> Path:
        return self.write_json("scale.json", record.to_dict())

    def write_candidate(self, candidate: CandidateSurface) -> Path:
        candidate.validate(self.job_dir)
        return self.write_json(f"candidates/{candidate.candidate_id}/candidate.json", candidate.to_dict())

    def write_evidence(self, name: str, evidence: SurfaceEvidence) -> Path:
        evidence.validate()
        path = self.resolve(f"evidence/{name}.npz")
        fd, tmp = tempfile.mkstemp(prefix=f".{name}.", suffix=".npz", dir=path.parent)
        os.close(fd)
        try:
            np.savez_compressed(tmp, **evidence.arrays())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        return path

    def write_evaluation(self, report: EvaluationReport) -> Path:
        return self.write_json(f"metrics/{report.candidate_id}.json", report.to_dict())

    def set_alias(self, alias: str, candidate_id: str) -> Path:
        if alias not in {"baseline", "candidate", "accepted"}:
            raise ArtifactError(f"unsupported candidate alias: {alias}")
        candidate = self.resolve(f"candidates/{candidate_id}/candidate.json")
        if not candidate.is_file():
            raise ArtifactError(f"cannot alias missing candidate: {candidate_id}")
        return self.write_json(f"aliases/{alias}.json", {"candidate_id": candidate_id})

    def get_alias(self, alias: str) -> str | None:
        path = self.resolve(f"aliases/{alias}.json")
        return self.read_json(path.relative_to(self.root))["candidate_id"] if path.is_file() else None

    @contextmanager
    def lock(self) -> Iterator[None]:
        lock = self.resolve(".run.lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise ArtifactError(f"run is already active: {self.root.name}") from exc
        try:
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            yield
        finally:
            lock.unlink(missing_ok=True)
