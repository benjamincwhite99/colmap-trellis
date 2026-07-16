"""Content-addressed DAG runner for Stage 2 experiment branches."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import inspect
import json
from pathlib import Path
import platform
import time
from typing import Any, Callable

from .artifacts import RunArtifacts, hash_file
from .contracts import ScaleRecord, stable_id


StepFn = Callable[["StepContext"], dict[str, Any] | None]


@dataclass
class ExperimentStep:
    name: str
    run: StepFn
    dependencies: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepContext:
    artifacts: RunArtifacts
    step: ExperimentStep
    upstream: dict[str, dict[str, Any]]
    held_out_frames: tuple[str, ...] = ()

    def output_path(self, relative: str) -> Path:
        path = self.artifacts.resolve(f"steps/{self.step.name}/{relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def conditioning_paths(self, paths: list[str | Path]) -> list[Path]:
        held = set(self.held_out_frames)
        return [Path(path) for path in paths if Path(path).name not in held]

    def assert_no_held_out(self, paths: list[str | Path]) -> None:
        leaked = sorted({Path(path).name for path in paths} & set(self.held_out_frames))
        if leaked:
            raise RuntimeError(f"held-out leakage in step {self.step.name}: {leaked}")


class Stage2Runner:
    def __init__(self, job_dir: str | Path, run_id: str, profile: str,
                 held_out_frames: list[str], seeds: list[int], scale: ScaleRecord,
                 dependency_report: dict[str, Any] | None = None,
                 input_paths: list[str | Path] | None = None,
                 code_paths: list[str | Path] | tuple[str | Path, ...] | None = None):
        self.artifacts = RunArtifacts(job_dir, run_id)
        self.profile = profile
        self.held_out_frames = list(held_out_frames)
        self.seeds = list(seeds)
        self.scale = scale.validate()
        self.dependency_report = dependency_report or {}
        self.input_paths = [Path(path).resolve() for path in (input_paths or [])]
        self.code_paths = tuple(Path(path) for path in code_paths) if code_paths is not None else None
        self.steps: dict[str, ExperimentStep] = {}

    def add(self, step: ExperimentStep) -> None:
        if step.name in self.steps:
            raise ValueError(f"duplicate experiment step: {step.name}")
        missing = [d for d in step.dependencies if d not in self.steps]
        if missing:
            raise ValueError(f"step {step.name} has unregistered dependencies: {missing}")
        self.steps[step.name] = step

    def _cache_key(self, step: ExperimentStep, upstream: dict[str, dict]) -> str:
        input_hashes = {}
        for value in step.inputs:
            path = Path(value)
            input_hashes[str(path.resolve())] = hash_file(path) if path.is_file() else None
        try:
            source = inspect.getsource(step.run)
        except (OSError, TypeError):
            source = repr(step.run)
        value = {
            "name": step.name,
            "config": step.config,
            "inputs": input_hashes,
            "upstream": {k: v.get("cache_key") for k, v in upstream.items()},
            "implementation": sha256(source.encode()).hexdigest(),
            "profile": self.profile,
            "held_out": self.held_out_frames,
            "seeds": self.seeds,
            "scale": self.scale.to_dict(),
            "dependencies": self.dependency_report,
        }
        return stable_id("step", value, 32)

    def _manifest(self) -> dict[str, Any]:
        input_hashes = {str(path): hash_file(path) for path in self.input_paths if path.is_file()}
        package_root = Path(__file__).resolve().parent
        if self.code_paths is None:
            package_paths = sorted(package_root.rglob("*.py"))
            code_scope: str | list[str] = "all"
        else:
            package_paths = []
            for relative in self.code_paths:
                path = (package_root / relative).resolve()
                try:
                    path.relative_to(package_root)
                except ValueError as exc:
                    raise ValueError(f"Stage 2 code path leaves the package: {relative}") from exc
                if not path.is_file():
                    raise FileNotFoundError(f"Stage 2 code path is missing: {relative}")
                package_paths.append(path)
            package_paths = sorted(set(package_paths))
            code_scope = [path.relative_to(package_root).as_posix() for path in package_paths]
        code_hashes = {path.relative_to(package_root).as_posix(): hash_file(path)
                       for path in package_paths}
        return {
            "schema_version": 1,
            "run_id": self.artifacts.root.name,
            "profile": self.profile,
            "held_out_frames": self.held_out_frames,
            "seeds": self.seeds,
            "scale": self.scale.to_dict(),
            "dependencies": self.dependency_report,
            "inputs": input_hashes,
            "code": {"stage2_sha256": stable_id("code", code_hashes, 32),
                     "scope": code_scope, "files": code_hashes},
            "environment": {"python": platform.python_version(), "platform": platform.platform()},
            "steps": list(self.steps),
        }

    def run(self, targets: list[str] | None = None) -> dict[str, dict[str, Any]]:
        selected = set(targets or self.steps)
        unknown = selected - self.steps.keys()
        if unknown:
            raise ValueError(f"unknown targets: {sorted(unknown)}")
        # Expand the full transitive prerequisite closure.
        stack = list(selected)
        while stack:
            name = stack.pop()
            for dependency in self.steps[name].dependencies:
                if dependency not in selected:
                    selected.add(dependency)
                    stack.append(dependency)
        results: dict[str, dict[str, Any]] = {}
        with self.artifacts.lock():
            manifest = self._manifest()
            manifest_path = self.artifacts.resolve("manifest.json")
            if manifest_path.exists():
                previous = json.loads(manifest_path.read_text())
                immutable = ("run_id", "profile", "held_out_frames", "seeds", "scale",
                             "inputs", "code", "dependencies")
                changed = [key for key in immutable if previous.get(key) != manifest.get(key)]
                if changed:
                    raise RuntimeError(f"run manifest is immutable; changed fields: {changed}")
            self.artifacts.write_json("manifest.json", manifest)
            self.artifacts.write_scale(self.scale)
            for name, step in self.steps.items():
                if name not in selected:
                    continue
                upstream = {d: results[d] for d in step.dependencies}
                key = self._cache_key(step, upstream)
                record_path = f"steps/{name}/step.json"
                path = self.artifacts.resolve(record_path)
                if path.exists():
                    previous = json.loads(path.read_text())
                    outputs_exist = all(self.artifacts.resolve(p).exists() for p in previous.get("outputs", []))
                    if previous.get("cache_key") == key and previous.get("status") == "succeeded" and outputs_exist:
                        results[name] = {**previous, "status": "cached"}
                        continue
                started = time.time()
                ctx = StepContext(self.artifacts, step, upstream, tuple(self.held_out_frames))
                try:
                    payload = step.run(ctx) or {}
                    outputs = [str(Path(p)) for p in payload.pop("outputs", [])]
                    for output in outputs:
                        if not self.artifacts.resolve(output).exists():
                            raise RuntimeError(f"step {name} declared missing output: {output}")
                except Exception as exc:
                    # Failed records make an interrupted run auditable, but are
                    # never cache hits.  A later invocation retries this step.
                    self.artifacts.write_json(record_path, {
                        "name": name, "status": "failed", "cache_key": key,
                        "duration_s": round(time.time() - started, 3),
                        "outputs": [], "metrics": {},
                        "error": {"type": type(exc).__name__, "message": str(exc)},
                    })
                    raise
                record = {
                    "name": name, "status": "succeeded", "cache_key": key,
                    "duration_s": round(time.time() - started, 3),
                    "outputs": outputs, "metrics": payload,
                }
                self.artifacts.write_json(record_path, record)
                results[name] = record
        return results
