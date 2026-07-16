"""Capability and license gates for Stage 2 backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
import importlib.util
import shutil
import subprocess
from typing import Iterable


class Eligibility(str, Enum):
    PRODUCTION = "production_eligible"
    EVALUATION = "evaluation_only"
    BLOCKED = "blocked"


@dataclass
class DependencySpec:
    name: str
    eligibility: Eligibility
    license: str | None
    executable: str | None = None
    python_module: str | None = None
    required_help_tokens: tuple[str, ...] = ()
    checkpoint: str | None = None
    checkpoint_license: str | None = None
    transitive_notes: list[str] = field(default_factory=list)


@dataclass
class CapabilityResult:
    name: str
    available: bool
    cleared: bool
    eligibility: str
    version: str | None
    errors: list[str]
    spec: dict


DEPENDENCIES = {
    "colmap": DependencySpec("colmap", Eligibility.PRODUCTION, "BSD-3-Clause", "colmap"),
    "openmvs_refine": DependencySpec(
        "openmvs_refine", Eligibility.EVALUATION, "AGPL-3.0", "RefineMesh",
        required_help_tokens=("regularity-weight", "rigidity-elasticity-ratio")),
    "gluemap": DependencySpec("gluemap", Eligibility.EVALUATION, "BSD-3-Clause", python_module="gluemap"),
    "da3_base": DependencySpec(
        "da3_base", Eligibility.EVALUATION, "Apache-2.0", python_module="depth_anything_3",
        checkpoint="depth-anything/DA3-BASE", checkpoint_license="Apache-2.0"),
    "pixsfm": DependencySpec("pixsfm", Eligibility.EVALUATION, "Apache-2.0", python_module="pixsfm"),
    "roma": DependencySpec("roma", Eligibility.EVALUATION, "MIT", python_module="romatch", checkpoint_license=None),
    "limap": DependencySpec("limap", Eligibility.EVALUATION, "BSD-3-Clause", python_module="limap"),
    "cumvs": DependencySpec("cumvs", Eligibility.EVALUATION, "Apache-2.0", "app_patch_match_mvs"),
    "casdiffmvs": DependencySpec(
        "casdiffmvs", Eligibility.EVALUATION, "Apache-2.0", python_module="models",
        checkpoint="casdiffmvs_blendedmvg", checkpoint_license=None,
        transitive_notes=["Run in an isolated repository environment; generic 'models' is not a global install contract."]),
    "cotracker": DependencySpec("cotracker", Eligibility.BLOCKED, "CC-BY-NC"),
    "openvdb": DependencySpec("openvdb", Eligibility.PRODUCTION, "Apache-2.0",
                              python_module="openvdb|pyopenvdb"),
    "reconviagen": DependencySpec(
        "reconviagen", Eligibility.EVALUATION, "MIT", checkpoint="Stable-X/vggt-object-v0-1",
        checkpoint_license=None),
    "2dgs": DependencySpec("2dgs", Eligibility.EVALUATION, None),
    "gfs_gs": DependencySpec("gfs_gs", Eligibility.EVALUATION, None),
    "neuralangelo": DependencySpec("neuralangelo", Eligibility.EVALUATION, "NVIDIA Source Code License"),
}


def probe(spec: DependencySpec) -> CapabilityResult:
    errors: list[str] = []
    version = None
    available = True
    if spec.license is None:
        errors.append("code license is unresolved")
    if spec.checkpoint and not spec.checkpoint_license:
        errors.append(f"checkpoint license is unresolved: {spec.checkpoint}")
    if spec.eligibility == Eligibility.BLOCKED:
        errors.append("dependency is policy/license blocked")
    if spec.executable:
        exe = shutil.which(spec.executable)
        if not exe:
            available = False
            errors.append(f"executable not found: {spec.executable}")
        else:
            proc = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=20)
            text = proc.stdout + proc.stderr
            version = next((line.strip() for line in text.splitlines() if line.strip()), None)
            for token in spec.required_help_tokens:
                if token not in text:
                    available = False
                    errors.append(f"required CLI option missing: {token}")
    if spec.python_module:
        modules = spec.python_module.split("|")
        if not any(importlib.util.find_spec(module) is not None for module in modules):
            available = False
            errors.append(f"Python module not found (any of): {', '.join(modules)}")
    elif not spec.executable:
        available = False
        errors.append("no local capability probe is configured")
    cleared = spec.license is not None and not (
        spec.checkpoint and not spec.checkpoint_license) and spec.eligibility != Eligibility.BLOCKED
    return CapabilityResult(spec.name, available, cleared, spec.eligibility.value,
                            version, errors, asdict(spec))


def audit(names: Iterable[str] | None = None) -> dict[str, dict]:
    selected = names or DEPENDENCIES.keys()
    return {name: asdict(probe(DEPENDENCIES[name])) for name in selected}


def require(name: str, production: bool = False) -> CapabilityResult:
    result = probe(DEPENDENCIES[name])
    if not result.available:
        raise RuntimeError(f"dependency {name} is unavailable: {'; '.join(result.errors)}")
    if result.eligibility == Eligibility.BLOCKED.value:
        raise RuntimeError(f"dependency {name} is blocked: {'; '.join(result.errors)}")
    if production and result.eligibility != Eligibility.PRODUCTION.value:
        raise RuntimeError(f"dependency {name} is not production eligible ({result.eligibility})")
    if production and not result.cleared:
        raise RuntimeError(f"dependency {name} is not license-cleared: {'; '.join(result.errors)}")
    return result
