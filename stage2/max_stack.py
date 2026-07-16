"""Maximum-quality Stage 2 DAG assembly."""

from __future__ import annotations

from .runner import ExperimentStep, Stage2Runner


STACK_ORDER = (
    "capture_audit", "keyframe_sfm", "auxiliary_registration", "native_patch_views",
    "temporal_restore", "dense_candidates", "surface_evidence", "master_sdf",
    "prior_completion", "adaptive_extract", "record_only_evaluation",
)


def assemble(runner: Stage2Runner, implementations: dict,
             dependencies: dict[str, tuple[str, ...]] | None = None) -> Stage2Runner:
    missing = [name for name in STACK_ORDER if name not in implementations]
    if missing:
        raise ValueError(f"maximum stack has no implementation for: {missing}")
    previous = None
    for name in STACK_ORDER:
        prerequisites = ((previous,) if previous else ())
        if dependencies is not None:
            prerequisites = dependencies.get(name, prerequisites)
        runner.add(ExperimentStep(name, implementations[name], dependencies=prerequisites))
        previous = name
    return runner


def provenance_audit(surface_evidence) -> dict:
    surface_evidence.validate()
    covered = (surface_evidence.support_count > 0) | \
              (surface_evidence.confidence_class.astype(str) == "prior_only")
    missing = surface_evidence.sample_ids[~covered]
    return {"complete": not len(missing), "missing_sample_ids": missing.tolist(),
            "samples": len(surface_evidence.sample_ids)}
