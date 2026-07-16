"""Stage 2 evidence-accounted reconstruction experiments.

This package is intentionally independent from the production stage list in
``reconstruction_pipeline.py``.  Callers opt into a Stage2Run and all outputs
are written below ``<job>/stage2/runs/<run_id>``.
"""

from .contracts import (
    CandidateSurface,
    CoordinateFrame,
    EvaluationReport,
    ScaleRecord,
    SurfaceEvidence,
    TransformRecord,
)

__all__ = [
    "CandidateSurface",
    "CoordinateFrame",
    "EvaluationReport",
    "ScaleRecord",
    "SurfaceEvidence",
    "TransformRecord",
]
