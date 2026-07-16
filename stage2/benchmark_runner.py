"""Controlled Stage 2 comparison aggregation and physical-inspection audit."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ComparisonInvariant:
    orientation_id: str
    scale_record_id: str
    triangle_budget: int
    camera_set_id: str
    held_out_frames: tuple[str, ...]
    seeds: tuple[int, ...]


def validate_comparability(records: list[dict[str, Any]]) -> ComparisonInvariant:
    if not records:
        raise ValueError("comparison has no records")
    keys = ("orientation_id", "scale_record_id", "triangle_budget", "camera_set_id",
            "held_out_frames", "seeds")
    reference = {key: records[0].get(key) for key in keys}
    for index, record in enumerate(records[1:], 1):
        changed = [key for key in keys if record.get(key) != reference[key]]
        if changed:
            raise ValueError(f"comparison record {index} changes invariants: {changed}")
    if not reference["held_out_frames"]:
        raise ValueError("comparison requires pre-reserved held-out frames")
    return ComparisonInvariant(
        str(reference["orientation_id"]), str(reference["scale_record_id"]),
        int(reference["triangle_budget"]), str(reference["camera_set_id"]),
        tuple(reference["held_out_frames"]), tuple(int(x) for x in reference["seeds"]),
    )


def _metric(record: dict[str, Any], dotted: str) -> float | None:
    value: Any = record.get("metrics", {})
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    try:
        result = float(value)
        return result if np.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def summarize_comparison(records: list[dict[str, Any]], metrics: list[str],
                         baseline_variant: str) -> dict[str, Any]:
    invariant = validate_comparability(records)
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record["variant"]), []).append(record)
    if baseline_variant not in grouped:
        raise ValueError(f"baseline variant is missing: {baseline_variant}")
    summary: dict[str, Any] = {}
    for variant, runs in sorted(grouped.items()):
        metric_summary = {}
        for metric in metrics:
            values = np.asarray([value for run in runs if (value := _metric(run, metric)) is not None])
            metric_summary[metric] = {
                "n": int(len(values)),
                "mean": float(values.mean()) if len(values) else None,
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                "p50": float(np.quantile(values, 0.5)) if len(values) else None,
                "p95": float(np.quantile(values, 0.95)) if len(values) else None,
            }
        summary[variant] = {"runs": len(runs), "metrics": metric_summary}
    return {"invariants": invariant.__dict__, "baseline": baseline_variant,
            "variants": summary}


def validate_physical_inspection(record: dict[str, Any]) -> dict[str, Any]:
    required = ("slicer_accepted", "dimensions_checked", "landmarks_checked",
                "thin_features_survived", "inspector", "inspection_date")
    missing = [key for key in required if record.get(key) in {None, ""}]
    if missing:
        raise ValueError(f"physical inspection is incomplete: {missing}")
    return {"complete": True, "passed": bool(
        record["slicer_accepted"] and record["dimensions_checked"] and
        record["landmarks_checked"] and record["thin_features_survived"])}


def load_records(paths: list[str | Path]) -> list[dict[str, Any]]:
    return [json.loads(Path(path).read_text()) for path in paths]
