"""Record-only detection of stable intrinsic/exposure segments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibrationSegment:
    segment_id: int
    start_index: int
    stop_index: int
    reasons: list[str]


def segment_telemetry(records: list[dict], focal_jump_fraction: float,
                      coverage_jump_fraction: float, exposure_jump: float) -> list[CalibrationSegment]:
    """Thresholds are explicit inputs so benchmark calibration cannot be hidden."""
    if not records:
        return []
    boundaries: dict[int, list[str]] = {}
    for i in range(1, len(records)):
        before, after = records[i - 1], records[i]
        reasons = []
        for key, threshold in (("focal_proxy", focal_jump_fraction),
                               ("object_coverage", coverage_jump_fraction)):
            a, b = before.get(key), after.get(key)
            if a is not None and b is not None and abs(float(b) - float(a)) / max(abs(float(a)), 1e-8) > threshold:
                reasons.append(key)
        a, b = before.get("mean_luminance"), after.get("mean_luminance")
        if a is not None and b is not None and abs(float(b) - float(a)) > exposure_jump:
            reasons.append("exposure")
        if before.get("dimensions") != after.get("dimensions"):
            reasons.append("dimensions")
        if reasons:
            boundaries[i] = reasons
    starts = [0, *sorted(boundaries), len(records)]
    return [CalibrationSegment(i, starts[i], starts[i + 1], boundaries.get(starts[i], []))
            for i in range(len(starts) - 1)]


def camera_group_assignments(frame_names: list[str], segments: list[CalibrationSegment]) -> dict[str, int]:
    """Return camera IDs for COLMAP database setup without mutating a database.

    The caller creates one shared-intrinsic camera per returned group. Segment
    ranges must cover every frame exactly once, preventing silent fallback to a
    single camera when telemetry was segmented.
    """
    assignments: dict[str, int] = {}
    covered = np.zeros(len(frame_names), dtype=bool)
    for segment in segments:
        if not 0 <= segment.start_index < segment.stop_index <= len(frame_names):
            raise ValueError("calibration segment lies outside the frame list")
        if covered[segment.start_index:segment.stop_index].any():
            raise ValueError("calibration segments overlap")
        covered[segment.start_index:segment.stop_index] = True
        for index in range(segment.start_index, segment.stop_index):
            assignments[frame_names[index]] = int(segment.segment_id)
    if len(frame_names) and not covered.all():
        raise ValueError("calibration segments do not cover every frame")
    return assignments
