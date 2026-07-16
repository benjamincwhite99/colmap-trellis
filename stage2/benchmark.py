"""Benchmark catalog, result aggregation, and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


REQUIRED_CATEGORIES = {
    "flat_manufactured", "smooth_organic", "shallow_relief", "dent_asymmetry",
    "thin_opening", "reflective", "textureless", "repeated_pattern",
    "familiar", "unusual_handmade", "poor_capture",
}


def validate_catalog(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text())
    objects = value.get("objects", [])
    if not 15 <= len(objects) <= 30:
        raise ValueError("benchmark must contain 15-30 objects")
    ids = [item.get("id") for item in objects]
    if len(set(ids)) != len(ids) or any(not value for value in ids):
        raise ValueError("benchmark object IDs must be unique and non-empty")
    categories = {category for item in objects for category in item.get("categories", [])}
    missing = REQUIRED_CATEGORIES - categories
    if missing:
        raise ValueError(f"benchmark is missing categories: {sorted(missing)}")
    for item in objects:
        if item.get("customer_input") != "ordinary_phone_video":
            raise ValueError(f"{item['id']} violates the capture contract")
        if not item.get("ground_truth", {}).get("scale_record"):
            raise ValueError(f"{item['id']} has no fixed ground-truth scale record")
    return {"objects": len(objects), "categories": sorted(categories)}


def calibrate_one_sided_threshold(baseline: np.ndarray, quantile: float = 0.99,
                                  higher_is_better: bool = False) -> dict:
    values = np.asarray(baseline, float)
    values = values[np.isfinite(values)]
    if len(values) < 10:
        raise ValueError("threshold calibration requires at least ten baseline observations")
    threshold = np.quantile(values, 1 - quantile if higher_is_better else quantile)
    return {"threshold": float(threshold), "quantile": quantile,
            "higher_is_better": higher_is_better, "samples": len(values)}


def outside_variance_envelope(baseline_runs: np.ndarray, candidate: float,
                              higher_is_better: bool) -> bool:
    values = np.asarray(baseline_runs, float)
    lo, hi = np.quantile(values, [0.025, 0.975])
    return bool(candidate > hi if higher_is_better else candidate < lo)
