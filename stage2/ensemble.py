"""Independent-estimator and temporal-split cross-examination."""

import numpy as np


def observation_consensus(values: np.ndarray, valid: np.ndarray,
                          independence_groups: np.ndarray) -> dict:
    """Values are estimators/splits x samples; groups prevent double-counting."""
    values = np.asarray(values, float)
    valid = np.asarray(valid, bool)
    groups = np.asarray(independence_groups)
    if values.shape != valid.shape or values.shape[0] != len(groups):
        raise ValueError("ensemble arrays do not align")
    group_values, group_valid = [], []
    for group in np.unique(groups):
        idx = groups == group
        group_values.append(np.nanmedian(np.where(valid[idx], values[idx], np.nan), axis=0))
        group_valid.append(np.any(valid[idx], axis=0))
    grouped = np.asarray(group_values)
    group_valid = np.asarray(group_valid)
    median = np.nanmedian(np.where(group_valid, grouped, np.nan), axis=0)
    variance = np.nanvar(np.where(group_valid, grouped, np.nan), axis=0)
    support = group_valid.sum(0)
    confidence = (1 - np.exp(-support / 2)) / (1 + np.nan_to_num(variance, nan=np.inf))
    return {"value": median, "variance": variance, "independent_support": support,
            "confidence": np.nan_to_num(confidence)}
