"""Geometrically gated temporal-restoration evidence."""

import numpy as np


def restoration_variance(original: np.ndarray, forward: np.ndarray,
                         backward: np.ndarray, interleaved: np.ndarray) -> dict:
    stack = np.asarray([forward, backward, interleaved], float)
    mean = stack.mean(0)
    variance = stack.var(0).mean(-1)
    change = np.linalg.norm(mean - np.asarray(original, float), axis=-1)
    return {"restored": mean, "variance": variance, "change": change}


def geometric_gate(original: np.ndarray, restored: np.ndarray, variance: np.ndarray,
                   reprojection_error: np.ndarray, independent_consistency: np.ndarray,
                   max_variance: float, max_reprojection_error: float) -> tuple[np.ndarray, np.ndarray]:
    consistent = (np.asarray(variance) <= max_variance) & \
                 (np.asarray(reprojection_error) <= max_reprojection_error) & \
                 np.asarray(independent_consistency, bool)
    result = np.where(consistent[..., None], restored, original)
    return result, consistent


def palindrome_splits(n_frames: int) -> dict[str, list[int]]:
    return {"forward": list(range(n_frames)), "backward": list(reversed(range(n_frames))),
            "even": list(range(0, n_frames, 2)), "odd": list(range(1, n_frames, 2))}
