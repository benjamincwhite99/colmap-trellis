"""View-dependent appearance as negative geometry evidence."""

import numpy as np


def exposure_normalize(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, float)
    luminance = samples.mean(axis=-1)
    scale = np.nanmedian(luminance, axis=0, keepdims=True)
    per_view = np.nanmedian(luminance, axis=1, keepdims=True)
    factor = np.divide(scale, per_view, out=np.ones_like(per_view), where=per_view > 1e-6)
    return np.clip(samples * factor[..., None], 0, 1)


def appearance_stability(samples: np.ndarray, valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Samples are ``views x samples x RGB`` in [0,1]."""
    values = exposure_normalize(samples)
    if valid is not None:
        values = np.where(np.asarray(valid, bool)[..., None], values, np.nan)
    median = np.nanmedian(values, axis=0)
    residual = np.nanmedian(np.linalg.norm(values - median[None], axis=-1), axis=0)
    saturation = np.nanmean((values.max(-1) > 0.98) | (values.min(-1) < 0.02), axis=0)
    stability = np.exp(-5.0 * np.nan_to_num(residual, nan=1.0)) * (1.0 - saturation)
    return {"median_rgb": median, "view_residual": residual,
            "saturation_fraction": saturation, "appearance_stability": np.clip(stability, 0, 1)}
