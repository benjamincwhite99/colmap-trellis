"""Conservative uncontrolled-video photometric normal refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PhotometricResult:
    normal_residual: np.ndarray
    confidence: np.ndarray
    accepted: np.ndarray
    diagnostics: dict


def fit_exposure_lighting(intensity: np.ndarray, normals: np.ndarray,
                          valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Alternating robust Lambertian fit with per-frame exposure and light."""
    intensity = np.asarray(intensity, float)
    normals = np.asarray(normals, float)
    valid = np.asarray(valid, bool)
    views, samples = intensity.shape
    exposure = np.ones(views)
    lights = np.zeros((views, 3))
    albedo = np.nanmedian(np.where(valid, intensity, np.nan), axis=0)
    albedo = np.nan_to_num(albedo, nan=1.0)
    for _ in range(5):
        for view in range(views):
            keep = valid[view] & (albedo > 1e-5)
            if keep.sum() < 6:
                continue
            design = normals[keep] * albedo[keep, None]
            light, *_ = np.linalg.lstsq(design, intensity[view, keep] / exposure[view], rcond=None)
            lights[view] = light
            prediction = design @ light
            exposure[view] = np.median(intensity[view, keep] / np.maximum(prediction, 1e-6))
        shading = np.maximum(normals @ lights.T, 1e-6).T * exposure[:, None]
        ratios = np.where(valid, intensity / shading, np.nan)
        albedo = np.nanmedian(ratios, axis=0)
        albedo = np.clip(np.nan_to_num(albedo, nan=1.0), 1e-4, None)
    return exposure, lights


def estimate_normal_residual(intensity: np.ndarray, base_normals: np.ndarray,
                             valid: np.ndarray, mvs_confidence: np.ndarray,
                             split_ids: np.ndarray) -> PhotometricResult:
    intensity = np.asarray(intensity, float)
    normals = np.asarray(base_normals, float)
    valid = np.asarray(valid, bool)
    exposure, lights = fit_exposure_lighting(intensity, normals, valid)
    split_results = []
    for split in np.unique(split_ids):
        views = np.asarray(split_ids) == split
        residual = np.zeros_like(normals)
        supported = np.zeros(len(normals), bool)
        for sample in range(len(normals)):
            keep = views & valid[:, sample]
            if keep.sum() < 3:
                continue
            design = lights[keep] * exposure[keep, None]
            estimate, *_ = np.linalg.lstsq(design, intensity[keep, sample], rcond=None)
            if np.linalg.norm(estimate) <= 1e-8:
                continue
            estimate /= np.linalg.norm(estimate)
            residual[sample] = estimate - normals[sample]
            supported[sample] = True
        split_results.append((residual, supported))
    if len(split_results) < 2:
        return PhotometricResult(np.zeros_like(normals), np.zeros(len(normals)),
                                 np.zeros(len(normals), bool), {"reason": "fewer_than_two_splits"})
    residuals = np.asarray([r for r, _ in split_results])
    support = np.asarray([s for _, s in split_results])
    agreement = np.linalg.norm(residuals - np.median(residuals, axis=0), axis=-1).max(0)
    accepted = support.all(0) & (np.asarray(mvs_confidence) > 0)
    confidence = np.where(accepted, np.asarray(mvs_confidence) / (1 + 20 * agreement), 0)
    update = np.median(residuals, axis=0) * confidence[:, None]
    # If split agreement is poor the exact output is zero, not a guessed cue.
    update[confidence < 0.5] = 0
    accepted &= confidence >= 0.5
    return PhotometricResult(update, confidence, accepted,
                             {"exposure": exposure.tolist(), "lights": lights.tolist(),
                              "accepted_fraction": float(accepted.mean())})
