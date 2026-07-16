"""Spatial-frequency escrow for auditable geometry updates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import FrequencyBand


@dataclass
class FrequencyLayer:
    band: FrequencyBand
    displacement: np.ndarray
    support_count: np.ndarray
    source_method: np.ndarray

    def validate(self, n_vertices: int) -> "FrequencyLayer":
        self.band = FrequencyBand(self.band)
        self.displacement = np.asarray(self.displacement, float)
        self.support_count = np.asarray(self.support_count, int)
        self.source_method = np.asarray(self.source_method)
        if self.displacement.shape != (n_vertices, 3):
            raise ValueError("frequency displacement shape does not match vertices")
        if self.support_count.shape != (n_vertices,) or self.source_method.shape != (n_vertices,):
            raise ValueError("frequency provenance shape does not match vertices")
        if self.band == FrequencyBand.HIGH and np.any(
                (np.linalg.norm(self.displacement, axis=1) > 0) & (self.support_count < 2)):
            raise ValueError("high-frequency motion requires repeated support")
        return self


def recompose(base_vertices: np.ndarray, layers: list[FrequencyLayer]) -> np.ndarray:
    result = np.asarray(base_vertices, float).copy()
    for layer in layers:
        result += layer.validate(len(result)).displacement
    return result
