"""Regional generation planning and confidence-aware SDF stitching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TileRegion:
    region_id: str
    face_ids: np.ndarray
    core_weight: np.ndarray
    frame_names: list[str]


def plan_regions(mesh, face_patch_ids: np.ndarray, patch_coverage: np.ndarray,
                 frame_names: list[str], max_regions: int = 4) -> list[TileRegion]:
    patches = np.unique(face_patch_ids)
    patch_quality = np.max(patch_coverage, axis=0)
    chosen = patches[np.argsort(patch_quality)[-min(max_regions, len(patches)):]]
    regions = []
    for patch in chosen:
        face_ids = np.flatnonzero(face_patch_ids == patch)
        if not len(face_ids):
            continue
        best_views = np.argsort(patch_coverage[:, int(np.where(patches == patch)[0][0])])[-16:]
        # Boundary faces receive zero core authority; the master SDF feathers overlap.
        boundary = np.zeros(len(face_ids), bool)
        selected_set = set(int(x) for x in face_ids)
        for local, face in enumerate(face_ids):
            neighbours = mesh.face_adjacency[np.any(mesh.face_adjacency == face, axis=1)]
            if any(int(n) not in selected_set for n in neighbours.ravel() if int(n) != face):
                boundary[local] = True
        weight = np.ones(len(face_ids)); weight[boundary] = 0
        regions.append(TileRegion(f"region_{int(patch):03d}", face_ids, weight,
                                  [frame_names[i] for i in sorted(best_views)]))
    return regions


def stitch_tile_observations(master_sdf, tile_points: np.ndarray, tile_normals: np.ndarray,
                             tile_confidence: np.ndarray, core_weight: np.ndarray) -> None:
    confidence = np.asarray(tile_confidence, float) * np.asarray(core_weight, float)
    master_sdf.integrate_oriented_points(tile_points, tile_normals, confidence,
                                        source="prior", frequency_band="low")
