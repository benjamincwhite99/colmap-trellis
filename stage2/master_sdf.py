"""Evidence-aware narrow-band signed-distance master surface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


SOURCE_BITS = {"prior": 1, "colmap": 2, "cumvs": 4, "temporal": 8,
               "gaussian": 16, "neural_sdf": 32, "photometric": 64,
               "da3": 128, "casdiffmvs": 256, "vggt": 512}
FREQUENCY_CODES = {"low": 0, "mid": 1, "high": 2, "repair": 3}
MAX_DENSE_VOXELS = 64_000_000


@dataclass
class SparseEvidenceSDF:
    origin: np.ndarray
    voxel_size: float
    coordinates: np.ndarray
    sdf: np.ndarray
    weight: np.ndarray
    variance: np.ndarray
    source_bits: np.ndarray
    frequency_band: np.ndarray
    prior_only: np.ndarray

    @classmethod
    def empty(cls, origin, voxel_size: float):
        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        return cls(np.asarray(origin, float), float(voxel_size), np.empty((0, 3), np.int32),
                   np.empty(0), np.empty(0), np.empty(0), np.empty(0, np.uint32),
                   np.empty(0, np.uint8), np.empty(0, bool))

    def validate(self) -> "SparseEvidenceSDF":
        n = len(self.coordinates)
        if np.asarray(self.coordinates).shape != (n, 3):
            raise ValueError("SDF coordinates must be n x 3")
        for name in ("sdf", "weight", "variance", "source_bits", "frequency_band", "prior_only"):
            if np.asarray(getattr(self, name)).shape != (n,):
                raise ValueError(f"SDF channel {name} length mismatch")
        if len(np.unique(self.coordinates, axis=0)) != n:
            raise ValueError("SDF coordinates must be unique")
        if np.any(self.weight < 0) or np.any(self.variance < 0):
            raise ValueError("SDF weights/variance must be non-negative")
        measured_mask = np.uint32(~np.uint32(SOURCE_BITS["prior"]))
        if np.any(self.prior_only & ((self.source_bits & measured_mask) != 0)):
            raise ValueError("prior-only voxels contain measured source bits")
        return self

    def _as_map(self):
        return {tuple(int(x) for x in c): i for i, c in enumerate(self.coordinates)}

    def integrate_oriented_points(self, points: np.ndarray, normals: np.ndarray,
                                  confidence: np.ndarray, source: str,
                                  frequency_band: str, truncation_voxels: int = 4,
                                  estimator_variance: np.ndarray | None = None) -> None:
        if source not in SOURCE_BITS or frequency_band not in FREQUENCY_CODES:
            raise ValueError("unknown SDF source or frequency band")
        p, n = np.asarray(points, float), np.asarray(normals, float)
        confidence = np.asarray(confidence, float).reshape(-1)
        if p.shape != n.shape or p.shape != (len(confidence), 3):
            raise ValueError("oriented point arrays do not align")
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.divide(n, length, out=np.zeros_like(n), where=length > 1e-12)
        estimator_variance = (np.zeros(len(p)) if estimator_variance is None
                              else np.asarray(estimator_variance, float))
        if estimator_variance.shape != (len(p),) or np.any(estimator_variance < 0):
            raise ValueError("estimator variance must be non-negative and align with points")
        confidence = np.clip(confidence, 0, 1)
        valid = (confidence > 0) & np.isfinite(p).all(1) & np.isfinite(n).all(1) & \
            (np.linalg.norm(n, axis=1) > 1e-12) & np.isfinite(estimator_variance)
        if not valid.any():
            return
        p, n = p[valid], n[valid]
        confidence, estimator_variance = confidence[valid], estimator_variance[valid]
        offsets = np.arange(-truncation_voxels, truncation_voxels + 1, dtype=float)
        samples = p[None, :, :] + n[None, :, :] * (
            offsets[:, None, None] * self.voxel_size)
        new_coordinates = np.rint((samples - self.origin) / self.voxel_size).astype(
            np.int32).reshape(-1, 3)
        new_sdf = np.repeat(offsets * self.voxel_size, len(p))
        new_weight = np.tile(confidence, len(offsets))
        new_variance = np.tile(estimator_variance, len(offsets))
        count = len(new_coordinates)
        all_coordinates = np.concatenate([self.coordinates, new_coordinates])
        values = np.concatenate([self.sdf, new_sdf])
        weights = np.concatenate([self.weight, new_weight])
        variances = np.concatenate([self.variance, new_variance])
        bits_in = np.concatenate([
            self.source_bits, np.full(count, SOURCE_BITS[source], np.uint32)])
        bands_in = np.concatenate([
            self.frequency_band,
            np.full(count, FREQUENCY_CODES[frequency_band], np.uint8)])
        prior_in = np.concatenate([
            self.prior_only, np.full(count, source == "prior", bool)])

        coordinates, inverse = np.unique(all_coordinates, axis=0, return_inverse=True)
        groups = len(coordinates)
        total_weight = np.bincount(inverse, weights=weights, minlength=groups)
        mean = np.bincount(inverse, weights=weights * values, minlength=groups) / total_weight
        second = np.bincount(
            inverse, weights=weights * (variances + values ** 2), minlength=groups
        ) / total_weight
        merged_variance = np.maximum(second - mean ** 2, 0)
        bits = np.zeros(groups, np.uint32)
        np.bitwise_or.at(bits, inverse, bits_in)
        bands = np.zeros(groups, np.uint8)
        np.maximum.at(bands, inverse, bands_in)
        prior = np.ones(groups, bool)
        np.logical_and.at(prior, inverse, prior_in)
        self.coordinates = coordinates.astype(np.int32, copy=False)
        self.sdf = mean; self.weight = total_weight
        self.variance = merged_variance; self.source_bits = bits
        self.frequency_band = bands; self.prior_only = prior
        self.validate()

    def integrate_depth_observation(self, observation, max_samples: int | None = 100_000,
                                    seed: int = 0, source: str | None = None) -> dict:
        """Integrate a validated camera-depth bundle without losing provenance."""
        from .depth_observations import DepthObservation
        if not isinstance(observation, DepthObservation):
            raise TypeError("expected a DepthObservation")
        observation.validate()
        resolved_source = source or {
            "da3_base_pose_conditioned": "da3", "casdiffmvs": "casdiffmvs",
            "cumvs": "cumvs", "colmap": "colmap", "vggt": "vggt",
        }.get(observation.estimator_id)
        if resolved_source not in SOURCE_BITS:
            raise ValueError(f"no SDF source mapping for {observation.estimator_id!r}")
        samples = observation.oriented_samples(max_samples=max_samples, seed=seed)
        self.integrate_oriented_points(
            samples["positions"], samples["normals"], samples["confidence"],
            resolved_source, observation.frequency_band,
            estimator_variance=samples["variance"],
        )
        return {"frame": observation.frame_name, "source": resolved_source,
                "samples": len(samples["positions"]), "split": observation.split_id}

    def save(self, path: str | Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, origin=self.origin, voxel_size=self.voxel_size,
                            coordinates=self.coordinates, sdf=self.sdf, weight=self.weight,
                            variance=self.variance, source_bits=self.source_bits,
                            frequency_band=self.frequency_band, prior_only=self.prior_only)

    @classmethod
    def load(cls, path: str | Path) -> "SparseEvidenceSDF":
        with np.load(path, allow_pickle=False) as z:
            value = cls(**{k: z[k] for k in z.files})
        value.voxel_size = float(value.voxel_size)
        return value.validate()

    def dense(self, padding: int = 1) -> tuple[np.ndarray, np.ndarray]:
        self.validate()
        if not len(self.coordinates):
            raise ValueError("cannot densify an empty SDF")
        lo, hi = self.coordinates.min(0) - padding, self.coordinates.max(0) + padding
        shape = hi - lo + 1
        if int(np.prod(shape, dtype=np.int64)) > MAX_DENSE_VOXELS:
            raise MemoryError(f"refusing oversized SDF grid {tuple(int(x) for x in shape)}; "
                              "depth observations must be clipped to the robust object volume")
        grid = np.full(shape, np.nan, dtype=np.float32)
        idx = self.coordinates - lo
        grid[tuple(idx.T)] = self.sdf
        return grid, self.origin + lo * self.voxel_size

    def extract_mesh(self):
        from skimage.measure import marching_cubes
        import trimesh
        grid, origin = self.dense()
        if np.isnan(grid).any():
            from scipy.ndimage import distance_transform_edt
            missing = np.isnan(grid)
            nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
            grid[missing] = grid[tuple(axis[missing] for axis in nearest)]
        # The padding boundary represents known free space.  Forcing it positive
        # prevents marching cubes from emitting an open surface at the grid edge.
        boundary_value = max(float(np.nanmax(np.abs(grid))), self.voxel_size)
        for axis in range(3):
            lower = [slice(None)] * 3; lower[axis] = 0
            upper = [slice(None)] * 3; upper[axis] = -1
            grid[tuple(lower)] = boundary_value
            grid[tuple(upper)] = boundary_value
        if not (float(grid.min()) <= 0 <= float(grid.max())):
            raise ValueError("master SDF has no zero crossing")
        verts, faces, normals, _ = marching_cubes(grid, level=0, spacing=(self.voxel_size,) * 3)
        return trimesh.Trimesh(verts + origin, faces, vertex_normals=normals, process=False)

    def extract_authoritative(self, minimum_component_area_fraction: float = 0.01):
        """Extract one conforming, volume-derived final surface.

        Topology repair happens in the volume.  We only discard tiny disconnected
        components after marching cubes; no face-local subdivision or mesh boolean
        operation is allowed to introduce cracks afterward.
        """
        import trimesh
        from scipy.ndimage import (binary_closing, binary_fill_holes,
                                   distance_transform_edt, label)
        from skimage.measure import marching_cubes
        self.validate()
        if not len(self.coordinates) or not np.any(self.sdf < 0):
            raise ValueError("master SDF has no observed interior")
        # Form an occupancy shell only from observed negative narrow-band
        # samples.  Closing and filling happen in the volume, which prevents the
        # T-junctions produced by face-local mesh subdivision/repair.
        padding = 3
        lo, hi = self.coordinates.min(0) - padding, self.coordinates.max(0) + padding
        shape = hi - lo + 1
        if int(np.prod(shape, dtype=np.int64)) > MAX_DENSE_VOXELS:
            raise MemoryError(f"refusing oversized authoritative grid "
                              f"{tuple(int(x) for x in shape)}")
        occupancy = np.zeros(shape, bool)
        index = self.coordinates - lo
        negative = self.sdf < 0
        occupancy[tuple(index[negative].T)] = True
        occupancy = binary_closing(occupancy, iterations=2)
        occupancy = binary_fill_holes(occupancy)
        components_grid, component_count = label(occupancy)
        component_ids, component_sizes = np.unique(
            components_grid[components_grid > 0], return_counts=True)
        if not len(component_ids):
            raise RuntimeError("master SDF volume repair removed every interior voxel")
        occupancy = components_grid == component_ids[np.argmax(component_sizes)]
        signed = (distance_transform_edt(~occupancy) -
                  distance_transform_edt(occupancy)).astype(np.float32) * self.voxel_size
        verts, faces, normals, _ = marching_cubes(
            signed, level=0, spacing=(self.voxel_size,) * 3)
        origin = self.origin + lo * self.voxel_size
        mesh = trimesh.Trimesh(verts + origin, faces, vertex_normals=normals, process=True)
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        components = list(mesh.split(only_watertight=False))
        if not components:
            raise RuntimeError("master SDF extraction produced no components")
        largest_area = max(float(component.area) for component in components)
        kept = [component for component in components
                if float(component.area) >= largest_area * minimum_component_area_fraction]
        # A faithful object pipeline expects one object.  When several sizeable
        # shells remain, keep the dominant volume/area component and report it.
        kept.sort(key=lambda component: (abs(float(component.volume)) if component.is_watertight else 0,
                                          float(component.area)), reverse=True)
        result = kept[0].copy()
        trimesh.repair.fix_normals(result)
        report = {"volume_components_before": int(component_count),
                  "components_before": len(components), "components_above_threshold": len(kept),
                  "triangles": len(result.faces), "vertices": len(result.vertices),
                  "watertight": bool(result.is_watertight),
                  "winding_consistent": bool(result.is_winding_consistent),
                  "boundary_entities": int(len(result.edges_boundary))
                  if hasattr(result, "edges_boundary") else None}
        return result, report

    def export_openvdb(self, path: str | Path) -> None:
        try:
            import openvdb as vdb
        except ImportError:
            try:
                import pyopenvdb as vdb
            except ImportError as exc:
                raise RuntimeError("OpenVDB Python bindings are not installed") from exc
        transform = vdb.createLinearTransform(voxelSize=self.voxel_size)
        if hasattr(transform, "postTranslate"):
            transform.postTranslate(tuple(float(x) for x in self.origin))

        def make_grid(name, values, integer=False):
            grid_type = vdb.Int32Grid if integer else vdb.FloatGrid
            grid = grid_type()
            grid.name = name
            accessor = grid.getAccessor()
            for coord, value in zip(self.coordinates, values):
                accessor.setValueOn(tuple(int(x) for x in coord),
                                    int(value) if integer else float(value))
            grid.transform = transform
            return grid

        grids = [
            make_grid("surface_sdf", self.sdf),
            make_grid("observation_weight", self.weight),
            make_grid("estimator_variance", self.variance),
            make_grid("source_bits", self.source_bits, integer=True),
            make_grid("frequency_band", self.frequency_band, integer=True),
            make_grid("prior_only", self.prior_only.astype(np.int32), integer=True),
        ]
        vdb.write(str(path), grids=grids)
