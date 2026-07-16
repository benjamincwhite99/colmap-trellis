"""Versioned Stage 2 public data contracts.

The contracts use JSON for small metadata and NPZ for dense evidence.  Every
geometry-bearing record names its coordinate frame; transforms are validated
as finite, invertible similarity transforms before they can be persisted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = 1


class ContractError(ValueError):
    pass


class CoordinateFrame(str, Enum):
    COLMAP_WORLD = "COLMAP_WORLD"
    VGGT_NATIVE = "VGGT_NATIVE"
    RECONVIAGEN_NATIVE = "RECONVIAGEN_NATIVE"
    MASTER_SDF = "MASTER_SDF"
    OUTPUT_MM = "OUTPUT_MM"
    OUTPUT_NORMALIZED = "OUTPUT_NORMALIZED"


class ConfidenceClass(str, Enum):
    MEASURED_HIGH = "measured_high"
    MEASURED_LOW = "measured_low"
    INFERRED = "inferred"
    PRIOR_ONLY = "prior_only"


class FrequencyBand(str, Enum):
    LOW = "low"
    MID = "mid"
    HIGH = "high"
    REPAIR = "repair"


class ScaleMethod(str, Enum):
    KNOWN_DIMENSION = "known_dimension"
    NORMALIZED_UNKNOWN = "normalized_unknown"
    BENCHMARK_GROUND_TRUTH = "benchmark_ground_truth"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def stable_id(prefix: str, value: Any, length: int = 16) -> str:
    return f"{prefix}_{sha256(_canonical_json(value).encode()).hexdigest()[:length]}"


def _frame(value: str | CoordinateFrame) -> CoordinateFrame:
    try:
        return CoordinateFrame(value)
    except ValueError as exc:
        raise ContractError(f"unknown coordinate frame: {value!r}") from exc


@dataclass
class TransformRecord:
    source_frame: CoordinateFrame
    target_frame: CoordinateFrame
    matrix: list[list[float]]
    method: str
    residuals: dict[str, float | None] = field(default_factory=dict)
    uncertainty: float | None = None
    scale: float | None = None
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> "TransformRecord":
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported transform schema {self.schema_version}")
        self.source_frame = _frame(self.source_frame)
        self.target_frame = _frame(self.target_frame)
        if self.source_frame == self.target_frame:
            raise ContractError("transform source and target frames must differ")
        m = np.asarray(self.matrix, dtype=float)
        if m.shape != (4, 4) or not np.isfinite(m).all():
            raise ContractError("transform matrix must be finite 4x4")
        if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-8):
            raise ContractError("transform must be affine homogeneous")
        det = float(np.linalg.det(m[:3, :3]))
        if abs(det) < 1e-12:
            raise ContractError("transform is singular")
        singular = np.linalg.svd(m[:3, :3], compute_uv=False)
        inferred_scale = float(np.mean(singular))
        if not np.allclose(singular, inferred_scale, rtol=1e-5, atol=1e-8):
            raise ContractError("transform is not a similarity transform")
        if self.scale is None:
            self.scale = inferred_scale
        elif not np.isclose(self.scale, inferred_scale, rtol=1e-5):
            raise ContractError("recorded scale disagrees with matrix")
        if self.uncertainty is not None and self.uncertainty < 0:
            raise ContractError("uncertainty must be non-negative")
        return self

    def inverse(self, method: str | None = None) -> "TransformRecord":
        self.validate()
        return TransformRecord(
            source_frame=self.target_frame,
            target_frame=self.source_frame,
            matrix=np.linalg.inv(np.asarray(self.matrix)).tolist(),
            method=method or f"inverse:{self.method}",
            residuals=dict(self.residuals),
            uncertainty=self.uncertainty,
        ).validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["source_frame"] = self.source_frame.value
        d["target_frame"] = self.target_frame.value
        return d

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TransformRecord":
        return cls(**value).validate()


@dataclass
class ScaleRecord:
    method: ScaleMethod
    uncertainty_mm: float | None = None
    known_distance_mm: float | None = None
    point_a: list[float] | None = None
    point_b: list[float] | None = None
    scale_factor: float | None = None
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> "ScaleRecord":
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported scale schema {self.schema_version}")
        self.method = ScaleMethod(self.method)
        if self.uncertainty_mm is not None and self.uncertainty_mm < 0:
            raise ContractError("scale uncertainty must be non-negative")
        if self.method in {ScaleMethod.KNOWN_DIMENSION, ScaleMethod.BENCHMARK_GROUND_TRUTH}:
            if not self.known_distance_mm or self.known_distance_mm <= 0:
                raise ContractError("known scale requires a positive distance")
            if self.point_a is None or self.point_b is None:
                raise ContractError("known scale requires two picked points")
            d = np.linalg.norm(np.asarray(self.point_a) - np.asarray(self.point_b))
            if d <= 0:
                raise ContractError("scale points must differ")
            expected = float(self.known_distance_mm / d)
            if self.scale_factor is None:
                self.scale_factor = expected
            elif not np.isclose(self.scale_factor, expected, rtol=1e-7):
                raise ContractError("scale factor disagrees with picked points")
        elif any(v is not None for v in (self.known_distance_mm, self.point_a,
                                         self.point_b, self.scale_factor)):
            raise ContractError("normalized_unknown cannot carry a known dimension or scale factor")
        return self

    @property
    def output_frame(self) -> CoordinateFrame:
        return (CoordinateFrame.OUTPUT_NORMALIZED if self.method == ScaleMethod.NORMALIZED_UNKNOWN
                else CoordinateFrame.OUTPUT_MM)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        d = asdict(self)
        d["method"] = self.method.value
        d["output_frame"] = self.output_frame.value
        return d

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScaleRecord":
        value = {k: v for k, v in value.items() if k != "output_frame"}
        return cls(**value).validate()


@dataclass
class SurfaceEvidence:
    sample_ids: np.ndarray
    positions: np.ndarray
    normals: np.ndarray
    support_count: np.ndarray
    depth_dispersion: np.ndarray
    normal_dispersion: np.ndarray
    projected_footprint: np.ndarray
    mask_boundary_confidence: np.ndarray
    sparse_track_length: np.ndarray
    sparse_reprojection_error: np.ndarray
    appearance_stability: np.ndarray
    confidence: np.ndarray
    confidence_class: np.ndarray
    frequency_band: np.ndarray
    estimator_id: np.ndarray
    split_id: np.ndarray
    support_view_offsets: np.ndarray
    support_view_ids: np.ndarray
    frame: CoordinateFrame = CoordinateFrame.COLMAP_WORLD
    schema_version: int = SCHEMA_VERSION

    def validate(self, expected_sample_ids: Iterable[int] | None = None) -> "SurfaceEvidence":
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported evidence schema {self.schema_version}")
        self.frame = _frame(self.frame)
        self.sample_ids = np.asarray(self.sample_ids, dtype=np.int64)
        n = len(self.sample_ids)
        if len(np.unique(self.sample_ids)) != n:
            raise ContractError("evidence sample_ids must be unique")
        vector = {"positions": 3, "normals": 3}
        for name, width in vector.items():
            value = np.asarray(getattr(self, name))
            if value.shape != (n, width):
                raise ContractError(f"{name} must have shape ({n},{width})")
            if not np.isfinite(value).all():
                raise ContractError(f"{name} contains non-finite values")
            setattr(self, name, value.astype(np.float64, copy=False))
        scalar_names = (
            "support_count", "depth_dispersion", "normal_dispersion",
            "projected_footprint", "mask_boundary_confidence", "sparse_track_length",
            "sparse_reprojection_error", "appearance_stability", "confidence",
            "confidence_class", "frequency_band", "estimator_id", "split_id",
        )
        for name in scalar_names:
            value = np.asarray(getattr(self, name))
            if value.shape != (n,):
                raise ContractError(f"{name} must have shape ({n},)")
            setattr(self, name, value)
        self.confidence = np.asarray(self.confidence, dtype=float)
        if not np.isfinite(self.confidence).all() or np.any((self.confidence < 0) | (self.confidence > 1)):
            raise ContractError("confidence must be finite and in [0,1]")
        self.support_view_offsets = np.asarray(self.support_view_offsets, dtype=np.int64)
        self.support_view_ids = np.asarray(self.support_view_ids, dtype=np.int64)
        if self.support_view_offsets.shape != (n + 1,) or self.support_view_offsets[0] != 0:
            raise ContractError("support_view_offsets must be CSR offsets of length n+1")
        if np.any(np.diff(self.support_view_offsets) < 0) or self.support_view_offsets[-1] != len(self.support_view_ids):
            raise ContractError("invalid support view CSR arrays")
        if not np.array_equal(np.diff(self.support_view_offsets), np.asarray(self.support_count, dtype=int)):
            raise ContractError("support_count disagrees with support view IDs")
        if expected_sample_ids is not None and not np.array_equal(
                self.sample_ids, np.asarray(list(expected_sample_ids), dtype=np.int64)):
            raise ContractError("evidence IDs no longer match the target mesh/samples")
        return self

    def arrays(self) -> dict[str, np.ndarray]:
        self.validate()
        result = {k: np.asarray(v) for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        result["frame"] = np.asarray(self.frame.value)
        result["schema_version"] = np.asarray(self.schema_version, dtype=np.int64)
        return result

    @classmethod
    def from_npz(cls, path: str | Path, expected_sample_ids: Iterable[int] | None = None) -> "SurfaceEvidence":
        with np.load(path, allow_pickle=False) as z:
            kwargs = {k: z[k] for k in z.files}
        kwargs["frame"] = str(kwargs.pop("frame"))
        kwargs["schema_version"] = int(kwargs.pop("schema_version"))
        return cls(**kwargs).validate(expected_sample_ids)


@dataclass
class CandidateSurface:
    geometry_path: str
    frame: CoordinateFrame
    backend: str
    backend_version: str
    source_views: list[str]
    transform_history: list[TransformRecord] = field(default_factory=list)
    seed: int | None = None
    triangle_budget: int | None = None
    evidence_coverage: dict[str, float] = field(default_factory=dict)
    repair_history: list[dict[str, Any]] = field(default_factory=list)
    candidate_id: str | None = None
    schema_version: int = SCHEMA_VERSION

    def validate(self, root: Path | None = None) -> "CandidateSurface":
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported candidate schema {self.schema_version}")
        self.frame = _frame(self.frame)
        if not self.geometry_path:
            raise ContractError("candidate geometry_path is required")
        if root is not None and not (root / self.geometry_path).exists():
            raise ContractError(f"candidate geometry is missing: {self.geometry_path}")
        self.transform_history = [t if isinstance(t, TransformRecord) else TransformRecord.from_dict(t)
                                  for t in self.transform_history]
        for transform in self.transform_history:
            transform.validate()
        for previous, following in zip(self.transform_history, self.transform_history[1:]):
            if previous.target_frame != following.source_frame:
                raise ContractError("candidate transform history is not a continuous frame chain")
        if self.transform_history and self.transform_history[-1].target_frame != self.frame:
            raise ContractError("candidate frame does not match the final transform target")
        for name, fraction in self.evidence_coverage.items():
            if not 0 <= fraction <= 1:
                raise ContractError(f"coverage {name!r} is outside [0,1]")
        if sum(self.evidence_coverage.values()) > 1.00001:
            raise ContractError("evidence coverage fractions exceed one")
        payload = self.to_dict(include_id=False)
        expected_id = stable_id("cand", payload)
        if self.candidate_id is None:
            self.candidate_id = expected_id
        elif self.candidate_id != expected_id:
            raise ContractError("candidate_id does not match candidate contents")
        return self

    def to_dict(self, include_id: bool = True) -> dict[str, Any]:
        d = asdict(self)
        d["frame"] = self.frame.value
        d["transform_history"] = [t.to_dict() for t in self.transform_history]
        if not include_id:
            d.pop("candidate_id", None)
        return d

    @classmethod
    def from_dict(cls, value: dict[str, Any], root: Path | None = None) -> "CandidateSurface":
        value = dict(value)
        value["transform_history"] = [TransformRecord.from_dict(t) for t in value.get("transform_history", [])]
        return cls(**value).validate(root)


@dataclass
class EvaluationReport:
    candidate_id: str
    mode: str = "record_only"
    metrics: dict[str, Any] = field(default_factory=dict)
    gate_version: str | None = None
    decision: str = "record_only"
    reasons: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def validate(self) -> "EvaluationReport":
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"unsupported evaluation schema {self.schema_version}")
        if self.mode not in {"record_only", "shadow", "enforced"}:
            raise ContractError(f"invalid evaluation mode: {self.mode}")
        if self.decision not in {"record_only", "pass", "reject", "error"}:
            raise ContractError(f"invalid evaluation decision: {self.decision}")
        if self.mode == "record_only" and self.decision != "record_only":
            raise ContractError("record-only evaluation cannot accept or reject")
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)
