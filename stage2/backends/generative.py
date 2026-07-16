"""Gated contract for future multiview/geometry-conditioned generators."""

from dataclasses import dataclass


@dataclass
class GenerativeBackendContract:
    name: str
    input_modalities: tuple[str, ...]
    uses_camera_poses: bool
    geometry_conditioning: str | None
    checkpoint_hash: str
    code_license: str | None
    checkpoint_license: str | None
    deterministic_seed: bool
    output_frame: str

    def validate_faithful_scan(self) -> "GenerativeBackendContract":
        if not self.code_license or not self.checkpoint_license:
            raise RuntimeError("generator code and checkpoint must both be license-cleared")
        if "multiview_rgb" not in self.input_modalities or not self.uses_camera_poses:
            raise RuntimeError("faithful-scan generator must consume posed multiview RGB")
        if self.geometry_conditioning not in {"point_cloud", "mesh", "sdf", None}:
            raise RuntimeError("unknown geometry-conditioning semantics")
        if not self.checkpoint_hash or not self.deterministic_seed:
            raise RuntimeError("generator must be pinned and deterministic by seed")
        return self
