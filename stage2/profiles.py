"""Declarative Stage 2 experiment profiles."""

from __future__ import annotations

from copy import deepcopy


PATCHMATCH_PRESETS = {
    "default": {},
    "detail": {
        "PatchMatchStereo.window_radius": 7,
        "PatchMatchStereo.num_samples": 25,
        "PatchMatchStereo.num_iterations": 7,
    },
    "strict_filter": {
        "PatchMatchStereo.geom_consistency_regularizer": 0.5,
        "PatchMatchStereo.filter_min_ncc": 0.1,
        "PatchMatchStereo.filter_min_num_consistent": 3,
    },
}

FUSION_PRESETS = {
    "default": {},
    "strict": {
        "StereoFusion.max_reproj_error": 1.5,
        "StereoFusion.max_depth_error": 0.005,
        "StereoFusion.max_normal_error": 5,
    },
}

DENSE_PROFILES = {
    "default": {"patch_match": "default", "fusion": "default"},
    "patchmatch_detail": {"patch_match": "detail", "fusion": "default"},
    "patchmatch_strict": {"patch_match": "strict_filter", "fusion": "default"},
    "fusion_strict": {"patch_match": "default", "fusion": "strict"},
    "detail_strict": {"patch_match": "detail", "fusion": "strict"},
}

NATIVE_DENSE_LIMITS = (1600, 2400, 3200, "native")

STAGE2_STACK_PROFILES = {
    "classical_core": {
        "camera_router": "colmap",
        "coarse_depth": "colmap_patchmatch",
        "patch_witnesses": [],
        "surface_source": "poisson_fit",
    },
    "hybrid_fast_hq": {
        "camera_router": "colmap_then_gluemap_on_diagnosis",
        "coarse_depth": "masked_vggt_envelope_with_da3_evidence",
        "patch_witnesses": ["cumvs", "casdiffmvs"],
        "surface_source": "authoritative_master_sdf",
        "colmap_patchmatch": "shadow_fallback",
        "phoenix_calibrated_defaults": {
            "vggt_frames": 12,
            "vggt_min_valid_ratio": 0.015,
            "cumvs_crop_pixels": 768,
            "sdf_resolution": 256,
        },
    },
}


def resolve_dense_profile(name: str) -> dict:
    try:
        profile = DENSE_PROFILES[name]
        return {
            "name": name,
            "patch_match": deepcopy(PATCHMATCH_PRESETS[profile["patch_match"]]),
            "fusion": deepcopy(FUSION_PRESETS[profile["fusion"]]),
        }
    except KeyError as exc:
        raise ValueError(f"unknown dense profile: {name}") from exc


def command_flags(options: dict) -> str:
    return " ".join(f"--{k} {v}" for k, v in sorted(options.items()))


def resolve_stack_profile(name: str) -> dict:
    try:
        return {"name": name, **deepcopy(STAGE2_STACK_PROFILES[name])}
    except KeyError as exc:
        raise ValueError(f"unknown Stage 2 stack profile: {name}") from exc
