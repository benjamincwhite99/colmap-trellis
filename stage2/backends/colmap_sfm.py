"""Isolated native COLMAP feature/matcher/mapper profiles."""

from pathlib import Path

from .base import run_command


PROFILES = {
    "sift": {"feature": [], "match": []},
    "dsp_affine_guided": {
        "feature": ["--SiftExtraction.estimate_affine_shape", "true",
                    "--SiftExtraction.domain_size_pooling", "true"],
        "match": ["--FeatureMatching.guided_matching", "true"],
    },
    "aliked_lightglue": {
        "feature": ["--FeatureExtraction.type", "ALIKED"],
        "match": ["--FeatureMatching.type", "LIGHTGLUE"],
    },
}


def reconstruct(image_dir: Path, output_dir: Path, profile: str = "sift",
                mapper: str = "incremental", calibrate_view_graph: bool = False) -> dict:
    if profile not in PROFILES or mapper not in {"incremental", "global"}:
        raise ValueError("unknown COLMAP SfM profile")
    output_dir.mkdir(parents=True, exist_ok=True)
    database = output_dir / "database.db"
    cfg = PROFILES[profile]
    run_command(["colmap", "feature_extractor", "--database_path", str(database),
                 "--image_path", str(image_dir), *cfg["feature"]])
    matcher = "sequential_matcher"
    run_command(["colmap", matcher, "--database_path", str(database), *cfg["match"]])
    if mapper == "global" and calibrate_view_graph:
        run_command(["colmap", "view_graph_calibrator", "--database_path", str(database)])
    executable = "global_mapper" if mapper == "global" else "mapper"
    model = output_dir / "sparse"
    run_command(["colmap", executable, "--database_path", str(database),
                 "--image_path", str(image_dir), "--output_path", str(model)])
    return {"database": str(database), "model": str(model), "profile": profile,
            "mapper": mapper, "view_graph_calibrated": calibrate_view_graph}
