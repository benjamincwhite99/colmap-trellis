"""Telemetry-only routing for expensive SfM alternatives."""


def route_sfm(telemetry: dict) -> dict:
    reasons = []
    if telemetry.get("registration_rate", 1.0) < 0.8:
        reasons.append("registration_gaps")
    if telemetry.get("chosen_model_share", 1.0) < 0.8:
        reasons.append("disconnected_graph")
    if telemetry.get("mean_track_length", 99) < 3:
        reasons.append("short_tracks")
    if telemetry.get("held_out_reprojection_px", 0) > 1.5:
        reasons.append("held_out_reprojection")
    if telemetry.get("focal_instability", False):
        reasons.append("focal_instability")
    if telemetry.get("dense_repeatability", 1.0) < 0.5:
        reasons.append("dense_inconsistency")
    return {"run_alternatives": bool(reasons), "reasons": reasons,
            "recommended_order": (["colmap_native_profiles", "pixsfm", "gluemap"] if reasons else [])}


def choose_camera_backend(telemetry: dict, gluemap_available: bool,
                          gluemap_license_cleared: bool) -> dict:
    """Choose one camera graph; numerical pose-graph averaging is forbidden."""
    diagnosis = route_sfm(telemetry)
    if not diagnosis["run_alternatives"]:
        return {"backend": "colmap", "reasons": [], "fallback": None,
                "pose_graph_averaging": False}
    if gluemap_available and gluemap_license_cleared:
        return {"backend": "gluemap", "reasons": diagnosis["reasons"],
                "fallback": "colmap", "pose_graph_averaging": False}
    blockers = []
    if not gluemap_available:
        blockers.append("gluemap_unavailable")
    if not gluemap_license_cleared:
        blockers.append("gluemap_license_uncleared")
    return {"backend": "colmap", "reasons": diagnosis["reasons"],
            "fallback": None, "blocked_alternative": blockers,
            "pose_graph_averaging": False}
