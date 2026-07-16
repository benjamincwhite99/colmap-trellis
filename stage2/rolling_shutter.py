"""Row-time camera model and telemetry-gated correction utilities."""

import numpy as np


def interpolate_row_pose(top_world_to_camera: np.ndarray, bottom_world_to_camera: np.ndarray,
                         rows: np.ndarray, image_height: int) -> np.ndarray:
    """SE(3) interpolation using scipy rotations and linear translation."""
    from scipy.spatial.transform import Rotation, Slerp
    top, bottom = np.asarray(top_world_to_camera, float), np.asarray(bottom_world_to_camera, float)
    alpha = np.clip(np.asarray(rows, float) / max(image_height - 1, 1), 0, 1)
    rotations = Rotation.from_matrix(np.stack([top[:3, :3], bottom[:3, :3]]))
    r = Slerp([0, 1], rotations)(alpha).as_matrix()
    t = top[:3, 3] * (1 - alpha[:, None]) + bottom[:3, 3] * alpha[:, None]
    result = np.repeat(np.eye(4)[None], len(alpha), axis=0)
    result[:, :3, :3] = r; result[:, :3, 3] = t
    return result


def should_run(telemetry: dict) -> bool:
    return bool(telemetry.get("rolling_shutter_likelihood", 0) >= 0.5 and
                telemetry.get("long_track_count", 0) >= 100)


def correction_decision(global_error: float, row_time_error: float,
                        final_geometry_improved: bool) -> dict:
    accepted = row_time_error < global_error and final_geometry_improved
    return {"accepted": accepted, "global_error": global_error,
            "row_time_error": row_time_error,
            "reason": "improved" if accepted else "retain_global_shutter"}
