"""OpenCV long-track production baseline."""

import numpy as np


def track_points(frames_gray: list[np.ndarray], max_points: int = 4000,
                 fb_error_px: float = 1.5) -> dict:
    import cv2
    if len(frames_gray) < 2:
        return {"tracks": [], "frame_count": len(frames_gray)}
    first = np.asarray(frames_gray[0], np.uint8)
    points = cv2.goodFeaturesToTrack(first, maxCorners=max_points, qualityLevel=0.01,
                                     minDistance=5, blockSize=7)
    if points is None:
        return {"tracks": [], "frame_count": len(frames_gray)}
    active = points.reshape(-1, 2)
    tracks = [[p.tolist()] for p in active]
    active_ids = np.arange(len(active))
    previous = first
    for frame in frames_gray[1:]:
        current = np.asarray(frame, np.uint8)
        nxt, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, active.astype(np.float32), None)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, nxt, None)
        error = np.linalg.norm(back - active, axis=1)
        keep = ok.ravel().astype(bool) & back_ok.ravel().astype(bool) & (error <= fb_error_px)
        for idx, p in zip(active_ids[keep], nxt[keep]):
            tracks[int(idx)].append(p.tolist())
        active, active_ids = nxt[keep], active_ids[keep]
        previous = current
        if not len(active):
            break
    return {"tracks": tracks, "frame_count": len(frames_gray),
            "survival_lengths": [len(t) for t in tracks]}
