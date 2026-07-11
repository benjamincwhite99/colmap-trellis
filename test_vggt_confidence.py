"""Local, no-GPU tests for vggt_confidence.py (Phase 3). Run: python test_vggt_confidence.py"""
import numpy as np

from vggt_confidence import ConfidenceConfig, filter_depth


def _disc_confidence(h=100, w=100, disc_frac=0.25, bg_range=(0.5, 1.5), disc_range=(8.0, 12.0), seed=0):
    """A circular high-confidence 'object' on a low-confidence background,
    sized so a percentile cutoff between the two ranges cleanly separates them."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2, w / 2
    r = np.sqrt(disc_frac / np.pi) * min(h, w)
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    conf = rng.uniform(*bg_range, size=(h, w)).astype(np.float32)
    conf[disc] = rng.uniform(*disc_range, size=disc.sum()).astype(np.float32)
    depth = np.full((h, w), 2.0, dtype=np.float32)
    return depth, conf, disc


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter / union) if union else 1.0


def test_percentile_mode_recovers_disc():
    depth, conf, disc = _disc_confidence(disc_frac=0.25)
    cfg = ConfidenceConfig(mode="percentile", percentile=70.0, min_valid_ratio=0.0)
    _, valid, stats = filter_depth(depth, conf, cfg)
    assert _iou(valid, disc) > 0.85, (stats, valid.mean(), disc.mean())


def test_absolute_mode_recovers_disc():
    depth, conf, disc = _disc_confidence(disc_frac=0.25, bg_range=(0.5, 1.5), disc_range=(8.0, 12.0))
    cfg = ConfidenceConfig(mode="absolute", absolute_threshold=5.0, min_valid_ratio=0.0)
    _, valid, stats = filter_depth(depth, conf, cfg)
    assert _iou(valid, disc) > 0.85, (stats, valid.mean(), disc.mean())


def test_min_valid_ratio_flags_rejection():
    h, w = 50, 50
    depth = np.full((h, w), 1.0, dtype=np.float32)
    conf = np.full((h, w), 1.0, dtype=np.float32)  # uniformly low confidence everywhere
    cfg = ConfidenceConfig(mode="absolute", absolute_threshold=5.0, min_valid_ratio=0.15)
    _, valid, stats = filter_depth(depth, conf, cfg)
    assert stats["frame_rejected"] is True, stats
    assert valid.mean() < 0.01


def test_min_valid_ratio_accepts_good_frame():
    depth, conf, _ = _disc_confidence(disc_frac=0.25)
    cfg = ConfidenceConfig(mode="percentile", percentile=70.0, min_valid_ratio=0.15)
    _, _, stats = filter_depth(depth, conf, cfg)
    assert stats["frame_rejected"] is False, stats


def test_erosion_shrinks_kept_region():
    depth, conf, disc = _disc_confidence(disc_frac=0.3)
    cfg_no_erode = ConfidenceConfig(mode="percentile", percentile=65.0, erode_px=0, min_valid_ratio=0.0)
    cfg_eroded = ConfidenceConfig(mode="percentile", percentile=65.0, erode_px=3, min_valid_ratio=0.0)
    _, valid_no_erode, _ = filter_depth(depth, conf, cfg_no_erode)
    _, valid_eroded, _ = filter_depth(depth, conf, cfg_eroded)
    assert valid_eroded.sum() < valid_no_erode.sum()
    # Erosion must shrink inward, not grow: eroded region should be a subset
    # (allow a tiny slack for the morphological open/close cleanup pass).
    assert (valid_eroded & ~valid_no_erode).sum() <= 0.02 * valid_no_erode.sum()


def test_existing_mask_is_anded_in():
    depth, conf, disc = _disc_confidence(disc_frac=0.3)
    h, w = disc.shape
    # An existing foreground mask that only covers the left half of the frame.
    existing = np.zeros((h, w), dtype=bool)
    existing[:, : w // 2] = True
    cfg = ConfidenceConfig(mode="percentile", percentile=65.0, min_valid_ratio=0.0, use_existing_mask=True)
    _, valid, _ = filter_depth(depth, conf, cfg, existing_mask=existing)
    assert not valid[:, w // 2 + 5:].any(), "right half must be fully excluded by the existing mask"


def test_existing_mask_ignored_when_disabled():
    depth, conf, disc = _disc_confidence(disc_frac=0.3)
    h, w = disc.shape
    existing = np.zeros((h, w), dtype=bool)  # would exclude everything if honored
    cfg = ConfidenceConfig(mode="percentile", percentile=65.0, min_valid_ratio=0.0, use_existing_mask=False)
    _, valid, _ = filter_depth(depth, conf, cfg, existing_mask=existing)
    assert valid.sum() > 0, "disabled use_existing_mask must not exclude everything"


def test_depth_bounds_exclude_out_of_range():
    h, w = 40, 40
    conf = np.full((h, w), 10.0, dtype=np.float32)  # uniformly high confidence
    depth = np.linspace(0.0, 10.0, h * w, dtype=np.float32).reshape(h, w)
    cfg = ConfidenceConfig(mode="absolute", absolute_threshold=5.0, min_depth=2.0, max_depth=8.0,
                           min_valid_ratio=0.0)
    _, valid, _ = filter_depth(depth, conf, cfg)
    assert not valid[depth < 2.0].any()
    assert not valid[depth > 8.0].any()
    assert valid[(depth >= 2.0) & (depth <= 8.0)].any()


def test_global_percentile_requires_pooled_confidence():
    depth, conf, _ = _disc_confidence()
    cfg = ConfidenceConfig(mode="percentile", per_frame_percentile=False)
    try:
        filter_depth(depth, conf, cfg)
        raise AssertionError("expected ValueError without pooled_confidence")
    except ValueError:
        pass


if __name__ == "__main__":
    for fn in (test_percentile_mode_recovers_disc, test_absolute_mode_recovers_disc,
               test_min_valid_ratio_flags_rejection, test_min_valid_ratio_accepts_good_frame,
               test_erosion_shrinks_kept_region, test_existing_mask_is_anded_in,
               test_existing_mask_ignored_when_disabled, test_depth_bounds_exclude_out_of_range,
               test_global_percentile_requires_pooled_confidence):
        fn()
        print(f"ok  {fn.__name__}")
    print("all vggt_confidence tests passed")
