"""Fixed-seed candidate rejection and ranking."""

from __future__ import annotations

import numpy as np

from .contracts import EvaluationReport


DEFAULT_SEEDS = (0, 1, 2, 3)


def _view_values(report: EvaluationReport, key: str) -> list[float]:
    return [float(v[key]) for v in report.metrics.get("held_out", {}).values()
            if v.get(key) is not None]


def rank_seed_reports(reports: list[EvaluationReport]) -> list[dict]:
    ranked = []
    for report in reports:
        report.validate()
        integrity = report.metrics.get("print_integrity", {})
        reasons = []
        if integrity.get("watertight") is False:
            reasons.append("not_watertight")
        if integrity.get("winding_consistent") is False:
            reasons.append("inconsistent_winding")
        silhouette = _view_values(report, "silhouette_iou")
        depth = _view_values(report, "depth_abs_p50")
        normal = _view_values(report, "normal_angle_p50_deg")
        # No fixed acceptance threshold is invented; integrity is a hard reject
        # and geometric metrics produce a deterministic relative ranking.
        score = ((1 - np.mean(silhouette)) if silhouette else 1.0) + \
                (np.mean(depth) if depth else 1.0) + \
                (np.mean(normal) / 90 if normal else 1.0)
        ranked.append({"candidate_id": report.candidate_id, "rejected": bool(reasons),
                       "reasons": reasons, "relative_score": float(score)})
    return sorted(ranked, key=lambda r: (r["rejected"], r["relative_score"], r["candidate_id"]))


def inter_seed_variance(sample_sets: list[np.ndarray]) -> dict:
    from scipy.spatial import cKDTree
    if len(sample_sets) < 2:
        return {"pairs": 0, "p50": None, "p95": None}
    distances = []
    for i in range(len(sample_sets)):
        for j in range(i + 1, len(sample_sets)):
            distances.extend(cKDTree(sample_sets[j]).query(sample_sets[i], workers=-1)[0])
    return {"pairs": len(sample_sets) * (len(sample_sets) - 1) // 2,
            "p50": float(np.quantile(distances, 0.5)), "p95": float(np.quantile(distances, 0.95))}
