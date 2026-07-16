"""ReconViaGen point-conditioning feasibility and quantization."""

from pathlib import Path
import re

import numpy as np


def inspect_contract(repo_root: Path) -> dict:
    files = [repo_root / "trellis" / "pipelines" / "trellis_image_to_3d.py",
             repo_root / "app_fine.py"]
    findings = {}
    for path in files:
        if not path.exists():
            findings[str(path)] = {"exists": False, "tokens": []}
            continue
        text = path.read_text(errors="replace")
        tokens = [token for token in ("input_points", "coords", "sample_sparse_structure", "ss_refine")
                  if re.search(rf"\b{token}\b", text)]
        findings[str(path)] = {"exists": True, "tokens": tokens}
    supports_points = any("input_points" in value["tokens"] for value in findings.values())
    return {"files": findings, "code_accepts_points": supports_points,
            "checkpoint_accepts_points": "unverified",
            "decision": "inspect_checkpoint_before_adapter" if supports_points else "new_checkpoint_required"}


def quantize_colmap_points(points: np.ndarray) -> tuple[np.ndarray, dict]:
    points = np.asarray(points, float)
    lo, hi = np.percentile(points, [1, 99], axis=0)
    center = (lo + hi) / 2
    scale = max(float(np.max(hi - lo)), 1e-12)
    normalized = np.clip((points - center) / scale, -0.5, 0.5)
    quantized = ((normalized + 0.5).clip(0, 1) * 64 - 0.5).astype(np.int32)
    return np.unique(quantized, axis=0), {"center": center.tolist(), "scale": scale, "grid": 64}
