"""RoMa dense correspondences with certainty preservation."""

from pathlib import Path

import numpy as np


def match_pairs(pairs: list[tuple[Path, Path]], output: Path, device: str = "cuda") -> dict:
    try:
        from romatch import roma_outdoor
    except ImportError as exc:
        raise RuntimeError("RoMa is not installed") from exc
    model = roma_outdoor(device=device)
    records = {}
    for first, second in pairs:
        warp, certainty = model.match(str(first), str(second), device=device)
        records[f"{first.name}__{second.name}__warp"] = warp.detach().cpu().numpy()
        records[f"{first.name}__{second.name}__certainty"] = certainty.detach().cpu().numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **records)
    return {"pairs": len(pairs), "output": str(output), "certainty_preserved": True}
