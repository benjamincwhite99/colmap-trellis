"""Two-baseline graph and temporal split definitions."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class VideoEdge:
    source: int
    target: int
    baseline: str


def two_baseline_graph(n_frames: int, micro_radius: int = 2,
                       macro_stride: int = 8, macro_radius: int = 2) -> dict:
    if n_frames < 0 or micro_radius < 1 or macro_stride < 2:
        raise ValueError("invalid video graph parameters")
    edges = set()
    for i in range(n_frames):
        for delta in range(1, micro_radius + 1):
            if i + delta < n_frames:
                edges.add(VideoEdge(i, i + delta, "micro"))
        for step in range(max(1, macro_stride - macro_radius), macro_stride + macro_radius + 1):
            if i + step < n_frames:
                edges.add(VideoEdge(i, i + step, "macro"))
    ordered = sorted(edges, key=lambda e: (e.source, e.target, e.baseline))
    return {"edges": [asdict(e) for e in ordered],
            "splits": {"even": list(range(0, n_frames, 2)), "odd": list(range(1, n_frames, 2)),
                       "forward": list(range(n_frames)), "backward": list(reversed(range(n_frames)))}}
