"""Image score: evidence averaged over several possible defect sizes.

With T_n the mean of the n largest token scores of the grid S,

    s(x) = 1/J * sum_j log T_n(j)(S),        n(j) = 1, 4, 16, 64, 256 tokens on a grid of 96 x 96.

The anomaly map does not change, so this score affects detection only.
"""
from __future__ import annotations

from typing import List

import torch

LARGEST = 4  # the largest tail has as many tokens as a window of a quarter of the shorter grid side
TINY = 1e-12


def tail_sizes(height: int, width: int) -> List[int]:
    """1, 4, 16, ... tokens."""
    limit, sides = max(1, min(height, width) // LARGEST), [1]
    while sides[-1] * 2 <= limit:
        sides.append(sides[-1] * 2)
    return [s * s for s in sides]


def tail_means(grids: torch.Tensor) -> torch.Tensor:
    """[N, h, w] -> [N, J]: mean of the largest 1, 4, 16, ... scores, wherever they are."""
    if grids.ndim != 3 or not bool(torch.isfinite(grids).all()) or bool((grids < 0).any()):
        raise ValueError("expected finite, non-negative scores [N, h, w]")
    sizes = tail_sizes(*grids.shape[1:])
    total = grids.double().flatten(1).topk(sizes[-1], dim=1).values.cumsum(1)
    return torch.stack([total[:, n - 1] / n for n in sizes], 1)


def tail_score(grids: torch.Tensor) -> torch.Tensor:
    """[N, h, w] -> [N]: mean logarithm of the tail means. Higher is more anomalous."""
    return tail_means(grids).clamp_min(TINY).log().mean(1)
