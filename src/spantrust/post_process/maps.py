"""From token grids to smoothed anomaly maps, and the mean of the largest map values."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def eval_size(original: Tuple[int, int], long_side: int) -> Tuple[int, int]:
    scale = long_side / max(original)
    return max(1, int(round(original[0] * scale))), max(1, int(round(original[1] * scale)))


def smooth_maps(grids: torch.Tensor, size: Tuple[int, int], sigma: float = 4.0) -> torch.Tensor:
    """[N, h, w] -> [N, H, W]: bilinear resize, then a 3 x 3 Gaussian with mirrored borders."""
    x = F.interpolate(grids[:, None].float(), size=size, mode="bilinear", align_corners=False)
    k = torch.exp(-torch.tensor([-1.0, 0.0, 1.0], device=x.device) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, 3)), k.view(1, 1, 3, 1))[:, 0]


def top_mean(maps: torch.Tensor, fraction: float) -> torch.Tensor:
    flat = maps.reshape(maps.shape[0], -1)
    return flat.topk(max(1, int(fraction * flat.shape[1])), dim=1).values.mean(1)
