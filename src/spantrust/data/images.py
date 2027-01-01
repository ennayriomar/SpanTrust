"""Image loading and the eight views of a support image."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
import torch
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def to_tensor(image: Image.Image, size: int) -> torch.Tensor:
    """[3, size, size] float32: bicubic resize to a square, ImageNet normalisation."""
    a = np.asarray(image.resize((size, size), Image.BICUBIC), dtype=np.float32) / 255.0
    return (torch.from_numpy(a).permute(2, 0, 1) - MEAN) / STD


def load_scales(path: Path, size: int) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """The image at ``size`` and at twice that size, each resized from the original, and its original (H, W)."""
    im = read_rgb(path)
    return to_tensor(im, size), to_tensor(im, 2 * size), (im.height, im.width)


def dihedral_views() -> List[Callable[[torch.Tensor], torch.Tensor]]:
    """The four rotations by 90 degrees and their mirror images, identity first."""
    def view(turns: int, flip: bool) -> Callable[[torch.Tensor], torch.Tensor]:
        def apply(x: torch.Tensor) -> torch.Tensor:
            y = torch.rot90(x, turns, dims=(-2, -1))
            return torch.flip(y, dims=(-1,)) if flip else y
        return apply
    return [view(t, f) for f in (False, True) for t in range(4)]


def read_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    return a > (0 if a.max() <= 1 else 127)
