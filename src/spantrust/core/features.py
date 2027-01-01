"""Context and Detail tokens: one view of the whole image, four windows of the image at twice the size."""
from __future__ import annotations

from typing import Callable, Iterator, Tuple

import torch


def split_windows(x: torch.Tensor) -> torch.Tensor:
    """[B, C, 2S, 2T] -> [4B, C, S, T]; the four windows of an image are neighbours in the batch, row by row."""
    b, c, height, width = x.shape
    s, t = height // 2, width // 2
    return x.reshape(b, c, 2, s, 2, t).permute(0, 2, 4, 1, 3, 5).reshape(4 * b, c, s, t)


def join_windows(tokens: torch.Tensor) -> torch.Tensor:
    """[4B, h, w, D] -> [B, 2h, 2w, D], the inverse of ``split_windows`` on the token grid."""
    n, h, w, dim = tokens.shape
    return tokens.reshape(n // 4, 2, 2, h, w, dim).permute(0, 1, 3, 2, 4, 5).reshape(n // 4, 2 * h, 2 * w, dim)


def run_batches(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, size: int) -> Iterator[torch.Tensor]:
    """Apply ``fn`` to slices of ``x`` in order. Out of memory halves the slice; failing at one is an error."""
    start = 0
    while start < len(x):
        try:
            out = fn(x[start:start + size])
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            size = max(1, size // 2)
            print(f"GPU memory was short: continuing with batches of {size}", flush=True)
            torch.cuda.empty_cache()
            continue
        yield out
        start += size


def two_scale_tokens(backbone, small: torch.Tensor, large: torch.Tensor, batch: int
                     ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Context tokens [B, h, w, D] of ``small`` [B, 3, S, S] and detail tokens [B, 2h, 2w, D] of ``large`` (2S)."""
    if large.shape != (*small.shape[:2], 2 * small.shape[2], 2 * small.shape[3]):
        raise ValueError(f"{tuple(large.shape)} is not twice as large as {tuple(small.shape)}")
    tokens = torch.cat(list(run_batches(backbone, torch.cat([small, split_windows(large)]), batch)))
    if not bool(torch.isfinite(tokens).all()):
        raise FloatingPointError("non-finite features")
    return tokens[: len(small)], join_windows(tokens[len(small):])
