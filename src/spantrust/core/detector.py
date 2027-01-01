"""SpanTrust: one normal subspace per resolution, and the sum of the two normalised residuals.

    S(q) = e_c(q) / mean e_c  +  e_d(q) / mean e_d

``e_c`` and ``e_d`` are the squared distances of a Context and a Detail token from the PCA subspace of its resolution. The
means are taken over the support tokens, and the PCA supplies them in closed form. Nothing is trained.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from spantrust.core.subspace import Moments, Subspace, fit_subspace

VIEWS = ("both", "context", "detail")  # the method, and each resolution alone (ablation)
View = Tuple[torch.Tensor, torch.Tensor]  # Context [B, h, w, D], Detail [B, 2h, 2w, D]


def upsample2(grid: torch.Tensor) -> torch.Tensor:
    """[B, h, w] -> [B, 2h, 2w], bilinear."""
    return F.interpolate(grid[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]


def _check(context: torch.Tensor, detail: torch.Tensor) -> None:
    b, h, w, dim = context.shape
    if detail.shape != (b, 2 * h, 2 * w, dim):
        raise ValueError(f"detail {tuple(detail.shape)} does not match context {tuple(context.shape)}")
    if not bool(torch.isfinite(context).all() and torch.isfinite(detail).all()):
        raise FloatingPointError("non-finite tokens")


@dataclass(frozen=True)
class SpanTrust:
    context: Subspace
    detail: Subspace

    def to(self, device, dtype: torch.dtype = torch.float32) -> "SpanTrust":
        return SpanTrust(self.context.to(device, dtype), self.detail.to(device, dtype))

    @torch.inference_mode()
    def score(self, context: torch.Tensor, detail: torch.Tensor, view: str = "both") -> torch.Tensor:
        """Token scores [B, 2h, 2w], or [B, h, w] for ``view="context"``."""
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}")
        _check(context, detail)
        if view == "context":
            return self.context.normalised(context)
        if view == "detail":
            return self.detail.normalised(detail)
        return upsample2(self.context.normalised(context)) + self.detail.normalised(detail)


def fit(views: Sequence[View], explained_variance: float = 0.99, device=None,
        cache: Optional[Dict[Tuple[str, int], Moments]] = None) -> SpanTrust:
    """Fit both subspaces on the tokens of the support views. The result is float32 on ``device``.

    ``cache`` keeps the moments of each view. Pass the same dictionary for nested supports: K = 4 then reuses K = 1.
    """
    device = views[0][0].device if device is None else torch.device(device)
    cache = {} if cache is None else cache
    for c, d in views:
        _check(c, d)

    def subspace(name: str, part: int) -> Subspace:
        for i, view in enumerate(views):
            if (name, i) not in cache:
                tokens = view[part].to(device)
                cache[name, i] = Moments.of(tokens.reshape(-1, tokens.shape[-1])).cpu()
        moments = [cache[name, i] for i in range(len(views))]
        return fit_subspace(sum(moments[1:], moments[0]), explained_variance)

    return SpanTrust(subspace("context", 0), subspace("detail", 1)).to(device)
