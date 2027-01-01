"""Token statistics and the PCA subspace of normal variation (closed form, float64)."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Tuple

import torch

CHUNK = 16384  # tokens scored at once: bounds the temporary GPU memory of a score


@dataclass(frozen=True)
class Moments:
    """Count, sum [D] and sum of outer products [D, D] of a set of tokens."""

    n: int
    first: torch.Tensor
    second: torch.Tensor

    @classmethod
    def of(cls, tokens: torch.Tensor) -> "Moments":
        if tokens.ndim != 2 or tokens.shape[0] == 0:
            raise ValueError(f"expected [N, D] tokens with N > 0, got {tuple(tokens.shape)}")
        x = tokens.to(torch.float64)
        if not bool(torch.isfinite(x).all()):
            raise FloatingPointError("non-finite tokens")
        return cls(x.shape[0], x.sum(0), x.T @ x)

    def __add__(self, other: "Moments") -> "Moments":
        return Moments(self.n + other.n, self.first + other.first, self.second + other.second)

    def cpu(self) -> "Moments":
        return Moments(self.n, self.first.cpu(), self.second.cpu())

    def mean_cov(self) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.first / self.n
        return mean, self.second / self.n - torch.outer(mean, mean)


@dataclass(frozen=True)
class Subspace:
    """``basis`` spans the normal subspace, or its orthogonal complement when that is the smaller matrix."""

    mean: torch.Tensor    # [D]
    basis: torch.Tensor   # [D, r] or [D, D - r]
    rank: int
    complement: bool
    energy: torch.Tensor  # mean residual of the fitted tokens: the sum of the discarded eigenvalues

    def to(self, device, dtype: torch.dtype) -> "Subspace":
        return replace(self, **{k: getattr(self, k).to(device, dtype) for k in ("mean", "basis", "energy")})

    def residual(self, tokens: torch.Tensor) -> torch.Tensor:
        """Squared distance [...] of tokens [..., D] from the normal subspace."""
        parts = []
        for x in tokens.reshape(-1, tokens.shape[-1]).split(CHUNK):
            d = x - self.mean
            z = d @ self.basis
            parts.append((z if self.complement else d - z @ self.basis.T).square().sum(-1))
        return torch.cat(parts).view(tokens.shape[:-1])

    def normalised(self, tokens: torch.Tensor) -> torch.Tensor:
        """The residual in units of the mean residual of the support tokens: 1 for a typical normal token."""
        return self.residual(tokens) / self.energy


def fit_subspace(moments: Moments, explained_variance: float) -> Subspace:
    """PCA with the smallest rank that reaches the explained variance, at most D - 1."""
    mean, cov = moments.mean_cov()
    values, vectors = torch.linalg.eigh((cov.cpu() + cov.cpu().T) / 2)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    total = values.sum()
    if not bool(torch.isfinite(total)) or float(total) <= 0:
        raise ValueError("the tokens have no variance")
    share = torch.cumsum(values, 0) / total
    rank = int(torch.searchsorted(share, torch.tensor([explained_variance], dtype=share.dtype)).item()) + 1
    rank = min(rank, values.numel() - 1)
    outside = rank > values.numel() // 2
    basis = vectors[:, rank:] if outside else vectors[:, :rank]
    return Subspace(mean.cpu(), basis.contiguous(), rank, outside, values[rank:].sum())
