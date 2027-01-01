"""Image metrics, and pixel metrics accumulated in logarithmic score bins (memory does not grow with the images)."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
from scipy import ndimage
from scipy.stats import rankdata

LOW, HIGH, PER_OCTAVE = -12, 24, 1000  # scores from 2^-12 (everything below is one bin) to 2^24, steps of 0.07 %
BINS = (HIGH - LOW) * PER_OCTAVE
CHUNK = 16


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(scores)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels).astype(bool)
    if not y.any():
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="stable")
    s, y = np.asarray(scores)[order], y[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    recall = np.r_[0.0, tp / y.sum()]
    return float((np.diff(recall) * tp / (last + 1)).sum())


def conformal_threshold(normal_scores: np.ndarray, coverage: float) -> float:
    s = np.sort(np.asarray(normal_scores, dtype=np.float64))
    rank = math.ceil(coverage * (len(s) + 1) - 1e-9)
    return float(s[min(rank, len(s)) - 1])


def image_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    y = np.asarray(labels).astype(bool)
    hit = np.asarray(scores) > threshold
    tp, fp = int((hit & y).sum()), int((hit & ~y).sum())
    fn, tn = int((~hit & y).sum()), int((~hit & ~y).sum())
    return {"image_auroc": auroc(y, scores), "image_ap": average_precision(y, scores),
            "accuracy": (tp + tn) / len(y), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "fp": fp, "fn": fn}


class PixelMetrics:
    """Pixel AUROC, pixel AP and AU-PRO of M non-negative maps per image, from fixed bins: one pass, no stored maps."""

    def __init__(self, maps: int, device):
        self.maps, self.regions = maps, 0
        self.neg, self.pos, self.overlap = (torch.zeros((maps, BINS), dtype=torch.float64, device=device)
                                            for _ in range(3))

    def add(self, maps: torch.Tensor, mask: np.ndarray) -> None:
        """maps [M, H, W], mask [H, W] bool. Regions are 8-connected components of the mask."""
        maps = maps.reshape(self.maps, -1)
        flat = torch.from_numpy(np.ascontiguousarray(mask)).reshape(-1).to(maps.device)
        share = None
        if mask.any():
            labels, count = ndimage.label(mask, structure=np.ones((3, 3), int))
            ids = labels[mask]
            share = torch.from_numpy((1.0 / np.bincount(ids)[1:])[ids - 1]).to(maps.device)
            self.regions += count
        for start in range(0, self.maps, CHUNK):  # a few maps at a time: indices need far more memory than the maps
            part = slice(start, start + CHUNK)
            level = (torch.log2(maps[part].double()) - LOW) * PER_OCTAVE
            if not float(level.max()) < BINS:
                raise ValueError("scores outside the range of the bins, or not a number")
            index = level.clamp_min_(0).long()
            self._count(self.neg[part], index[:, ~flat])
            if share is not None:
                self._count(self.pos[part], index[:, flat])
                self._count(self.overlap[part], index[:, flat], share)

    @staticmethod
    def _count(total: torch.Tensor, index: torch.Tensor, weights: Optional[torch.Tensor] = None) -> None:
        n = len(total)
        index = (index + torch.arange(n, device=index.device)[:, None] * BINS).reshape(-1)
        if weights is not None:
            weights = weights.expand(n, -1).reshape(-1)
        total += torch.bincount(index, weights=weights, minlength=n * BINS).view(n, BINS)

    def result(self, pro_limit: float) -> Dict[str, np.ndarray]:
        """Arrays of length M. ``pro_limit``: largest false-positive rate of AU-PRO."""
        if not self.regions:
            raise ValueError("no defective pixels")
        fp, tp, overlap = (torch.cumsum(t.flip(1), 1).cpu().numpy() for t in (self.neg, self.pos, self.overlap))
        out: Dict[str, list] = {"pixel_auroc": [], "pixel_ap": [], "au_pro": []}
        for m in range(self.maps):
            fpr, tpr = np.r_[0.0, fp[m] / fp[m, -1]], np.r_[0.0, tp[m] / tp[m, -1]]
            pro, seen = np.r_[0.0, overlap[m] / self.regions], tp[m] + fp[m]
            precision = np.divide(tp[m], seen, out=np.zeros_like(seen), where=seen > 0)
            keep = fpr <= pro_limit
            curve = np.r_[pro[keep], np.interp(pro_limit, fpr, pro)]
            out["pixel_auroc"].append(np.trapezoid(tpr, fpr))
            out["pixel_ap"].append((np.diff(tpr) * precision).sum())
            out["au_pro"].append(np.trapezoid(curve, np.r_[fpr[keep], pro_limit]) / pro_limit)
        return {k: np.array(v) for k, v in out.items()}

    def state(self) -> Dict[str, Any]:
        """Only the bins in use are written, so a checkpoint stays small."""
        packed = {k: getattr(self, k).cpu().to_sparse() for k in ("neg", "pos", "overlap")}
        return {"maps": self.maps, "regions": self.regions,
                **{k: (v.indices(), v.values()) for k, v in packed.items()}}

    @classmethod
    def from_state(cls, s: Dict[str, Any], device) -> "PixelMetrics":
        out = cls(s["maps"], device)
        out.regions = s["regions"]
        for k in ("neg", "pos", "overlap"):
            index, values = s[k]
            getattr(out, k)[index[0].to(device), index[1].to(device)] = values.to(device)
        return out
