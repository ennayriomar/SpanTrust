"""One category from the support images to the metrics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from spantrust.core.detector import SpanTrust, View, fit
from spantrust.core.features import two_scale_tokens
from spantrust.core.image_score import tail_score
from spantrust.core.subspace import Moments
from spantrust.data.catalog import Record, load_test, load_training
from spantrust.data.images import dihedral_views, load_scales, read_mask, read_rgb
from spantrust.post_process.heatmaps import overlay
from spantrust.post_process.maps import eval_size, smooth_maps, top_mean
from spantrust.post_process.metrics import PixelMetrics, conformal_threshold, image_metrics

IMAGES_PER_STEP = 4


def make_deterministic() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


@dataclass
class Run:
    """One detector: K support images, drawn with one seed."""

    shots: int
    seed: int
    model: SpanTrust


def support_views(backbone, rec: Record, size: int, batch: int) -> List[View]:
    """Context and Detail tokens of the eight views of a support image, on the CPU."""
    small, large, _ = load_scales(rec.path, size)
    views = dihedral_views()
    c, d = two_scale_tokens(backbone, torch.stack([v(small) for v in views]), torch.stack([v(large) for v in views]),
                            batch)
    c, d = c.cpu(), d.cpu()
    return [(c[i:i + 1], d[i:i + 1]) for i in range(len(views))]


def fit_runs(cfg: Dict[str, Any], training, backbone, device) -> List[Run]:
    runs = []
    for seed in cfg["seed"]:
        views = [support_views(backbone, r, cfg["image_res"], cfg["batch_size"])
                 for r in training.support(max(cfg["k_shot"]), seed)]
        cache: Dict[Tuple[str, int], Moments] = {}  # the supports are nested, so larger K reuse the smaller ones
        for k in cfg["k_shot"]:
            model = fit([v for image in views[:k] for v in image], cfg["pca_ev"], device, cache)
            runs.append(Run(k, seed, model))
    return runs


def scored(cfg: Dict[str, Any], recs: Sequence[Record], runs: Sequence[Run], backbone
           ) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Per image: maps [runs, H, W], image scores [runs] and mean of the largest map values [runs]."""
    for start in range(0, len(recs), IMAGES_PER_STEP):
        loaded = [load_scales(r.path, cfg["image_res"]) for r in recs[start:start + IMAGES_PER_STEP]]
        context, detail = two_scale_tokens(backbone, torch.stack([x[0] for x in loaded]),
                                           torch.stack([x[1] for x in loaded]), cfg["batch_size"])
        grids = [r.model.score(context, detail, cfg["view"]) for r in runs]
        tails = torch.stack([tail_score(g) for g in grids])
        for i, (_, _, original) in enumerate(loaded):
            maps = smooth_maps(torch.stack([g[i] for g in grids]), eval_size(original, cfg["map_long_side"]),
                               cfg["sigma"])
            top = top_mean(maps, cfg["top_fraction"]).double()
            score = tails[:, i] if cfg["image_score"] == "tail" else top
            yield maps, score.cpu(), top.cpu()


def resized_mask(rec: Record, size: Tuple[int, int]) -> np.ndarray:
    if not rec.label:
        return np.zeros(size, bool)
    return np.array(Image.fromarray(read_mask(rec.mask)).resize((size[1], size[0]), Image.NEAREST))


def evenly_spaced(labels: Sequence[int], count: int) -> List[int]:
    """Middles of ``count`` equal parts of the defective images, in file order: chosen without any score."""
    bad = [i for i, y in enumerate(labels) if y]
    return sorted({bad[int(len(bad) * (j + 0.5) / count)] for j in range(count)}) if bad and count else []


def save_overlay(path: Path, rec: Record, anomaly_map: np.ndarray, threshold: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = anomaly_map.shape
    image = np.asarray(read_rgb(rec.path).resize((width, height), Image.BICUBIC))
    Image.fromarray(overlay(image, anomaly_map, threshold)).save(path)


def run_category(cfg: Dict[str, Any], dataset: str, name: str, root: Path, backbone, device, folder: Path
                 ) -> Dict[int, Dict[str, Any]]:
    """Fit, calibrate and evaluate one category; one result per K. All seeds and K share one pass over the images."""
    training = load_training(name, root, fraction=cfg["calibration_fraction"], split_seed=0,
                             max_calibration=cfg["calibration_images"])
    recs = load_test(dataset, name, root)
    if cfg["limit"]:
        half = cfg["limit"] // 2
        recs = [r for r in recs if r.label][:half] + [r for r in recs if not r.label][:cfg["limit"] - half]
    runs = fit_runs(cfg, training, backbone, device)

    def quantiles(values: List[torch.Tensor]) -> np.ndarray:
        return np.array([conformal_threshold(v, cfg["coverage"]) for v in torch.stack(values).numpy().T])

    normal = [(s, t) for _, s, t in scored(cfg, training.calibration, runs, backbone)]
    decision, map_threshold = quantiles([s for s, _ in normal]), quantiles([t for _, t in normal])

    labels = np.array([r.label for r in recs])
    shown, pixels, scores = evenly_spaced(labels, cfg["save_maps"]), PixelMetrics(len(runs), device), []
    for i, (maps, score, _) in enumerate(scored(cfg, recs, runs, backbone)):
        pixels.add(maps, resized_mask(recs[i], tuple(maps.shape[-2:])))
        scores.append(score.numpy())
        if i in shown:
            for r, run in enumerate(runs):
                if run.seed == cfg["seed"][0]:
                    stem = recs[i].rel.replace("/", "_").rsplit(".", 1)[0]
                    save_overlay(folder / "maps" / f"k{run.shots}_{stem}.png", recs[i], maps[r].cpu().numpy(),
                                 map_threshold[r])
    table, pix = np.stack(scores), pixels.result(cfg["pro_limit"][dataset])

    results = {}
    for k in cfg["k_shot"]:
        own = [r for r, run in enumerate(runs) if run.shots == k]
        results[k] = {
            "dataset": dataset, "category": name, "k_shot": k, "seeds": [runs[r].seed for r in own],
            "supports": {runs[r].seed: [s.rel for s in training.support(k, runs[r].seed)] for r in own},
            "names": [r.rel for r in recs], "labels": labels.tolist(),
            "scores": [table[:, r].tolist() for r in own], "thresholds": [float(decision[r]) for r in own],
            "metrics": [{**image_metrics(labels, table[:, r], float(decision[r])),
                         **{m: float(v[r]) for m, v in pix.items()}} for r in own]}
    return results
