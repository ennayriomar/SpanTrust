"""Fit and evaluate SpanTrust on MVTec AD, VisA or MVTec AD 2.

    python main.py --dataset_name mvtec_ad --dataset_path datasets/mvtec_ad --categories bottle --k_shot 1

Finished categories are skipped, so an interrupted benchmark continues with the same command.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from spantrust.core.backbone import build_backbone  # noqa: E402
from spantrust.core.detector import VIEWS  # noqa: E402
from spantrust.core.pipeline import make_deterministic, run_category  # noqa: E402
from spantrust.data.catalog import CATEGORIES, MAX_SHOTS, select  # noqa: E402

OVERRIDES = ("image_res", "k_shot", "seed", "batch_size", "precision", "pca_ev", "view", "image_score")
PRINTED = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "pixel_ap": "Pixel AP", "au_pro": "AU-PRO"}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_name", required=True, choices=sorted(CATEGORIES))
    p.add_argument("--dataset_path", type=Path, required=True, help="folder with one sub-folder per category")
    p.add_argument("--categories", nargs="+", default=["reported"],
                   help="category names, 'reported' (the categories of the paper) or 'all'")
    p.add_argument("--model_ckpt", type=Path, default=Path("weights/model.safetensors"),
                   help="DINOv3 ViT-B/16 weights")
    p.add_argument("--image_res", type=int, help="side of the Context view; the Detail view is twice as large")
    p.add_argument("--k_shot", type=int, nargs="+", help=f"numbers of normal support images, 1 to {MAX_SHOTS}")
    p.add_argument("--seed", type=int, nargs="+", help="support draws")
    p.add_argument("--pca_ev", type=float, help="explained variance kept by each PCA")
    p.add_argument("--view", choices=VIEWS, help="ablation: one resolution alone")
    p.add_argument("--image_score", choices=["tail", "top1"], help="ablation: mean of the top 1 %% of the map")
    p.add_argument("--batch_size", type=int, help="views per forward pass")
    p.add_argument("--precision", choices=["fp32", "fp16"])
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--save_maps", type=int, default=3, help="defective images per category whose overlays are saved")
    p.add_argument("--limit", type=int, default=0, help="quick check with so many test images; not a benchmark")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    p.add_argument("--outdir", type=Path, default=Path("results/spantrust"))
    p.add_argument("--dry_run", action="store_true",
                   help="check data and code on the CPU with a random encoder; the numbers mean nothing")
    return p


def settings(a: argparse.Namespace) -> Dict[str, Any]:
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    cfg.update({k: getattr(a, k) for k in OVERRIDES if getattr(a, k) is not None})
    cfg.update(limit=a.limit, save_maps=a.save_maps)
    if a.dry_run:
        cfg.update(image_res=128, seed=cfg["seed"][:1], calibration_images=4, limit=a.limit or 6)
        cfg["backbone"]["name"] = "tiny_random"
    cfg["k_shot"], cfg["seed"] = sorted(set(cfg["k_shot"])), sorted(set(cfg["seed"]))
    if cfg["image_res"] % 16 or cfg["image_res"] < 64:
        raise SystemExit("--image_res must be a multiple of 16 and at least 64")
    if not all(1 <= k <= MAX_SHOTS for k in cfg["k_shot"]) or min(cfg["seed"]) < 0:
        raise SystemExit(f"--k_shot must be between 1 and {MAX_SHOTS} and --seed at least 0")
    if not 0 < cfg["pca_ev"] < 1:
        raise SystemExit("--pca_ev must be between 0 and 1")
    if 0 < cfg["limit"] < 2:
        raise SystemExit("--limit needs at least 2 images, one normal and one defective")
    return cfg


def write_text(path: Path, text: str) -> None:
    """Completely or not at all: an interrupted run never leaves half a result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def claim_folder(out: Path, cfg: Dict[str, Any]) -> None:
    """The first run fixes the settings of an output folder, so results of different settings are never mixed."""
    path, text = out / "settings.json", json.dumps(cfg, indent=1, sort_keys=True)
    if path.is_file() and path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{out} holds results of other settings. Choose another --outdir")
    write_text(path, text)


def mean_metrics(result: Dict[str, Any]) -> Dict[str, float]:
    """Mean over the support draws, in percent."""
    return {m: 100 * float(np.mean([s[m] for s in result["metrics"]])) for m in PRINTED}


def summarise(out: Path, dataset: str, names: Sequence[str], shots: Sequence[int]) -> None:
    rows: List[List[Any]] = []
    for k in shots:
        per = [mean_metrics(json.loads((out / dataset / n / f"k{k}.json").read_text(encoding="utf-8"))) for n in names]
        rows += [[k, n, *(f"{v[m]:.2f}" for m in PRINTED)] for n, v in zip(names, per)]
        rows.append([k, "mean", *(f"{np.mean([v[m] for v in per]):.2f}" for m in PRINTED)])
    with open(out / f"{dataset}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["k_shot", "category", *PRINTED], *rows])
    print(f"\n{dataset}, %\n{'K':<4}{'category':<14}" + "".join(f"{t:>13}" for t in PRINTED.values()))
    for k, n, *values in rows:
        print(f"{k:<4}{n:<14}" + "".join(f"{v:>13}" for v in values))


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = parser().parse_args(argv)
    if a.dry_run:
        a.device, a.outdir = "cpu", a.outdir / "dry_run"
    cfg, names = settings(a), select(a.dataset_name, a.categories)
    missing = [n for n in names if not (a.dataset_path / n).is_dir()]
    if missing:
        raise SystemExit(f"missing in {a.dataset_path}: {', '.join(missing)}")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; use --device cpu for a slow run on the processor")

    make_deterministic()
    claim_folder(a.outdir, cfg)
    backbone = None
    for i, n in enumerate(names):
        folder = a.outdir / a.dataset_name / n
        if all((folder / f"k{k}.json").is_file() for k in cfg["k_shot"]):
            continue
        backbone = backbone or build_backbone(cfg["backbone"]["name"], a.model_ckpt, a.device, cfg["precision"],
                                              cfg["backbone"]["blocks"])
        print(f"[{i + 1}/{len(names)}] {a.dataset_name}/{n}", flush=True)
        for k, r in run_category(cfg, a.dataset_name, n, a.dataset_path, backbone, a.device, folder).items():
            write_text(folder / f"k{k}.json", json.dumps(r, indent=1))
    summarise(a.outdir, a.dataset_name, names, cfg["k_shot"])
    if a.dry_run:
        print("\nDry run finished: the pipeline works. The numbers come from a random encoder and mean nothing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
