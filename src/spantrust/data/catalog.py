"""Datasets and splits. Supports and calibration images come from train/good only and never overlap.

MVTec AD 2 is evaluated on ``test_public``, the part with public annotations.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MAX_SHOTS = 4

CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "mvtec_ad": ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw",
                 "tile", "toothbrush", "transistor", "wood", "zipper"),
    "visa": ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3",
             "pcb4", "pipe_fryum"),
    "mvtec_ad2": ("can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"),
}
REPORTED = {"mvtec_ad": ("bottle", "carpet", "hazelnut", "tile"), "visa": ("cashew", "macaroni1", "pcb1", "pcb2"),
            "mvtec_ad2": CATEGORIES["mvtec_ad2"]}  # the categories behind the numbers in README.md


@dataclass(frozen=True)
class Record:
    path: Path
    rel: str
    label: int = 0
    mask: Optional[Path] = None


@dataclass(frozen=True)
class Training:
    pool: Tuple[Record, ...]
    calibration: Tuple[Record, ...]

    def support(self, shots: int, seed: int) -> List[Record]:
        """Nested: the K = 1 image is the first of the K = 2 and K = 4 images."""
        if not 1 <= shots <= MAX_SHOTS:
            raise ValueError(f"shots must be 1..{MAX_SHOTS}")
        order = np.random.default_rng(seed).permutation(len(self.pool))[:MAX_SHOTS]
        return [self.pool[i] for i in order[:shots]]


def select(dataset: str, wanted: Sequence[str]) -> List[str]:
    """Category names; ``reported`` and ``all`` are short forms."""
    if list(wanted) == ["reported"]:
        return list(REPORTED[dataset])
    if list(wanted) == ["all"]:
        return list(CATEGORIES[dataset])
    unknown = [n for n in wanted if n not in CATEGORIES[dataset]]
    if unknown:
        raise SystemExit(f"unknown {dataset} categories: {', '.join(unknown)}. "
                         f"Known: {', '.join(CATEGORIES[dataset])}")
    return list(wanted)


def _images(folder: Path) -> List[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"missing folder {folder}")
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def load_training(name: str, root: Path, *, fraction: float, split_seed: int, max_calibration: int) -> Training:
    recs = [Record(p, f"train/good/{p.name}") for p in _images(Path(root) / name / "train" / "good")]
    held = np.random.default_rng(split_seed).permutation(len(recs))[:int(round(fraction * len(recs)))].tolist()
    pool = tuple(r for i, r in enumerate(recs) if i not in set(held))
    if len(pool) < MAX_SHOTS or not held:
        raise ValueError(f"{name}: too few training images ({len(recs)})")
    return Training(pool, tuple(recs[i] for i in held[:max_calibration]))


def _mask(folder: Path, stem: str) -> Path:
    for candidate in (folder / f"{stem}_mask.png", folder / f"{stem}.png"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no mask for {stem} in {folder}")


def load_test(dataset: str, name: str, root: Path) -> List[Record]:
    base = Path(root) / name
    test = base / ("test_public" if dataset == "mvtec_ad2" else "test")
    truth = (test if dataset == "mvtec_ad2" else base) / "ground_truth"
    out: List[Record] = []
    for folder in sorted(p for p in test.iterdir() if p.is_dir() and p.name != "ground_truth"):
        bad = folder.name != "good"
        for p in _images(folder):
            out.append(Record(p, f"{test.name}/{folder.name}/{p.name}", int(bad),
                              _mask(truth / folder.name, p.stem) if bad else None))
    if len({r.label for r in out}) != 2:
        raise ValueError(f"{dataset}/{name}: the test split needs normal and defective images")
    return out
