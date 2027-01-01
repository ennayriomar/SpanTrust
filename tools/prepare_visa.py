"""Arrange the original VisA download in the folder layout of MVTec AD, with the official one-class split.

    python tools/prepare_visa.py --data-folder datasets/VisA_20220922 --save-folder datasets/visa_1cls
"""
from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def convert(data: Path, save: Path) -> int:
    with open(data / "split_csv" / "1cls.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        kind = "good" if row["label"] == "normal" else "bad"
        source = data / row["image"]
        target = save / row["object"] / row["split"] / kind / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if row["mask"]:  # the original masks number the defect types; any defect becomes 255
            mask = np.asarray(Image.open(data / row["mask"]))
            truth = save / row["object"] / "ground_truth" / kind / f"{source.stem}.png"
            truth.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.where(mask > 0, 255, 0).astype(np.uint8)).save(truth)
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-folder", type=Path, required=True, help="extracted VisA_20220922.tar")
    p.add_argument("--save-folder", type=Path, required=True)
    a = p.parse_args()
    print(f"{convert(a.data_folder, a.save_folder)} images written to {a.save_folder}")
