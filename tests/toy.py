"""A tiny dataset in the three folder layouts."""
from pathlib import Path

import numpy as np
from PIL import Image


def _texture(rng, shade):
    y, x = np.mgrid[0:64, 0:96] / 8.0
    base = 120 + shade + 25 * np.sin(x + rng.uniform(0, 1)) * np.cos(y)
    return np.clip(np.stack([base, base * 0.8, base * 0.6], -1) + rng.normal(0, 6, (64, 96, 3)), 0, 255)


def write_dataset(root: Path, dataset: str, name: str, seed: int, n_train: int = 25, n_test: int = 5) -> None:
    rng = np.random.default_rng(seed)
    cat = root / name
    test = cat / ("test_public" if dataset == "mvtec_ad2" else "test")
    truth = (test if dataset == "mvtec_ad2" else cat) / "ground_truth" / "bad"
    for d in (cat / "train" / "good", test / "good", test / "bad", truth):
        d.mkdir(parents=True, exist_ok=True)
    save = lambda a, p: Image.fromarray(a.astype(np.uint8)).save(p)  # noqa: E731
    for i in range(n_train):
        save(_texture(rng, seed), cat / "train" / "good" / f"{i:03d}.png")
    for i in range(n_test):
        save(_texture(rng, seed), test / "good" / f"{i:03d}_regular.png")
        bad, mask = _texture(rng, seed), np.zeros((64, 96), np.uint8)
        r, c = rng.integers(5, 40), rng.integers(5, 60)
        bad[r:r + 16, c:c + 20] = rng.integers(0, 255, 3)
        mask[r:r + 16, c:c + 20] = 255
        save(bad, test / "bad" / f"{i:03d}_regular.png")
        save(mask, truth / (f"{i:03d}_regular.png" if dataset == "visa" else f"{i:03d}_regular_mask.png"))
