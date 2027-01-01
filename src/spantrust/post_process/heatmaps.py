"""Overlay of an anomaly map. Colours run from blue at half the threshold of the map to red at twice the threshold."""
from __future__ import annotations

import numpy as np
from matplotlib import colormaps

LOW, HIGH = 0.5, 2.0
OPACITY = 0.5


def overlay(image: np.ndarray, anomaly_map: np.ndarray, threshold: float) -> np.ndarray:
    """RGB image [H, W, 3] with a transparent heatmap; untouched where the map is below ``LOW`` times the threshold."""
    if not threshold > 0:
        raise ValueError("a map needs a positive threshold")
    share = np.clip((np.asarray(anomaly_map, dtype=np.float32) / threshold - LOW) / (HIGH - LOW), 0, 1)
    colour = 255 * colormaps["jet"](share)[..., :3].astype(np.float32)
    a = OPACITY * np.minimum(1, 8 * share)[..., None]  # fades in over the first eighth of the scale
    return np.rint((1 - a) * np.asarray(image, dtype=np.float32) + a * colour).astype(np.uint8)
