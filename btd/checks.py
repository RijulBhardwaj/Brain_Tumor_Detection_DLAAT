"""Input sanity checks and prediction warnings. These are heuristics, not a validated
out-of-distribution detector; they catch obviously wrong inputs only."""
from __future__ import annotations

import numpy as np
from PIL import Image

LOW_CONFIDENCE = 0.80
MIN_SIDE = 64


def input_warnings(img: Image.Image) -> list[str]:
    w: list[str] = []
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    if min(img.size) < MIN_SIDE:
        w.append(f"Image is very small ({img.size[0]}x{img.size[1]} px); results are unreliable.")
    # MRI slices are grayscale: channels should be nearly identical.
    chroma = float(np.mean(np.abs(rgb[..., 0] - rgb[..., 1]) + np.abs(rgb[..., 1] - rgb[..., 2])))
    if chroma > 12:
        w.append("Image is colourful (mean channel difference "
                 f"{chroma:.0f}); MRI slices are grayscale. This does not look like an MRI slice.")
    g = rgb.mean(axis=2)
    if g.std() < 12:
        w.append("Image has almost no contrast; it does not look like an MRI slice.")
    # MRI slices usually have a dark background: border pixels much darker than the centre.
    h, wd = g.shape
    border = np.concatenate([g[: h // 10].ravel(), g[-h // 10 :].ravel(), g[:, : wd // 10].ravel(), g[:, -wd // 10 :].ravel()])
    if border.mean() > 110:
        w.append("Image has a bright background; the training images are mostly dark-background MRI slices.")
    ar = max(img.size) / max(1, min(img.size))
    if ar > 1.6:
        w.append(f"Unusual aspect ratio ({ar:.1f}:1); the image is squashed to a square before analysis.")
    return w


def prediction_warnings(probs: np.ndarray) -> list[str]:
    top = float(np.max(probs))
    if top < LOW_CONFIDENCE:
        return [f"Low confidence (top probability {top:.0%} < {LOW_CONFIDENCE:.0%}); treat this result as uncertain."]
    return []
