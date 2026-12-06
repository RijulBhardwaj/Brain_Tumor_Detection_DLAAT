"""One-call analysis of an image: calibrated probabilities, optional TTA, OOD flag and warnings."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image

from btd import model as M
from btd.checks import input_warnings, prediction_warnings
from btd.ood import energy_score, mahalanobis_score


@dataclass
class Bundle:
    model: torch.nn.Module
    temperature: float = 1.0
    temperature_tta: float = 1.0
    ood: dict | None = None
    ood_thresholds: dict = field(default_factory=dict)
    ood_primary: str = "mahalanobis"
    tta_default: bool = False


def load_bundle() -> Bundle:
    b = Bundle(model=M.load_model())
    if M.CALIB_PATH.exists():
        c = json.loads(M.CALIB_PATH.read_text())
        b.temperature, b.temperature_tta = c["temperature"], c["temperature_tta"]
        b.ood_thresholds = c.get("ood_thresholds", {})
        b.ood_primary = c.get("ood_primary", "mahalanobis")
        b.tta_default = bool(c.get("use_tta_default", False))
    if M.OOD_PATH.exists():
        z = np.load(M.OOD_PATH)
        b.ood = {"means": z["means"], "precision": z["precision"]}
    return b


@dataclass
class Result:
    probs: np.ndarray
    raw_probs: np.ndarray
    top: int
    ood_mahalanobis: float | None
    ood_energy: float | None
    ood_flag: bool
    warnings: list[str]
    tta: bool


def analyze(bundle: Bundle, imgs: list[Image.Image], tta: bool = False) -> list[Result]:
    x = torch.cat([M.preprocess(i) for i in imgs])
    emb, logits = M.forward_batch(bundle.model, x, tta)
    t = bundle.temperature_tta if tta else bundle.temperature
    probs, raw = M.softmax_np(logits, t), M.softmax_np(logits, 1.0)
    maha = mahalanobis_score(emb, bundle.ood) if bundle.ood else None
    en = energy_score(logits)
    out = []
    for i, img in enumerate(imgs):
        warns = input_warnings(img) + prediction_warnings(probs[i])
        flag = False
        th = bundle.ood_thresholds
        if bundle.ood_primary == "energy":
            flag = "energy" in th and en[i] > th["energy"]
        elif maha is not None and "mahalanobis" in th:
            flag = bool(maha[i] > th["mahalanobis"])
        if flag:
            warns.append("Possible out-of-distribution input: the image embedding is unusually far from the "
                         "training data (score above the 95th percentile of validation images). The prediction is likely unreliable.")
        out.append(Result(probs[i], raw[i], int(probs[i].argmax()),
                          float(maha[i]) if maha is not None else None, float(en[i]), flag, warns, tta))
    return out
