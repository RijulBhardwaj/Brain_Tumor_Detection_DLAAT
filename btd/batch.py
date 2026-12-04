"""Batch inference over many images -> pandas DataFrame / CSV."""
from __future__ import annotations

import pandas as pd

from .checks import input_warnings, prediction_warnings
from .model import CLASSES, predict_proba


def run_batch(model, items: list[tuple[str, "Image.Image"]]) -> pd.DataFrame:
    rows = []
    for name, img in items:
        p = predict_proba(model, [img])[0]
        warns = input_warnings(img) + prediction_warnings(p)
        rows.append({
            "file": name,
            "prediction": CLASSES[int(p.argmax())],
            **{f"p_{c}": round(float(p[i]), 4) for i, c in enumerate(CLASSES)},
            "confidence": round(float(p.max()), 4),
            "flagged": bool(warns),
            "warnings": " | ".join(warns),
        })
    return pd.DataFrame(rows)
