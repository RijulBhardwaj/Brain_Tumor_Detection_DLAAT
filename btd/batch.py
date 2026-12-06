"""Batch inference over many images -> pandas DataFrame / CSV."""
from __future__ import annotations

import pandas as pd
from PIL import Image

from .infer import Bundle, analyze
from .model import CLASSES


def run_batch(bundle: Bundle, items: list[tuple[str, Image.Image]], tta: bool = False) -> pd.DataFrame:
    rows = []
    for name, img in items:
        r = analyze(bundle, [img], tta=tta)[0]
        rows.append({
            "file": name,
            "prediction": CLASSES[r.top],
            **{f"p_{c}": round(float(r.probs[i]), 4) for i, c in enumerate(CLASSES)},
            "confidence": round(float(r.probs.max()), 4),
            "flagged": bool(r.warnings),
            "possible_ood": r.ood_flag,
            "warnings": " | ".join(r.warnings),
        })
    return pd.DataFrame(rows)
