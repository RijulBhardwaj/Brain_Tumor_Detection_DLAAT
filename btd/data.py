"""Dataset loading, de-duplication and leakage-aware splitting."""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["no_tumor", "tumor"]  # folder "no" -> 0, folder "yes" -> 1
SEED = 42
ARCHIVE = Path(__file__).resolve().parent.parent / "archive.zip"


@dataclass
class Sample:
    name: str
    label: int
    md5: str
    image: Image.Image


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.float32)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def load_archive(path: Path = ARCHIVE) -> tuple[list[Sample], dict]:
    """Read archive.zip; drop byte-identical duplicates (the zip holds two copies)."""
    seen: set[str] = set()
    out: list[Sample] = []
    total = 0
    with zipfile.ZipFile(path) as z:
        for info in sorted(z.infolist(), key=lambda i: i.filename):
            if info.is_dir() or not info.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            parts = Path(info.filename).parts
            folder = parts[-2].lower()
            if folder not in ("yes", "no"):
                continue
            total += 1
            raw = z.read(info)
            md5 = hashlib.md5(raw).hexdigest()
            if md5 in seen:
                continue
            seen.add(md5)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            out.append(Sample(info.filename, 1 if folder == "yes" else 0, md5, img))
    stats = {
        "files_in_zip": total,
        "unique_images": len(out),
        "exact_duplicates_removed": total - len(out),
        "per_class": {CLASSES[c]: sum(s.label == c for s in out) for c in (0, 1)},
    }
    return out, stats


def near_duplicate_groups(samples: list[Sample], max_hamming: int = 4) -> np.ndarray:
    """Union-find over perceptual hashes. There are no patient IDs in this dataset, so
    near-identical images (crops / re-saves of one scan) are grouped and kept on one side
    of the split as the best available proxy for patient-level splitting."""
    hashes = [_dhash(s.image) for s in samples]
    parent = list(range(len(samples)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            if samples[i].label == samples[j].label and bin(hashes[i] ^ hashes[j]).count("1") <= max_hamming:
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(samples))])


def split_indices(samples: list[Sample], groups: np.ndarray, seed: int = SEED):
    """Stratified, group-aware 70/15/15 split."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.array([s.label for s in samples])
    idx = np.arange(len(samples))
    # 7 folds: 1 -> test, 1 -> val, 5 -> train (~71/14/14)
    folds = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed).split(idx, y, groups))
    test = folds[0][1]
    val = folds[1][1]
    train = np.setdiff1d(idx, np.concatenate([test, val]))
    return train, val, test
