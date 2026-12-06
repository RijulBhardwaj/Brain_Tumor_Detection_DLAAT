"""Dataset loading, de-duplication and leakage-aware splitting."""
from __future__ import annotations

import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["no_tumor", "tumor"]  # Kaggle archive: folder "no" -> 0, folder "yes" -> 1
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
            md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()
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


# ---------------------------------------------------------------------------------------------
# Figshare brain tumour dataset (Cheng et al. 2015, 3,064 T1-CE slices, 233 patients, with patient IDs)
HF_REPO = "MedOtter/Figshare_Brain_Tumor"  # Hugging Face mirror of https://doi.org/10.6084/m9.figshare.1512427
HF_FILES = ["data/test-00000-of-00001.parquet", "data/train-00000-of-00003.parquet",
            "data/train-00001-of-00003.parquet", "data/train-00002-of-00003.parquet"]
FIGSHARE_LABELS = {"glioma": 1, "meningioma": 2, "pituitary": 3}  # 0 = no_tumor


def download_figshare(dest: Path, timeout: int = 900) -> list[Path]:
    """Download the parquet shards (about 700 MB) from the Hugging Face mirror. Not used by the app."""
    import requests

    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for f in HF_FILES:
        p = dest / Path(f).name
        if not p.exists() or p.stat().st_size == 0:
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{f}"
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(p, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
        out.append(p)
    return out


def load_figshare(paths: list[Path]) -> list[Sample]:
    """Decode shards into Samples; 16-bit slices are min-max scaled to 8 bit (as in the dataset README).
    `name` is the patient-level group id ("fs_<PID>")."""
    import pyarrow.parquet as pq

    out: list[Sample] = []
    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.metadata.num_row_groups):
            for row in pf.read_row_group(rg, columns=["id", "pid", "label_name", "image"]).to_pylist():
                a = np.asarray(Image.open(io.BytesIO(row["image"]["bytes"])), dtype=np.float32)
                lo, hi = a.min(), a.max()
                a8 = ((a - lo) / (hi - lo) * 255).astype(np.uint8) if hi > lo else a.astype(np.uint8)
                out.append(Sample(f"fs_{row['pid']}", FIGSHARE_LABELS[row["label_name"]],
                                  f"fs_slice_{row['id']}", Image.fromarray(a8).convert("RGB")))
    return out
