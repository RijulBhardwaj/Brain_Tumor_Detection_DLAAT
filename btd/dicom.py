"""Read a DICOM slice into an 8-bit PIL image. Patient identifiers are never read or returned."""
from __future__ import annotations

import io

import numpy as np
import pydicom
from PIL import Image


class DicomError(ValueError):
    pass


def dicom_to_image(raw: bytes) -> tuple[Image.Image, dict]:
    """Return (8-bit RGB image, safe metadata). Handles rescale slope/intercept, window centre/width,
    MONOCHROME1 inversion and multi-frame files (middle frame). Patient name/ID/dates are ignored."""
    try:
        ds = pydicom.dcmread(io.BytesIO(raw), force=False)
        arr = ds.pixel_array
    except Exception as e:  # corrupt, not DICOM, or unsupported transfer syntax
        raise DicomError(f"Could not read DICOM pixel data: {e}") from e
    if arr.ndim == 4 or (arr.ndim == 3 and arr.shape[-1] not in (3, 4) and ds.get("SamplesPerPixel", 1) == 1):
        arr = arr[arr.shape[0] // 2]
    if arr.ndim == 3:  # already RGB
        return Image.fromarray(arr[..., :3].astype(np.uint8)), {"modality": str(ds.get("Modality", "?"))}
    a = arr.astype(np.float32) * float(ds.get("RescaleSlope", 1) or 1) + float(ds.get("RescaleIntercept", 0) or 0)
    wc, ww = ds.get("WindowCenter"), ds.get("WindowWidth")
    if wc is not None and ww is not None:
        wc = float(wc[0] if hasattr(wc, "__len__") else wc)
        ww = float(ww[0] if hasattr(ww, "__len__") else ww)
        lo, hi = wc - ww / 2, wc + ww / 2
    else:
        lo, hi = np.percentile(a, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(a.min()), float(a.max())
    a8 = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255
    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        a8 = 255 - a8
    meta = {"modality": str(ds.get("Modality", "?")), "rows": int(a.shape[0]), "columns": int(a.shape[1])}
    if str(ds.get("Modality", "MR")) not in ("MR", "?"):
        meta["warning"] = f"Modality is {meta['modality']}, not MR; this tool only expects MRI."
    return Image.fromarray(a8.astype(np.uint8)).convert("RGB"), meta


def is_dicom(name: str, raw: bytes) -> bool:
    return name.lower().endswith((".dcm", ".dicom")) or raw[128:132] == b"DICM"


def read_upload(name: str, raw: bytes) -> tuple[Image.Image, dict]:
    """Decode an uploaded JPG/PNG/DICOM into an RGB PIL image."""
    if is_dicom(name, raw):
        return dicom_to_image(raw)
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB"), {}
    except Exception as e:
        raise DicomError(f"Could not read {name} as an image: {e}") from e
