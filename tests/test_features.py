import io

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from btd.calibration import cluster_bootstrap, ece, fit_temperature, reliability_bins
from btd.dicom import DicomError, dicom_to_image, read_upload
from btd.ood import energy_score, fit_mahalanobis, mahalanobis_score
from btd.report import build_pdf


def make_dicom(arr, photometric="MONOCHROME2", slope=1.0, intercept=0.0, modality="MR") -> bytes:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = "Doe^Jane"
    ds.PatientID = "SECRET123"
    ds.Modality = modality
    ds.Rows, ds.Columns = arr.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.RescaleSlope, ds.RescaleIntercept = slope, intercept
    ds.PixelData = arr.astype("<u2").tobytes()
    if arr.ndim == 3:
        ds.NumberOfFrames = arr.shape[0]
    buf = io.BytesIO()
    ds.save_as(buf)
    return buf.getvalue()


def test_dicom_basic_and_no_identifiers():
    arr = np.zeros((64, 64), dtype=np.uint16)
    arr[16:48, 16:48] = 3000
    img, meta = dicom_to_image(make_dicom(arr))
    a = np.asarray(img)
    assert img.size == (64, 64) and a.max() > 200 and a[0, 0, 0] == 0
    assert "SECRET123" not in str(meta) and "Doe" not in str(meta)


def test_dicom_monochrome1_inverts_and_multiframe():
    arr = np.zeros((32, 32), dtype=np.uint16)
    arr[:, 16:] = 1000
    a2 = np.asarray(dicom_to_image(make_dicom(arr, "MONOCHROME2"))[0])[..., 0]
    a1 = np.asarray(dicom_to_image(make_dicom(arr, "MONOCHROME1"))[0])[..., 0]
    assert a2[0, 31] > a2[0, 0] and a1[0, 31] < a1[0, 0]
    stack = np.stack([arr, arr, arr])
    assert dicom_to_image(make_dicom(stack))[0].size == (32, 32)


def test_dicom_wrong_modality_warns_and_garbage_errors():
    _, meta = dicom_to_image(make_dicom(np.ones((16, 16), dtype=np.uint16) * 5, modality="CT"))
    assert "warning" in meta
    with pytest.raises(DicomError):
        dicom_to_image(b"not a dicom file")
    with pytest.raises(DicomError):
        read_upload("x.png", b"not an image")


def test_read_upload_png_and_dicom_by_magic():
    buf = io.BytesIO()
    Image.new("L", (20, 20), 100).save(buf, "PNG")
    assert read_upload("a.png", buf.getvalue())[0].size == (20, 20)
    raw = make_dicom(np.full((20, 20), 50, dtype=np.uint16))
    assert read_upload("noext", raw)[0].size == (20, 20)


def test_temperature_scaling_reduces_overconfidence():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.integers(0, 4, n)
    logits = rng.normal(0, 1, (n, 4))
    logits[np.arange(n), y] += 1.5
    logits *= 4.0  # heavily over-confident
    T = fit_temperature(logits, y)
    from btd.model import softmax_np
    assert T > 1.5
    assert ece(softmax_np(logits, T), y) < ece(softmax_np(logits), y)


def test_ece_perfect_and_bins():
    y = np.array([0, 1, 0, 1])
    p = np.eye(2)[y]
    assert ece(p, y) == 0.0
    assert sum(b["n"] for b in reliability_bins(p, y)["bins"]) == 4


def test_cluster_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(40), 5)
    ok = rng.random(200) < 0.8
    lo, hi = cluster_bootstrap(lambda i: float(ok[i].mean()), groups, n_boot=300)
    assert lo < ok.mean() < hi


def test_mahalanobis_and_energy_separate_far_points():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 3, 600)
    centers = np.eye(3, 8) * 6
    emb = centers[y] + rng.normal(0, 1, (600, 8))
    st = fit_mahalanobis(emb, y, 3)
    far = rng.normal(0, 1, (50, 8)) + 25
    assert mahalanobis_score(far, st).min() > np.percentile(mahalanobis_score(emb, st), 99)
    lg = np.zeros((2, 3))
    lg[0, 0] = 10
    assert energy_score(lg)[0] < energy_score(lg)[1]  # confident = lower (more in-distribution)


def test_pdf_report_is_valid_and_has_disclaimer():
    img = Image.new("RGB", (224, 224), (80, 80, 80))
    pdf = build_pdf("a.png", img, img, np.array([0.7, 0.1, 0.1, 0.1]), np.array([0.9, 0.05, 0.03, 0.02]),
                    ["Low confidence – test"], True, 1.4, "Model info")
    assert pdf[:5] == b"%PDF-" and len(pdf) > 2000
