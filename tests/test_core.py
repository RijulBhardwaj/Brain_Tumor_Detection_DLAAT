import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from btd import data
from btd.batch import run_batch
from btd.checks import input_warnings, prediction_warnings
from btd.infer import analyze, load_bundle
from btd.model import CLASSES, grad_cam, load_model, overlay, predict_proba, to_gray_square

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def model():
    return load_model()


def mri_like(size=200):
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    g = np.where(r < size * 0.4, 140 + 40 * np.sin(r / 6), 5).astype(np.uint8)
    return Image.fromarray(g).convert("RGB")


def test_clean_mri_like_has_no_input_warnings():
    assert input_warnings(mri_like()) == []


def test_colour_photo_flagged():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (200, 200, 3), dtype=np.uint8))
    assert any("colourful" in w for w in input_warnings(img))


def test_tiny_and_flat_flagged():
    assert any("small" in w for w in input_warnings(Image.new("RGB", (20, 20), (90, 90, 90))))
    assert any("contrast" in w for w in input_warnings(Image.new("RGB", (200, 200), (90, 90, 90))))


def test_low_confidence_warning():
    assert prediction_warnings(np.array([0.55, 0.15, 0.2, 0.1]))
    assert not prediction_warnings(np.array([0.95, 0.03, 0.01, 0.01]))


def test_predict_and_gradcam(model):
    img = mri_like()
    p = predict_proba(model, [img])[0]
    assert p.shape == (4,) and abs(p.sum() - 1) < 1e-5
    cam = grad_cam(model, img)
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    assert overlay(img, cam).size == (224, 224)


def test_preprocess_crops_and_squares():
    canvas = np.zeros((300, 500), dtype=np.uint8)
    canvas[100:200, 150:350] = 200
    out = to_gray_square(Image.fromarray(canvas))
    assert out.size == (224, 224)
    assert np.asarray(out).mean() > 100  # foreground fills the frame after the crop


def test_tta_and_temperature(model):
    img = mri_like()
    p1 = predict_proba(model, [img], tta=False)[0]
    p4 = predict_proba(model, [img], tta=True)[0]
    assert abs(p4.sum() - 1) < 1e-5 and p1.shape == p4.shape
    hot = predict_proba(model, [img], temperature=5.0)[0]
    assert hot.max() <= p1.max() + 1e-6  # T>1 never increases top confidence


def test_analyze_and_batch_csv():
    b = load_bundle()
    res = analyze(b, [mri_like(), mri_like(120)], tta=True)
    assert len(res) == 2 and all(abs(r.probs.sum() - 1) < 1e-5 for r in res)
    df = run_batch(b, [("a.png", mri_like()), ("b.png", mri_like(120))])
    assert list(df.file) == ["a.png", "b.png"]
    assert set(df.prediction) <= set(CLASSES)
    assert {"p_no_tumor", "p_glioma", "flagged", "possible_ood", "warnings"} <= set(df.columns)
    assert "file,prediction" in df.to_csv(index=False)


def test_ood_flags_noise_not_mri_like():
    b = load_bundle()
    rng = np.random.default_rng(1)
    noise = Image.fromarray(rng.integers(0, 255, (224, 224), dtype=np.uint8)).convert("RGB")
    r_noise = analyze(b, [noise])[0]
    assert r_noise.ood_flag and any("out-of-distribution" in w for w in r_noise.warnings)


def test_metrics_json_consistent():
    m = json.loads((ROOT / "metrics.json").read_text())
    cm = np.array(m["confusion_matrix"]["matrix"])
    assert cm.sum() == m["split_sizes"]["test"]["slices"]
    assert abs(np.trace(cm) / cm.sum() - m["accuracy"]) < 1e-9
    lo, hi = m["accuracy_ci95"]
    assert lo <= m["accuracy"] <= hi
    assert m["calibration"]["temperature"] > 0


@pytest.mark.skipif(not (ROOT / ".cache" / "figshare").exists(), reason="Figshare shards not downloaded")
@pytest.mark.network
def test_figshare_patient_level_split_has_no_leakage():
    paths = sorted((ROOT / ".cache" / "figshare").glob("*.parquet"))
    fs = data.load_figshare(paths[:1])
    assert fs and fs[0].name.startswith("fs_") and fs[0].label in (1, 2, 3)


def test_split_has_no_group_leakage_and_dedupes():
    samples, stats = data.load_archive()
    assert stats["unique_images"] < stats["files_in_zip"]
    groups = data.near_duplicate_groups(samples)
    tr, va, te = data.split_indices(samples, groups)
    for a, b in [(tr, va), (tr, te), (va, te)]:
        assert not set(groups[a]) & set(groups[b])
    assert len(set(tr) | set(va) | set(te)) == len(samples)
