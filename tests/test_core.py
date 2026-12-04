import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from btd import data
from btd.batch import run_batch
from btd.checks import input_warnings, prediction_warnings
from btd.model import CLASSES, grad_cam, load_model, overlay, predict_proba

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
    assert prediction_warnings(np.array([0.55, 0.45]))
    assert not prediction_warnings(np.array([0.95, 0.05]))


def test_predict_and_gradcam(model):
    img = mri_like()
    p = predict_proba(model, [img])[0]
    assert p.shape == (2,) and abs(p.sum() - 1) < 1e-5
    cam = grad_cam(model, img)
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1
    assert overlay(img, cam).size == (224, 224)


def test_batch_csv(model):
    df = run_batch(model, [("a.png", mri_like()), ("b.png", mri_like(120))])
    assert list(df.file) == ["a.png", "b.png"]
    assert set(df.prediction) <= set(CLASSES)
    assert {"p_no_tumor", "p_tumor", "flagged", "warnings"} <= set(df.columns)
    assert "file,prediction" in df.to_csv(index=False)


def test_metrics_json_consistent():
    m = json.loads((ROOT / "metrics.json").read_text())
    cm = np.array(m["confusion_matrix"]["matrix"])
    assert cm.sum() == m["split_sizes"]["test"]
    assert abs(np.trace(cm) / cm.sum() - m["accuracy"]) < 1e-9


def test_split_has_no_group_leakage_and_dedupes():
    samples, stats = data.load_archive()
    assert stats["unique_images"] < stats["files_in_zip"]
    groups = data.near_duplicate_groups(samples)
    tr, va, te = data.split_indices(samples, groups)
    for a, b in [(tr, va), (tr, te), (va, te)]:
        assert not set(groups[a]) & set(groups[b])
    assert len(set(tr) | set(va) | set(te)) == len(samples)
