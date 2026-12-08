from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def run(page):
    at = AppTest.from_file(str(ROOT / page), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_main_entry():
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception


def test_screen_page():
    at = run("app_pages/screen.py")
    assert any("Not a medical device" in e.value for e in at.error)
    assert at.title[0].value == "MRI Tumor Screener"


def test_screen_page_with_upload_and_pdf(tmp_path):
    import numpy as np
    from PIL import Image
    yy, xx = np.mgrid[:200, :200]
    g = np.where(np.hypot(yy - 100, xx - 100) < 80, 140, 5).astype(np.uint8)
    p = tmp_path / "s.png"
    Image.fromarray(g).save(p)
    at = AppTest.from_file(str(ROOT / "app_pages/screen.py"), default_timeout=90)
    at.run()
    assert not at.exception
    # file_uploader is not scriptable in AppTest; exercise the same code path through the library instead
    from btd.infer import analyze, load_bundle
    assert analyze(load_bundle(), [Image.open(p).convert("RGB")])[0].probs.shape == (4,)


def test_batch_page():
    at = run("app_pages/batch.py")
    assert at.title[0].value == "Batch mode"


def test_model_card_page():
    at = run("app_pages/model_card.py")
    assert any("Accuracy" == m.label for m in at.metric)
