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


def test_batch_page():
    at = run("app_pages/batch.py")
    assert at.title[0].value == "Batch mode"


def test_model_card_page():
    at = run("app_pages/model_card.py")
    assert any("Accuracy" == m.label for m in at.metric)
