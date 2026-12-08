import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DISCLAIMER = (
    "**Not a medical device.** MRI Tumor Screener is an educational and research demo. "
    "It must not be used for diagnosis, treatment decisions or any clinical purpose. "
    "A radiologist must review every scan."
)


def disclaimer():
    st.error(DISCLAIMER, icon=":material/warning:")


@st.cache_resource(show_spinner="Loading model...")
def get_bundle():
    from btd.infer import load_bundle
    return load_bundle()


def tta_toggle(bundle) -> bool:
    return st.sidebar.toggle("Test-time augmentation (4 views, ~4x slower)", value=bundle.tta_default,
                             help="Averages the model output over the image, its mirror and two small "
                                  "rotations. Whether it helps is measured on the Model card.")


def load_metrics():
    p = ROOT / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None
