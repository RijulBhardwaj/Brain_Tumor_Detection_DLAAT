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
def get_model():
    from btd.model import load_model
    return load_model()


def load_metrics():
    p = ROOT / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None
