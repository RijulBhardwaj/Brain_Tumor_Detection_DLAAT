import streamlit as st
from PIL import Image

from app_pages.common import disclaimer, get_model
from btd.checks import input_warnings, prediction_warnings
from btd.model import CLASSES, LABELS, grad_cam, overlay, predict_proba

disclaimer()
st.title("MRI Tumor Screener")
st.caption("Upload one brain MRI slice (JPG/PNG). You get class probabilities, a Grad-CAM overlay and reliability warnings.")

up = st.file_uploader("MRI slice", type=["jpg", "jpeg", "png"], key="single")
if up:
    try:
        img = Image.open(up).convert("RGB")
    except Exception:
        st.error("Could not read this file as an image.")
        st.stop()
    model = get_model()
    probs = predict_proba(model, [img])[0]
    warns = input_warnings(img) + prediction_warnings(probs)
    for w in warns:
        st.warning(w, icon=":material/report:")
    top = int(probs.argmax())
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.image(img.resize((224, 224)), caption="Input (resized to 224x224)")
    cam = grad_cam(model, img, top)
    c2.image(overlay(img, cam), caption=f"Grad-CAM for '{LABELS[CLASSES[top]]}'")
    c3.metric("Model output", LABELS[CLASSES[top]], f"{probs[top]:.1%} probability", delta_color="off")
    st.bar_chart({LABELS[c]: float(p) for c, p in zip(CLASSES, probs)}, horizontal=True)
    st.caption("Grad-CAM highlights regions that influenced the output; it is not a tumour segmentation "
               "and may highlight irrelevant areas. Probabilities are not calibrated clinical risk.")
else:
    st.info("Upload an image to begin.")
