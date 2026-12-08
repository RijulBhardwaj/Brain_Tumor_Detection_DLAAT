import streamlit as st

from app_pages.common import disclaimer, get_bundle, load_metrics, tta_toggle
from btd.dicom import DicomError, read_upload
from btd.infer import analyze
from btd.model import CLASSES, LABELS, grad_cam, overlay, to_gray_square
from btd.report import build_pdf

disclaimer()
st.title("MRI Tumor Screener")
st.caption("Upload one brain MRI slice (JPG, PNG or DICOM). You get calibrated class probabilities, a Grad-CAM "
           "overlay, an out-of-distribution check and a downloadable PDF report.")

bundle = get_bundle()
tta = tta_toggle(bundle)
up = st.file_uploader("MRI slice", type=["jpg", "jpeg", "png", "dcm", "dicom"], key="single")
if up:
    try:
        img, meta = read_upload(up.name, up.getvalue())
    except DicomError as e:
        st.error(str(e))
        st.stop()
    if meta.get("warning"):
        st.warning(meta["warning"], icon=":material/report:")
    if meta:
        st.caption(f"DICOM read: modality {meta.get('modality')}. Patient identifiers are ignored and never shown or stored.")
    r = analyze(bundle, [img], tta=tta)[0]
    for w in r.warnings:
        st.warning(w, icon=":material/report:")
    c1, c2, c3 = st.columns([1, 1, 1])
    c1.image(to_gray_square(img), caption="Input (cropped to the foreground, resized to 224x224)")
    cam = grad_cam(bundle.model, img, r.top)
    ov = overlay(img, cam)
    c2.image(ov, caption=f"Grad-CAM for '{LABELS[CLASSES[r.top]]}'")
    c3.metric("Model output", LABELS[CLASSES[r.top]], f"{r.probs[r.top]:.1%} calibrated probability",
              delta_color="off")
    st.bar_chart({LABELS[c]: float(p) for c, p in zip(CLASSES, r.probs, strict=True)}, horizontal=True)
    st.caption(("TTA on. " if tta else "") + "Probabilities are temperature-scaled on a validation set "
               "(see Model card for calibration error). Grad-CAM is not a tumour segmentation. "
               "Calibration is measured on the same data sources only; it does not hold for other scanners.")
    m = load_metrics()
    info = f"Model: MobileNetV3-Small, test accuracy {m['accuracy']:.1%} (n={m['split_sizes']['test']['slices']})." if m else ""
    pdf = build_pdf(up.name, to_gray_square(img), ov, r.probs, r.raw_probs, r.warnings, tta,
                    bundle.temperature_tta if tta else bundle.temperature, info)
    st.download_button("Download PDF report", pdf, "mri_screener_report.pdf", "application/pdf",
                       icon=":material/picture_as_pdf:")
else:
    st.info("Upload an image to begin.")
