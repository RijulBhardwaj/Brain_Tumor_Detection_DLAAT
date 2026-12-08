import zipfile

import streamlit as st

from app_pages.common import disclaimer, get_bundle, tta_toggle
from btd.batch import run_batch
from btd.dicom import DicomError, read_upload

disclaimer()
st.title("Batch mode")
st.caption("Upload several images (JPG/PNG/DICOM) or one ZIP and download the predictions as CSV.")

bundle = get_bundle()
tta = tta_toggle(bundle)
EXT = (".jpg", ".jpeg", ".png", ".dcm", ".dicom")
files = st.file_uploader("MRI slices", type=["jpg", "jpeg", "png", "dcm", "dicom", "zip"],
                         accept_multiple_files=True, key="batch")
MAX = 200
if files:
    items, skipped = [], []

    def add(name, raw):
        try:
            items.append((name, read_upload(name, raw)[0]))
        except DicomError:
            skipped.append(name)

    for f in files:
        if f.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if n.lower().endswith(EXT) and not n.endswith("/"):
                            add(n, z.read(n))
            except zipfile.BadZipFile:
                skipped.append(f.name)
        else:
            add(f.name, f.getvalue())
    if len(items) > MAX:
        st.warning(f"Only the first {MAX} images are processed.")
        items = items[:MAX]
    if skipped:
        st.warning("Could not read: " + ", ".join(skipped))
    if items:
        with st.spinner(f"Analysing {len(items)} images..."):
            df = run_batch(bundle, items, tta=tta)
        st.dataframe(df, width="stretch", hide_index=True)
        st.caption(f"{int(df.flagged.sum())} of {len(df)} images flagged "
                   f"({int(df.possible_ood.sum())} possible out-of-distribution).")
        st.download_button("Download CSV", df.to_csv(index=False).encode(), "predictions.csv", "text/csv")
else:
    st.info("Upload images to begin.")
