import io
import zipfile

import streamlit as st
from PIL import Image

from app_pages.common import disclaimer, get_model
from btd.batch import run_batch

disclaimer()
st.title("Batch mode")
st.caption("Upload several images (or one ZIP of images) and download the predictions as CSV.")

files = st.file_uploader("MRI slices", type=["jpg", "jpeg", "png", "zip"], accept_multiple_files=True, key="batch")
MAX = 200
if files:
    items, skipped = [], []
    for f in files:
        if f.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(f) as z:
                    for n in z.namelist():
                        if n.lower().endswith((".jpg", ".jpeg", ".png")) and not n.endswith("/"):
                            try:
                                items.append((n, Image.open(io.BytesIO(z.read(n))).convert("RGB")))
                            except Exception:
                                skipped.append(n)
            except zipfile.BadZipFile:
                skipped.append(f.name)
        else:
            try:
                items.append((f.name, Image.open(f).convert("RGB")))
            except Exception:
                skipped.append(f.name)
    if len(items) > MAX:
        st.warning(f"Only the first {MAX} images are processed.")
        items = items[:MAX]
    if skipped:
        st.warning("Could not read: " + ", ".join(skipped))
    if items:
        with st.spinner(f"Analysing {len(items)} images..."):
            df = run_batch(get_model(), items)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.caption(f"{int(df.flagged.sum())} of {len(df)} images flagged (low confidence or unusual input).")
        st.download_button("Download CSV", df.to_csv(index=False).encode(), "predictions.csv", "text/csv")
else:
    st.info("Upload images to begin.")
