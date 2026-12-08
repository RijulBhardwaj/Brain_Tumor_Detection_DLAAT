import streamlit as st

st.set_page_config(page_title="MRI Tumor Screener", page_icon=":material/neurology:", layout="wide")

pages = [
    st.Page("app_pages/screen.py", title="Screen a slice", icon=":material/neurology:", default=True),
    st.Page("app_pages/batch.py", title="Batch mode", icon=":material/table:"),
    st.Page("app_pages/model_card.py", title="Model card", icon=":material/fact_check:"),
]
st.navigation(pages).run()
