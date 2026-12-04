import pandas as pd
import streamlit as st

from app_pages.common import disclaimer, load_metrics

disclaimer()
st.title("Model card")
m = load_metrics()
if not m:
    st.error("metrics.json not found. Run `python train.py`.")
    st.stop()

st.subheader("Intended use")
st.write("Educational and research demonstration of CNN-based binary classification (tumour / no tumour) on "
         "2D brain MRI slices. Not for clinical use.")

st.subheader("Model")
t = m["training"]
st.write(f"{t['model']}; {t['epochs']} epochs, batch {t['batch_size']}, AdamW lr {t['lr']}, seed {t['seed']}, "
         f"input {t['image_size']}x{t['image_size']}. Trained on CPU in {t['train_seconds']} s. "
         "The checkpoint with the best validation accuracy was kept.")

st.subheader("Data")
d = m["dataset"]
s = m["split_sizes"]
st.write(f"Source: Kaggle \"Brain MRI Images for Brain Tumor Detection\" (Navoneel Chakrabarty), shipped as "
         f"`archive.zip`. The archive holds {d['files_in_zip']} files, but {d['exact_duplicates_removed']} are "
         f"byte-identical duplicates, leaving {d['unique_images']} unique images "
         f"({d['per_class']['tumor']} tumour, {d['per_class']['no_tumor']} no tumour). "
         f"Split: train {s['train']} / validation {s['val']} / test {s['test']}. "
         "**Licence:** the licence is not stated in this repository or the archive; check the Kaggle page before "
         "any redistribution or reuse beyond this demo.")

st.subheader(f"Test metrics ({m['evaluated_on']})")
c1, c2 = st.columns(2)
c1.metric("Accuracy", f"{m['accuracy']:.1%}")
c2.metric("Best validation accuracy (used to pick the epoch)", f"{m['validation_accuracy_best_epoch']:.1%}")
pc = pd.DataFrame(m["per_class"]).T.rename(columns={"f1-score": "f1"})
pc["support"] = pc["support"].astype(int)
st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}))

cm = m["confusion_matrix"]
st.write("Confusion matrix (rows = true class, columns = predicted class)")
st.dataframe(pd.DataFrame(cm["matrix"], index=[f"true {l}" for l in cm["labels"]],
                          columns=[f"pred {l}" for l in cm["labels"]]))
st.caption(f"With only {s['test']} test images, every metric has a wide uncertainty "
           "(one image is about 3 percentage points of accuracy).")

st.subheader("Limitations")
st.markdown("""
- **Tiny dataset** (hundreds of images) from a single public collection; results will not generalise to other scanners, protocols, sequences or planes.
- **Possible leakage:** the dataset has no patient IDs. Near-duplicate images were grouped and kept on one side of the split, but slices of the same patient may still appear in both train and test, which would inflate the metrics.
- Binary output only: no tumour type, grade, size or location. Grad-CAM is not a segmentation.
- Probabilities are not calibrated; the low-confidence and input checks are simple heuristics, not a validated out-of-distribution detector.
- Not clinically validated, not regulated, not a medical device.
""")
