import pandas as pd
import streamlit as st

from app_pages.common import ROOT, disclaimer, load_metrics

disclaimer()
st.title("Model card")
m = load_metrics()
if not m:
    st.error("metrics.json not found. Run `python train.py`.")
    st.stop()

st.subheader("Intended use")
st.write("Educational and research demonstration of CNN-based 4-class classification (glioma / meningioma / "
         "pituitary tumour / no tumour) on 2D brain MRI slices. Not for clinical use.")

t, s, d = m["training"], m["split_sizes"], m["dataset"]
st.subheader("Model")
st.write(f"{t['model']}; {t['epochs']} epochs, batch {t['batch_size']}, AdamW max lr {t['lr']}, seed {t['seed']}, "
         f"input {t['image_size']}x{t['image_size']}, {t['loss']}. Trained on CPU in {t['train_seconds']} s. "
         f"Checkpoint chosen by {t['model_selection']}. Inference: {m['inference_mode']}.")

st.subheader("Data and licence")
st.write(f"**Tumour slices:** Figshare brain tumour dataset (Cheng et al., 2015; DOI 10.6084/m9.figshare.1512427), "
         "3,064 T1 contrast-enhanced slices from 233 patients, read from the Hugging Face mirror "
         f"`{d['figshare'].split('mirror ')[-1].rstrip(')')}`. **Licence:** the Hugging Face mirror card and secondary "
         "sources state CC BY 4.0; the Figshare API did not return a licence field when checked, so verify it on the "
         "Figshare record before redistributing. The data is downloaded only for training and is not in this "
         "repository; cite Cheng et al. when reusing.  \n"
         f"**No-tumour slices:** {d['no_tumor']}; the licence of that Kaggle set is not stated.  \n"
         f"**Split** ({t['split']}): " + "; ".join(
             f"{k} {v['slices']} slices / {v['groups']} groups" for k, v in s.items()) + ".")
st.warning("The no-tumour class comes from a different source than all tumour classes, so the "
           "tumour-vs-none decision may partly reflect source differences rather than pathology. "
           "Only the 3-way tumour-type result is measured within one source.", icon=":material/science:")

st.subheader(f"Test metrics ({m['evaluated_on']})")
ci = lambda k: f"[{m[k + '_ci95'][0]:.3f}, {m[k + '_ci95'][1]:.3f}]"  # noqa: E731
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{m['accuracy']:.1%}", ci("accuracy"), delta_color="off")
c2.metric("Macro F1", f"{m['macro_f1']:.3f}", ci("macro_f1"), delta_color="off")
c3.metric("Expected calibration error", f"{m['ece']:.3f}", ci("ece"), delta_color="off")
st.caption("Brackets: 95% bootstrap confidence intervals resampling whole patients (2,000 resamples).")
pc = pd.DataFrame(m["per_class"]).T
pc["recall 95% CI"] = pc["recall_ci95"].map(lambda v: f"[{v[0]:.2f}, {v[1]:.2f}]")
pc = pc[["support", "n_groups", "precision", "recall", "recall 95% CI"]]
st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}"}))
b = m["binary_tumour_vs_none"]
st.write(f"Tumour type among true tumour slices: **{m['tumour_type_accuracy_among_tumour_slices']:.1%}** "
         f"(95% CI {m['tumour_type_accuracy_ci95'][0]:.3f}-{m['tumour_type_accuracy_ci95'][1]:.3f}). "
         f"Collapsed to tumour vs none: accuracy {b['accuracy']:.1%} "
         f"(CI {b['accuracy_ci95'][0]:.3f}-{b['accuracy_ci95'][1]:.3f}), sensitivity {b['sensitivity']:.1%}, "
         f"specificity {b['specificity']:.1%} (only {b['n_none']} no-tumour test slices).")
cm = m["confusion_matrix"]
st.write("Confusion matrix (rows = true class, columns = predicted class)")
st.dataframe(pd.DataFrame(cm["matrix"], index=[f"true {x}" for x in cm["labels"]],
                          columns=[f"pred {x}" for x in cm["labels"]]))

st.subheader("Calibration and test-time augmentation")
cal = m["calibration"]
st.write(f"Temperature T = {cal['temperature']:.2f} fitted on the validation split only. Test ECE: "
         f"{cal['test_uncalibrated']['ece']:.3f} uncalibrated -> {cal['test_temperature_scaled']['ece']:.3f} "
         f"after scaling; NLL {cal['test_uncalibrated']['nll']:.3f} -> {cal['test_temperature_scaled']['nll']:.3f}. "
         f"TTA (4 views, T = {cal['temperature_tta']:.2f}): accuracy {cal['test_tta_temperature_scaled']['accuracy']:.1%} "
         f"vs {cal['test_temperature_scaled']['accuracy']:.1%} without, ECE "
         f"{cal['test_tta_temperature_scaled']['ece']:.3f} vs {cal['test_temperature_scaled']['ece']:.3f}. "
         f"TTA is {'on' if cal['tta_chosen'] else 'off'} by default (chosen on validation NLL).")
img = ROOT / "assets" / "reliability.png"
if img.exists():
    st.image(str(img), width=420)

st.subheader("Out-of-distribution detection")
o = m["ood"]
st.write(f"AUROC separating test MRI from a proxy non-MRI set ({o['proxy_ood_set']}): " +
         ", ".join(f"{k} {v:.3f}" for k, v in o["auroc"].items()) +
         f". The app uses **{o['primary']}** with a threshold at the 95th percentile of validation scores "
         "(so about 5% of genuine slices are flagged by construction). This proxy set is easy: it does not "
         "prove the detector catches other MRI sequences, other organs or other scanners.")

st.subheader("Limitations")
st.markdown("""
- **Single-centre tumour data** (two Chinese hospitals, T1 contrast-enhanced only); will not generalise to other scanners, sequences or planes.
- **No-tumour class is tiny and from another source** (see warning above); its metrics have very wide intervals.
- Slices, not volumes; no segmentation (Grad-CAM is not one); no tumour grade, size or location.
- Calibration holds only for data like the test split; it does not make probabilities clinical risks.
- Not clinically validated, not regulated, not a medical device.
""")
