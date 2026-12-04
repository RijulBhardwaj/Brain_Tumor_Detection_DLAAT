# MRI Tumor Screener

> **Not a medical device.** Educational and research decision-support demo only. Never use it for diagnosis or treatment decisions.

A Streamlit app that classifies a 2D brain MRI slice as *tumour* / *no tumour*, explains the output with a Grad-CAM overlay, and warns when the input or the prediction looks unreliable.

**For:** students and researchers who want to see an end-to-end, honestly evaluated small medical-imaging classifier. **Not for:** clinicians or patients.

## Features
- **Screen a slice:** class probabilities, Grad-CAM overlay, warnings (non-grayscale / colourful input, tiny or flat images, bright background, odd aspect ratio, top probability < 80%).
- **Batch mode:** upload several images or a ZIP, get a table and a CSV (`prediction`, probabilities, `flagged`, `warnings`).
- **Model card:** real test metrics, confusion matrix, data source, limitations.

## How it works
`btd/` holds the logic (data, model + Grad-CAM, checks, batch); `app_pages/` and `streamlit_app.py` are the thin UI. The model is torchvision MobileNetV3-Small (ImageNet initialisation, downloaded once from download.pytorch.org), fully fine-tuned for 30 epochs on CPU (about 2.5 min). `python train.py` reproduces `weights/mobilenetv3_small_brain_mri.pt` (6 MB) and `metrics.json` (seed 42).

Data: `archive.zip` (Kaggle "Brain MRI Images for Brain Tumor Detection", Navoneel Chakrabarty). 506 files, of which 278 are byte-identical duplicates (the zip contains two copies plus repeats) -> **228 unique images** (141 tumour, 87 no tumour). Split 162 / 33 / 33 (train / val / test), stratified and grouped by perceptual-hash near-duplicates because the dataset has **no patient IDs**; the best epoch is chosen on validation only.

## Metrics (held-out test split, n = 33, from `metrics.json`)
| class | precision | recall | F1 | support |
|---|---|---|---|---|
| no_tumor | 0.765 | 1.000 | 0.867 | 13 |
| tumor | 1.000 | 0.800 | 0.889 | 20 |

Accuracy 87.9% (29/33). Confusion matrix (rows true, cols predicted): no_tumor [13, 0], tumor [4, 16]. Best validation accuracy 90.9% (n = 33). With 33 test images the uncertainty is large (one image = 3 points).

## Limitations
- Tiny, single-source dataset; will not generalise to other scanners, sequences or planes.
- Possible patient-level leakage between splits (no patient IDs), which would inflate the numbers.
- Binary output only; Grad-CAM is not a segmentation; probabilities are uncalibrated.
- The input checks are heuristics, not a validated OOD detector.
- Dataset licence is not stated in this repo or the archive; check the Kaggle page before reuse or redistribution.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
pip install -r requirements-dev.txt && pytest      # tests
python train.py                                    # optional: retrain
```

## Deploy
share.streamlit.io, main file `streamlit_app.py`. No secrets needed; weights are in the repo.
