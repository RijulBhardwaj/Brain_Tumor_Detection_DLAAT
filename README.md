# MRI Tumor Screener

**Live app:** [https://rijulbhardwaj-brain-tumor-detection-dlaat-streamlit-app-in24h2.streamlit.app/](https://rijulbhardwaj-brain-tumor-detection-dlaat-streamlit-app-in24h2.streamlit.app/)

> **Not a medical device.** Educational and research decision-support demo only. Never use it for diagnosis or treatment decisions.

A Streamlit app that classifies a 2D brain MRI slice as *glioma / meningioma / pituitary tumour / no tumour*, gives **calibrated** probabilities, a Grad-CAM overlay, an embedding-based **out-of-distribution** flag, accepts **DICOM**, and exports a **PDF report**.

[![CI](https://github.com/RijulBhardwaj/brain_tumor_detection_dlaat/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/brain_tumor_detection_dlaat/actions/workflows/ci.yml) [![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/brain_tumor_detection_dlaat&branch=main&mainModule=streamlit_app.py)

## Screenshots

![Screen a slice: class, calibrated probability and Grad-CAM overlay](docs/screenshots/screen.png)
![Model card page](docs/screenshots/model-card.png)

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py   # upload an MRI slice (JPG/PNG/DICOM) on the first page
```

## Use cases

- A student or ML engineer who needs an honestly evaluated, reproducible medical-imaging baseline: patient-level split, confidence intervals, calibration and OOD checks.
- A research team demonstrating a DICOM-in, PDF-out workflow to non-ML colleagues.
- Teaching calibration, Grad-CAM and out-of-distribution detection on a real imaging task.

**Not for** clinicians or patients; it is not validated or regulated.

## Features

- **Screen a slice** (JPG/PNG/DICOM): 4-class probabilities (temperature-scaled), Grad-CAM, warnings (colour/contrast/size heuristics + Mahalanobis OOD flag), optional test-time augmentation, PDF report.
- **DICOM** via pydicom: rescale slope/intercept, window, MONOCHROME1, multi-frame (middle frame). Patient identifiers are never read, shown or put in the PDF.
- **Batch mode:** images, DICOM or a ZIP -> table + CSV (`prediction`, probabilities, `flagged`, `possible_ood`).
- **Model card:** metrics with patient-level bootstrap CIs, confusion matrix, reliability plot, TTA and OOD results.

## Metrics

Held-out test split: n=450 slices from 41 patients/groups, never used for training, model selection or calibration. Inference mode: TTA (4 views) + temperature scaling. Patient-level cluster bootstrap, 2,000 resamples, 95% CI.

| class | precision | recall | recall 95% CI | support |
|---|---|---|---|---|
| no_tumor | 1.000 | 1.000 | [1.000, 1.000] | 13 (8 patients/groups) |
| glioma | 0.971 | 0.971 | [0.931, 1.000] | 205 (13 patients/groups) |
| meningioma | 0.989 | 0.921 | [0.786, 0.989] | 101 (11 patients/groups) |
| pituitary | 0.949 | 1.000 | [1.000, 1.000] | 131 (9 patients/groups) |

- Accuracy **96.9%** [0.940, 0.990]; macro-F1 0.975 [0.943, 0.991].
- Tumour type among true tumour slices: 96.8% [0.938, 0.989] (within-source, the most meaningful number).
- Tumour vs none: 100.0%, but only 13 no-tumour test slices and they come from a different source, so this is likely inflated by source differences.
- Calibration (test): ECE 0.011 uncalibrated -> 0.016 with temperature T=1.54 (fitted on validation); NLL 0.081 -> 0.087.
- TTA (4 views): accuracy 96.9% vs 97.1% without; test ECE 0.018 vs 0.016. TTA won on validation NLL and is the default, but on test it is not clearly better; it is a toggle.
- OOD AUROC (test MRI vs 192 non-MRI images (crops of 2 photographs, noise, gradients)): Mahalanobis 1.000, energy 0.951, max-softmax 0.888. Easy non-MRI proxy; not proof for other MRI sequences or organs.

**Before -> after.** Before: binary tumour/no tumour, 228 unique Kaggle images, 87.9% accuracy on n=33 (patient IDs unavailable, possible leakage, uncalibrated). After: 4-class, 3,064 Figshare slices from 233 patients + 87 Kaggle no-tumour images, patient-level split, n=450 test slices. The numbers are not directly comparable (different task and data).

## Data and licences

- Figshare brain tumour dataset, Cheng et al. 2015 (DOI 10.6084/m9.figshare.1512427): 3,064 T1-CE slices, 233 patients. Read from the Hugging Face mirror `MedOtter/Figshare_Brain_Tumor`, whose card states **CC BY 4.0**. The Figshare API returned an empty licence field when checked, so confirm on the Figshare record before redistributing. Not stored in this repo; please cite Cheng et al.
- No-tumour class: 87 unique images from `archive.zip` (Kaggle, Navoneel Chakrabarty); licence not stated.

## How it works

`btd/` = logic (data, model, calibration, OOD, DICOM, report, inference); `app_pages/` + `streamlit_app.py` = thin UI. MobileNetV3-Small (ImageNet init), 12 epochs on CPU, class-weighted loss, checkpoint by validation macro-F1. Preprocessing crops to the foreground and pads to a square to reduce source-specific borders. Split: StratifiedGroupKFold (patient ID for Figshare, near-duplicate hash group for Kaggle), asserted leak-free. Temperature fitted on validation; Mahalanobis (tied covariance on 576-d embeddings, trained on train split) thresholded at the 95th percentile of validation scores.

## Limitations

- Two-hospital, T1-CE-only tumour data; will not generalise to other scanners/sequences/planes.
- No-tumour class is tiny and from a different source (source confound).
- By construction ~5% of genuine slices are OOD-flagged. Calibration holds only for similar data.
- Slices, not volumes; Grad-CAM is not segmentation. Not clinically validated.

## Tests and retraining

```bash
pip install -r requirements-dev.txt
python -m pytest -q -m "not network"   # 26 tests, including an AppTest smoke test per page
ruff check .
python train.py                         # retrain: downloads ~700 MB of Figshare shards to .cache/, ~20 min on 4 CPU cores
```

CI runs the tests and lint.

## Deploy

Use the "Deploy to Streamlit" badge above (one tap). Manual: share.streamlit.io, branch `main`, main file `streamlit_app.py`, Python 3.13. No secrets. Weights (6 MB) are in the repo.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
