# Upgrade decisions (elephant / goldfish review)

Research basis (bounded, 2 web searches plus API checks): brain-MRI AI on the market is mostly triage
(stroke/haemorrhage: Viz.ai, Aidoc, Brainomix, RapidAI) and tumour segmentation/volumetry (e.g. Cortechs NeuroQuant
Brain Tumor); reviews stress integration with PACS/DICOM, explainability and trust in confidence values, and that
real-world adoption for tumour imaging is limited. Published work on this very dataset warns about
duplicate and patient-overlap leakage. Persona: a student or research engineer who needs an honestly evaluated,
reproducible imaging baseline with DICOM input and a shareable report. Not clinicians.

Elephant = what we know about the repo (tiny dataset, no patient IDs, 33-image test, ~1 GB RAM / CPU cold start).
Goldfish = would a first-time user get value in 10 seconds.

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| Binary tumour/no-tumour on 228 images | Leakage risk, n=33 test, 87.9% with huge CI | "Tumour yes/no" is clear but untrustworthy | IMPROVE -> 4-class on Figshare (3,064 slices, patient IDs) + no-tumour set |
| Patient-level split + bootstrap CIs | Old split could not be patient-level | Numbers with intervals read as honest | ADD |
| Grad-CAM, batch CSV, warnings | Works, cheap, tested | Valued | KEEP |
| Temperature scaling, ECE, reliability plot | Softmax overconfident on small data; free at inference | "85%" means something | ADD |
| Test-time augmentation | 4x CPU cost; may not help | Toggle, off unless validated | ADD (toggle; default decided on validation NLL) |
| Mahalanobis / energy OOD | Heuristic colour/contrast checks only | "This is not an MRI" is a clear win | ADD (embedding-based, thresholds from validation) |
| DICOM upload (pydicom) | Real MRI arrives as DICOM; must never surface patient IDs | Drag-and-drop works | ADD |
| PDF report | fpdf2 is pure Python, tiny | Shareable artefact | ADD |
| Heuristic-only OOD wording | Overclaims | Confusing | CUT (replaced) |
| Segmentation, volumetry, LLM key features | Out of scope; needs masks/GPU | Scope creep | CUT |
