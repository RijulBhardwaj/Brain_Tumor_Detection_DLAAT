"""One-page PDF report (fpdf2, core fonts only). Contains no patient identifiers."""
from __future__ import annotations

import io
from datetime import UTC, datetime

import numpy as np
from fpdf import FPDF
from PIL import Image

from btd.model import CLASSES, LABELS

DISCLAIMER = ("NOT A MEDICAL DEVICE. Educational/research demo only. Not for diagnosis or treatment "
              "decisions. A qualified radiologist must review every scan.")


def _latin(s: str) -> str:
    return s.encode("latin-1", "replace").decode("latin-1")


def build_pdf(source_name: str, image: Image.Image, overlay_img: Image.Image, probs: np.ndarray,
              raw_probs: np.ndarray, warnings: list[str], tta: bool, temperature: float,
              model_info: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(True, 15)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 9, "MRI Tumor Screener - analysis report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_fill_color(255, 225, 225)
    pdf.set_text_color(160, 0, 0)
    pdf.set_font("Helvetica", "B", 10)
    pdf.multi_cell(0, 6, DISCLAIMER, fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)
    pdf.ln(2)
    pdf.cell(0, 6, _latin(f"File: {source_name}   |   Generated: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC"),
             new_x="LMARGIN", new_y="NEXT")
    top = int(np.argmax(probs))
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, _latin(f"Model output: {LABELS[CLASSES[top]]} ({probs[top]:.1%} calibrated probability)"),
             new_x="LMARGIN", new_y="NEXT")
    y = pdf.get_y() + 2
    for k, im in enumerate((image.convert("RGB").resize((224, 224)), overlay_img)):
        buf = io.BytesIO()
        im.save(buf, "PNG")
        buf.seek(0)
        pdf.image(buf, x=10 + k * 95, y=y, w=88)
    pdf.set_y(y + 92)
    pdf.set_font("Helvetica", "I", 9)
    pdf.cell(95, 5, "Input (preprocessed)")
    pdf.cell(0, 5, "Grad-CAM (not a segmentation)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(60, 6, "Class")
    pdf.cell(45, 6, "Calibrated")
    pdf.cell(45, 6, "Uncalibrated", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for i, c in enumerate(CLASSES):
        pdf.cell(60, 5.5, LABELS[c])
        pdf.cell(45, 5.5, f"{probs[i]:.1%}")
        pdf.cell(45, 5.5, f"{raw_probs[i]:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.multi_cell(0, 5, _latin(f"Test-time augmentation: {'on' if tta else 'off'}. "
                                f"Temperature scaling T = {temperature:.2f}. {model_info}"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Reliability warnings", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    for w in warnings or ["None triggered (this does not mean the result is correct)."]:
        pdf.multi_cell(0, 5, _latin("- " + w), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
