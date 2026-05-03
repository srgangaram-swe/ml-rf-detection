#!/usr/bin/env python3
"""Build a UNM-themed PowerPoint deck from the final project assets.

Run from the repo root:
    python3 presentation/build_presentation.py
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "presentation"
OUTPUT_FILE = OUTPUT_DIR / "final_project_presentation_unm.pptx"
OUTLINE_FILE = OUTPUT_DIR / "speaking_outline.md"

FINAL_PROJECT_TEX = ROOT / "final_project.tex"
OVERALL_METRICS_CSV = ROOT / "outputs" / "analysis" / "overall_detector_metrics.csv"
HYPOTHESIS_CSV = ROOT / "outputs" / "analysis" / "hypothesis_checks.csv"
CONDITION_CSV = ROOT / "outputs" / "analysis" / "detector_comparison_by_condition.csv"
ROBUSTNESS_CSV = ROOT / "outputs" / "analysis" / "interference_robustness_by_snr.csv"

ROC_IMG = ROOT / "outputs" / "analysis" / "roc_comparison.png"
HEATMAP_IMG = ROOT / "outputs" / "analysis" / "delta_pd_ml_minus_cfar_heatmap.png"
ROBUSTNESS_IMG = ROOT / "outputs" / "analysis" / "pd_vs_interference_snr_-8.png"
TIME_FREQ_IMG = ROOT / "outputs" / "eda_enhanced" / "time_frequency" / "mid_snr_-4_interf_-10_time_frequency.png"

# UNM official colors from https://brand.unm.edu/brand-style/color-palette/index.html
CHERRY = "BA0C2F"
SILVER = "A7A8AA"
LOBO_GRAY = "63666A"
TURQUOISE = "007A86"
HIGH_NOON = "FFC600"
SANDIA_SUNSET = "ED8B00"
MESA = "D6A461"

CANVAS = "F7F3EF"
CARD = "FFFDFC"
LINE = "D8D1CA"
TEXT = "2D3135"
MUTED = "5F666C"
PALE_CHERRY = "F3DDE2"
PALE_TURQUOISE = "DCEEEF"
PALE_MESA = "F4E8D7"
PALE_GRAY = "ECE8E4"

TITLE_FONT = "Georgia"
BODY_FONT = "Arial"

SLIDE_W = 13.333
SLIDE_H = 7.5


def rgb(hex_value: str) -> RGBColor:
    return RGBColor.from_string(hex_value)


def inches(value: float):
    return Inches(value)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def parse_newcommand(text: str, name: str) -> str:
    match = re.search(r"\\newcommand\{\\%s\}\{([^}]*)\}" % re.escape(name), text)
    if not match:
        raise ValueError(f"Missing macro {name}")
    return match.group(1)


def parse_title(text: str) -> str:
    match = re.search(r"\\title\{(.+?)\}", text, re.DOTALL)
    if not match:
        raise ValueError("Missing title")
    return match.group(1).replace("\\\\", ": ").replace("\n", " ").strip()


def parse_authors(text: str) -> list[str]:
    match = re.search(r"\\author\{(.+?)\}", text, re.DOTALL)
    if not match:
        raise ValueError("Missing author block")
    raw = match.group(1)
    return [piece.strip() for piece in raw.split(r"\and")]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def add_textbox(slide, x, y, w, h):
    shape = slide.shapes.add_textbox(inches(x), inches(y), inches(w), inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return shape, tf


def style_paragraph(paragraph, font_name=BODY_FONT, font_size=18, color=TEXT, bold=False, italic=False, align=PP_ALIGN.LEFT):
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    paragraph.space_before = Pt(0)
    for run in paragraph.runs:
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = rgb(color)


def add_text(slide, x, y, w, h, text, *, font_name=BODY_FONT, font_size=18, color=TEXT, bold=False, italic=False, align=PP_ALIGN.LEFT):
    shape, tf = add_textbox(slide, x, y, w, h)
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    style_paragraph(p, font_name=font_name, font_size=font_size, color=color, bold=bold, italic=italic, align=align)
    return shape


def add_list(slide, x, y, w, h, items: list[str], *, font_size=18, color=TEXT, line_gap=8):
    shape, tf = add_textbox(slide, x, y, w, h)
    tf.clear()
    for idx, item in enumerate(items):
        paragraph = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        paragraph.text = f"- {item}"
        paragraph.space_after = Pt(line_gap)
        style_paragraph(paragraph, font_name=BODY_FONT, font_size=font_size, color=color)
    return shape


def add_rect(slide, x, y, w, h, fill_hex, line_hex=None, radius=False, line_width=1.0):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, inches(x), inches(y), inches(w), inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill_hex)
    shape.line.color.rgb = rgb(line_hex or fill_hex)
    shape.line.width = Pt(line_width)
    return shape


def add_card(slide, x, y, w, h, title, body_lines, accent_hex, body_font_size=16):
    add_rect(slide, x, y, w, h, CARD, LINE, radius=True, line_width=1.0)
    add_rect(slide, x, y, w, 0.12, accent_hex, accent_hex, radius=False, line_width=0)
    add_text(slide, x + 0.18, y + 0.2, w - 0.36, 0.45, title, font_name=TITLE_FONT, font_size=19, color=TEXT, bold=True)
    add_list(slide, x + 0.18, y + 0.78, w - 0.36, h - 0.96, body_lines, font_size=body_font_size, color=MUTED, line_gap=4)


def add_metric_card(slide, x, y, w, h, label, value, accent_hex, fill_hex=CARD, value_color=TEXT, value_font_size=26):
    add_rect(slide, x, y, w, h, fill_hex, LINE, radius=True, line_width=1.0)
    add_rect(slide, x, y, 0.11, h, accent_hex, accent_hex, radius=False, line_width=0)
    add_text(slide, x + 0.22, y + 0.18, w - 0.34, 0.3, label.upper(), font_name=BODY_FONT, font_size=11, color=MUTED, bold=True)
    add_text(slide, x + 0.22, y + 0.48, w - 0.34, 0.52, value, font_name=TITLE_FONT, font_size=value_font_size, color=value_color, bold=True)


def add_panel_title(slide, x, y, w, title, subtitle=None):
    add_text(slide, x, y, w, 0.3, title, font_name=TITLE_FONT, font_size=18, color=TEXT, bold=True)
    if subtitle:
        add_text(slide, x, y + 0.28, w, 0.24, subtitle, font_name=BODY_FONT, font_size=10, color=MUTED)


def add_image_panel(slide, x, y, w, h, image_path: Path, caption: str):
    add_rect(slide, x, y, w, h, CARD, LINE, radius=True, line_width=1.0)
    image_left = x + 0.15
    image_top = y + 0.15
    image_w = w - 0.3
    image_h = h - 0.55
    with Image.open(image_path) as img:
        aspect = img.width / img.height
    box_aspect = image_w / image_h
    if aspect > box_aspect:
        final_w = image_w
        final_h = image_w / aspect
        final_x = image_left
        final_y = image_top + (image_h - final_h) / 2
    else:
        final_h = image_h
        final_w = image_h * aspect
        final_y = image_top
        final_x = image_left + (image_w - final_w) / 2
    slide.shapes.add_picture(str(image_path), inches(final_x), inches(final_y), inches(final_w), inches(final_h))
    add_text(slide, x + 0.15, y + h - 0.3, w - 0.3, 0.18, caption, font_name=BODY_FONT, font_size=9, color=MUTED)


# FIX: title_font_size parameter added (was hardcoded at 26, which overflows on long titles)
# FIX: page number box widened from 0.5 to 0.7 to prevent "10/12" wrapping
def add_header(slide, section: str, title: str, subtitle: str, slide_idx: int, total_slides: int, title_font_size: int = 22):
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, CANVAS, CANVAS, radius=False, line_width=0)
    add_rect(slide, 0, 0, SLIDE_W, 0.12, CHERRY, CHERRY, radius=False, line_width=0)
    circle = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, inches(11.95), inches(-0.45), inches(1.85), inches(1.85))
    circle.fill.solid()
    circle.fill.fore_color.rgb = rgb(PALE_GRAY)
    circle.line.color.rgb = rgb(PALE_GRAY)
    add_text(slide, 0.68, 0.33, 3.0, 0.22, section.upper(), font_name=BODY_FONT, font_size=11, color=CHERRY, bold=True)
    add_text(slide, 0.68, 0.53, 9.8, 0.44, title, font_name=TITLE_FONT, font_size=title_font_size, color=TEXT, bold=True)
    if subtitle:
        add_text(slide, 0.68, 0.97, 10.7, 0.22, subtitle, font_name=BODY_FONT, font_size=12, color=MUTED)
    add_rect(slide, 0.68, 1.22, 0.95, 0.04, TURQUOISE, TURQUOISE, radius=False, line_width=0)
    add_rect(slide, 0.68, 1.33, 12.0, 0.01, LINE, LINE, radius=False, line_width=0)
    add_text(slide, 12.15, 7.0, 0.7, 0.2, f"{slide_idx}/{total_slides}", font_name=BODY_FONT, font_size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def build_title_slide(prs: Presentation, ctx: dict):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, CANVAS, CANVAS, radius=False, line_width=0)
    add_rect(slide, 0, 0, 4.55, SLIDE_H, CHERRY, CHERRY, radius=False, line_width=0)
    chevron = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, inches(4.05), inches(0), inches(1.25), inches(SLIDE_H))
    chevron.fill.solid()
    chevron.fill.fore_color.rgb = rgb(CHERRY)
    chevron.line.color.rgb = rgb(CHERRY)
    silver_circle = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, inches(10.85), inches(-0.55), inches(2.3), inches(2.3))
    silver_circle.fill.solid()
    silver_circle.fill.fore_color.rgb = rgb(PALE_GRAY)
    silver_circle.line.color.rgb = rgb(PALE_GRAY)
    accent_circle = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, inches(10.25), inches(5.85), inches(0.6), inches(0.6))
    accent_circle.fill.solid()
    accent_circle.fill.fore_color.rgb = rgb(TURQUOISE)
    accent_circle.line.color.rgb = rgb(TURQUOISE)
    add_rect(slide, 5.06, 0.98, 0.92, 0.04, TURQUOISE, TURQUOISE, radius=False, line_width=0)
    add_text(slide, 0.55, 0.7, 3.3, 0.25, "FINAL PROJECT PRESENTATION", font_name=BODY_FONT, font_size=12, color="FFF8F6", bold=True)
    add_text(slide, 0.55, 1.25, 3.3, 2.1, "Detection Robustness Under Low SNR and Interference", font_name=TITLE_FONT, font_size=28, color="FFFDFC", bold=True)
    add_text(slide, 0.55, 3.45, 3.35, 0.7, "CA-CFAR versus Random Forest on a Synthetic RF Benchmark", font_name=BODY_FONT, font_size=16, color="F6EDEE")
    add_text(slide, 0.55, 5.55, 3.35, 0.6, " | ".join(ctx["authors"]), font_name=BODY_FONT, font_size=14, color="F6EDEE")
    add_text(slide, 0.55, 6.1, 3.35, 0.3, "University of New Mexico final research presentation", font_name=BODY_FONT, font_size=11, color="F6EDEE")
    add_text(slide, 5.05, 0.68, 4.3, 0.28, "Research focus", font_name=BODY_FONT, font_size=13, color=CHERRY, bold=True)
    add_text(
        slide,
        5.05,
        1.08,
        7.35,
        0.9,
        "Where does a learned detector genuinely beat CA-CFAR as SNR drops and structured interference grows?",
        font_name=TITLE_FONT,
        font_size=24,
        color=TEXT,
        bold=True,
    )
    add_metric_card(slide, 5.05, 2.25, 2.15, 1.02, "Operating conditions", "45", CHERRY)
    add_metric_card(slide, 7.45, 2.25, 2.15, 1.02, "Monte Carlo trials", "90k", TURQUOISE)
    add_metric_card(slide, 9.85, 2.25, 2.3, 1.02, "Labeled cells", "18.0M", MESA)
    add_card(
        slide,
        5.05,
        3.7,
        3.25,
        2.2,
        "Strongest finding",
        [
            f"Random Forest AUC = {ctx['ml_auc']:.4f} versus {ctx['cfar_auc']:.4f} for CA-CFAR.",
            "Low-SNR gains are real in many conditions, especially around -12 dB and -8 dB.",
        ],
        TURQUOISE,
        body_font_size=15,
    )
    add_card(
        slide,
        8.55,
        3.7,
        3.6,
        2.2,
        "Interpretation caveat",
        [
            f"RF empirical Pfa is {ctx['pfa_ratio']:.2f}x CA-CFAR, so fixed-threshold Pd gains must be qualified.",
            "We trust AUC and condition-wise patterns more than a single thresholded headline number.",
        ],
        CHERRY,
        body_font_size=15,
    )
    return slide


def build_motivation_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Motivation", "Why compare these detectors in the first place?", "The hard case is weak targets plus structured interference, not the easy clean snapshot.", idx, total)
    add_rect(slide, 0.78, 1.68, 4.15, 4.8, CHERRY, CHERRY, radius=True, line_width=0)
    # FIX: quote font reduced from 23pt to 17pt to fit within the red container
    add_text(
        slide,
        1.06,
        2.05,
        3.55,
        2.6,
        "In practical RF detection, the question is not simply who wins overall. The question is where each detector fails when target energy is weak and the background is no longer well behaved.",
        font_name=TITLE_FONT,
        font_size=17,
        color="FFFDFC",
        bold=True,
    )
    # FIX: description font reduced from 16pt to 13pt, repositioned lower
    add_text(slide, 1.06, 4.8, 3.4, 0.95, "This project was designed to isolate those failure modes under a controlled synthetic benchmark.", font_name=BODY_FONT, font_size=13, color="FFF4F2")
    add_card(slide, 5.25, 1.82, 3.4, 1.5, "Low SNR", ["Weak targets are easy to miss even when the detector sees the correct local neighborhood."], TURQUOISE, body_font_size=15)
    add_card(slide, 8.85, 1.82, 3.55, 1.5, "Structured interference", ["Tone-like interference can bias local CFAR statistics and suppress detections."], MESA, body_font_size=15)
    add_card(slide, 5.25, 3.6, 3.4, 1.5, "Why Random Forest?", ["A learned detector can combine multiple local statistics instead of relying on one threshold ratio."], CHERRY, body_font_size=15)
    add_card(slide, 8.85, 3.6, 3.55, 1.5, "Why not trust one score?", ["A single aggregate metric can hide the exact conditions where one detector breaks."], TURQUOISE, body_font_size=15)
    add_card(slide, 5.25, 5.38, 7.15, 1.1, "Presentation target", ["Show motivation, experiment design, data analysis, results, and a careful conclusion that separates strong claims from qualified ones."], MESA, body_font_size=15)
    return slide


def build_question_slide(prs: Presentation, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Question", "Research question and hypotheses", "We framed the project around regime-dependent behavior, not just a leaderboard.", idx, total)
    add_rect(slide, 0.82, 1.72, 4.3, 4.95, PALE_CHERRY, PALE_CHERRY, radius=True, line_width=0)
    add_text(slide, 1.12, 2.0, 3.7, 0.25, "Research question", font_name=BODY_FONT, font_size=13, color=CHERRY, bold=True)
    # FIX: research question font reduced from 24pt to 19pt to fit within the pink container
    add_text(
        slide,
        1.12,
        2.32,
        3.72,
        2.55,
        "How does probability of detection degrade for CA-CFAR versus Random Forest as SNR decreases and interference power increases under AWGN?",
        font_name=TITLE_FONT,
        font_size=19,
        color=TEXT,
        bold=True,
    )
    add_metric_card(slide, 1.12, 5.45, 1.8, 0.92, "Primary metric", "Pd", CHERRY, fill_hex=CARD)
    add_metric_card(slide, 3.04, 5.45, 1.8, 0.92, "Target Pfa", "1e-3", TURQUOISE, fill_hex=CARD)
    add_card(slide, 5.45, 1.78, 6.95, 1.42, "H1: low-SNR advantage", ["At target Pfa = 1e-3, Random Forest should achieve higher Pd in the low-to-moderate SNR regime."], TURQUOISE, body_font_size=16)
    add_card(slide, 5.45, 3.42, 6.95, 1.42, "H2: interference robustness", ["For fixed SNR, Random Forest should lose less Pd than CA-CFAR as interference power increases."], MESA, body_font_size=16)
    add_card(slide, 5.45, 5.06, 6.95, 1.42, "H3: global separability", ["Random Forest should produce the larger ROC AUC over the full operating range."], CHERRY, body_font_size=16)
    return slide


def build_benchmark_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Methods", "Synthetic benchmark design", "The experiment was built to control noise, target strength, and interference while keeping the comparison reproducible.", idx, total)
    add_metric_card(slide, 0.8, 1.72, 2.1, 1.02, "SNR x interference", "9 x 5", CHERRY)
    add_metric_card(slide, 3.1, 1.72, 2.25, 1.02, "Trials per condition", "2,000", TURQUOISE)
    add_metric_card(slide, 5.55, 1.72, 2.1, 1.02, "Cells per trial", "256", MESA)
    add_metric_card(slide, 7.85, 1.72, 2.1, 1.02, "Valid CUTs", "200", CHERRY)
    add_metric_card(slide, 10.15, 1.72, 2.45, 1.02, "Train / val / test", "70/15/15", TURQUOISE)
    add_card(
        slide,
        0.8,
        3.05,
        4.15,
        3.2,
        "Signal model",
        [
            "Each range cell follows x_k = n_k + t_k + i_k.",
            "Noise is AWGN; targets are Gaussian-envelope returns with random phase.",
            "Interference is primarily a complex tone ripple, with burst mode supported as an optional extension.",
        ],
        CHERRY,
    )
    add_card(
        slide,
        5.2,
        3.05,
        3.5,
        3.2,
        "Features and detectors",
        [
            "CA-CFAR baseline uses the CUT-to-training mean ratio.",
            "Random Forest uses engineered CFAR-style statistics plus condition metadata.",
            "Both detectors are calibrated on training noise-only samples.",
        ],
        TURQUOISE,
    )
    add_card(
        slide,
        8.95,
        3.05,
        3.65,
        3.2,
        "Reproducibility guardrails",
        [
            "Trial IDs and seeds are persisted for leakage-safe grouped splitting.",
            "All cells from a trial stay in the same split.",
            "Outputs are regenerated through a single deterministic pipeline.",
        ],
        MESA,
    )
    return slide


def build_pipeline_slide(prs: Presentation, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # FIX: title_font_size=21 to prevent "evidence" wrapping to second line
    add_header(slide, "Pipeline", "How the analysis flows from simulation to evidence", "The goal was an end-to-end workflow that can be rerun locally, on HPC, or in analysis-only mode.", idx, total, title_font_size=21)

    steps = [
        ("Simulate", "AWGN + target\n+ interference"),
        ("Extract", "CFAR-style features\nper valid CUT"),
        ("Split", "Group by trial ID\nwithin each condition"),
        ("Score", "CA-CFAR and\nRandom Forest"),
        ("Calibrate", "Target Pfa = 1e-3\non training noise"),
        ("Analyze", "ROC, heatmaps,\nslices, TF analysis"),
    ]
    x = 0.8
    # FIX: reduced widths and gaps so all 6 steps fit within the 13.333" slide width
    # Old total extent was ~14.45" (clipped "Analyze"); new total is ~12.5"
    widths = [1.55, 1.65, 1.75, 1.5, 1.75, 1.75]
    gap = 0.35
    colors = [CHERRY, TURQUOISE, MESA, CHERRY, TURQUOISE, MESA]
    for i, ((title, subtitle), width, accent) in enumerate(zip(steps, widths, colors)):
        add_rect(slide, x, 2.25, width, 1.35, CARD, LINE, radius=True, line_width=1.0)
        add_rect(slide, x, 2.25, width, 0.12, accent, accent, radius=False, line_width=0)
        add_text(slide, x + 0.12, 2.52, width - 0.24, 0.28, title, font_name=TITLE_FONT, font_size=18, color=TEXT, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.12, 2.9, width - 0.24, 0.45, subtitle, font_name=BODY_FONT, font_size=11, color=MUTED, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            arrow = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.CHEVRON, inches(x + width + 0.05), inches(2.58), inches(0.26), inches(0.72))
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = rgb(PALE_GRAY)
            arrow.line.color.rgb = rgb(PALE_GRAY)
        x += width + gap

    add_card(
        slide,
        1.0,
        4.45,
        3.75,
        1.55,
        "Why the split matters",
        [
            "Grouped splitting avoids leaking neighboring cells from the same simulated trial across train and test.",
            "That makes the comparison stricter and more believable.",
        ],
        CHERRY,
        body_font_size=15,
    )
    add_card(
        slide,
        4.98,
        4.45,
        3.75,
        1.55,
        "What the analysis produces",
        [
            "Global ROC and AUC for H3.",
            "Condition-wise Delta Pd for the main research question.",
            "Interference and SNR slices for H1 and H2.",
        ],
        TURQUOISE,
        body_font_size=15,
    )
    add_card(
        slide,
        8.96,
        4.45,
        3.35,
        1.55,
        "Interpretation layer",
        [
            "Spectrograms, FFTs, and wavelet scalograms tie detector behavior back to signal structure.",
        ],
        MESA,
        body_font_size=15,
    )
    return slide


def build_time_frequency_slide(prs: Presentation, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Signal view", "Time-frequency diagnostics explain why the detectors diverge", "Representative easy, mid, and hard trials were cached so interpretation can be reproduced without rerunning the full simulation.", idx, total)
    add_image_panel(slide, 0.82, 1.62, 7.3, 5.35, TIME_FREQ_IMG, "Representative mid-difficulty condition: SNR = -4 dB, interference = -10 dB.")
    add_card(
        slide,
        8.45,
        1.8,
        4.05,
        1.42,
        "What this panel shows",
        [
            "A single example combines power trace, FFT magnitude, spectrogram, and wavelet scalogram.",
        ],
        CHERRY,
        body_font_size=15,
    )
    add_card(
        slide,
        8.45,
        3.42,
        4.05,
        1.42,
        "Why CA-CFAR can struggle",
        [
            "Tone interference lifts the local background estimate, which can bury weak targets under the threshold.",
        ],
        TURQUOISE,
        body_font_size=15,
    )
    add_card(
        slide,
        8.45,
        5.04,
        4.05,
        1.42,
        "Why this matters",
        [
            "The plot gives a physical interpretation for why low-SNR gains appear in some regimes but not everywhere.",
        ],
        MESA,
        body_font_size=15,
    )
    return slide


def build_global_results_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Results", "Global score-level separation favors Random Forest", "AUC is the cleanest headline result because it is less sensitive to the fixed-threshold Pfa mismatch.", idx, total)
    add_image_panel(slide, 0.82, 1.62, 6.65, 4.8, ROC_IMG, "Held-out ROC comparison across the full test set.")
    add_metric_card(slide, 7.8, 1.82, 2.15, 1.0, "CA-CFAR Pd", f"{ctx['cfar_pd']:.4f}", CHERRY)
    add_metric_card(slide, 10.12, 1.82, 2.15, 1.0, "CA-CFAR AUC", f"{ctx['cfar_auc']:.4f}", CHERRY)
    add_metric_card(slide, 7.8, 3.0, 2.15, 1.0, "RF Pd", f"{ctx['ml_pd']:.4f}", TURQUOISE)
    add_metric_card(slide, 10.12, 3.0, 2.15, 1.0, "RF AUC", f"{ctx['ml_auc']:.4f}", TURQUOISE)
    add_card(
        slide,
        7.78,
        4.3,
        4.5,
        1.2,
        "Immediate takeaway",
        [
            f"Global AUC advantage = {ctx['ml_auc'] - ctx['cfar_auc']:+.4f}.",
            "This supports H3 and suggests the RF scores separate signal from noise more effectively overall.",
        ],
        MESA,
        body_font_size=15,
    )
    add_rect(slide, 7.78, 5.72, 4.5, 1.0, PALE_CHERRY, PALE_CHERRY, radius=True, line_width=0)
    add_text(slide, 8.0, 5.92, 4.0, 0.18, "Important caveat", font_name=BODY_FONT, font_size=12, color=CHERRY, bold=True)
    add_text(
        slide,
        8.0,
        6.15,
        4.0,
        0.4,
        f"RF empirical Pfa = {ctx['ml_pfa']:.6f}, about {ctx['pfa_ratio']:.2f}x CA-CFAR ({ctx['cfar_pfa']:.6f}).",
        font_name=BODY_FONT,
        font_size=14,
        color=TEXT,
    )
    return slide


def build_condition_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Results", "Where does Random Forest actually gain?", "The heatmap answers the main research question by locating detector advantage over the full SNR-interference grid.", idx, total)
    add_image_panel(slide, 0.82, 1.62, 7.45, 5.15, HEATMAP_IMG, "Delta Pd = Pd(Random Forest) - Pd(CA-CFAR) by operating condition.")
    add_metric_card(slide, 8.55, 1.9, 3.0, 1.0, "Mean low-SNR Delta Pd", f"{ctx['low_snr_delta_pd']:+.4f}", TURQUOISE)
    add_metric_card(slide, 8.55, 3.08, 3.0, 1.0, "Low-SNR wins", f"{ctx['low_snr_positive_share'] * 100:.0f}%", CHERRY)
    add_card(
        slide,
        8.55,
        4.32,
        3.72,
        2.2,
        "Pattern in the grid",
        [
            f"Largest observed gain: Delta Pd = {ctx['best_delta_pd']:+.4f} at SNR {ctx['best_delta_snr']:.0f} dB and interference {ctx['best_delta_interference']:.0f} dB.",
            "Most positive cells cluster in the stressed low-SNR regime rather than in the easy high-SNR corner.",
            "H1 is supported.",
        ],
        MESA,
        body_font_size=15,
    )
    return slide


def build_robustness_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # FIX: title_font_size=19 to prevent "uniformly better" wrapping
    add_header(slide, "Results", "Interference robustness is mixed rather than uniformly better", "The RF advantage does not increase monotonically as interference grows.", idx, total, title_font_size=19)
    add_image_panel(slide, 0.82, 1.62, 6.85, 5.1, ROBUSTNESS_IMG, "Example slice at SNR = -8 dB: both detectors lose Pd as interference increases.")
    add_card(
        slide,
        8.0,
        1.84,
        4.15,
        1.52,
        "Robustness summary",
        [
            f"Mean robustness advantage = {ctx['robustness_advantage']:+.4f}.",
            "Positive values would support H2 because they mean the learned detector loses less Pd.",
        ],
        CHERRY,
        body_font_size=13,
    )
    add_rect(slide, 8.0, 3.58, 4.15, 0.92, CARD, LINE, radius=True, line_width=1.0)
    add_text(slide, 8.2, 3.8, 3.75, 0.45, "D_m(s) = Pd(s, high interference) - Pd(s, low interference)", font_name=BODY_FONT, font_size=16, color=TEXT, align=PP_ALIGN.CENTER)

    label_x = 8.0
    label_y = 4.72
    for offset, item in enumerate(ctx["robustness_labels"]):
        snr, value = item
        if value > 0.005:
            fill = PALE_TURQUOISE
            accent = TURQUOISE
        elif value < -0.005:
            fill = PALE_CHERRY
            accent = CHERRY
        else:
            fill = PALE_GRAY
            accent = SILVER
        # FIX: value_font_size=12 to fit within narrow stat boxes (was 26, overflowed)
        # FIX: card width increased from 1.22 to 1.28, height from 0.72 to 0.68
        add_metric_card(slide, label_x + (offset % 3) * 1.42, label_y + (offset // 3) * 0.82, 1.28, 0.68, f"SNR {snr:+.0f}", f"{value:+.03f}", accent, fill_hex=fill, value_color=TEXT, value_font_size=12)
    add_text(slide, 8.0, 6.5, 4.1, 0.22, "Net call: H2 is not supported on average in this run.", font_name=BODY_FONT, font_size=12, color=MUTED, bold=True)
    return slide


def build_limitations_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # FIX: title_font_size=20 to prevent "must qualify" wrapping
    add_header(slide, "Interpretation", "What we can claim confidently, and what we must qualify", "This slide is where the paper critique becomes part of the scientific story.", idx, total, title_font_size=20)
    add_rect(slide, 0.82, 1.74, 5.7, 4.95, PALE_TURQUOISE, PALE_TURQUOISE, radius=True, line_width=0)
    add_text(slide, 1.12, 2.02, 2.6, 0.25, "What strengthens the result", font_name=BODY_FONT, font_size=13, color=TURQUOISE, bold=True)
    add_list(
        slide,
        1.12,
        2.38,
        5.0,
        3.05,
        [
            f"AUC improves by {ctx['ml_auc'] - ctx['cfar_auc']:+.4f} globally and by {ctx['condition_auc_advantage']:+.4f} on average across conditions.",
            "Grouped train/validation/test splits prevent trial-level leakage.",
            "Condition-wise heatmaps show where gains happen instead of hiding them inside one aggregate number.",
            "Time-frequency plots connect detector behavior back to visible signal structure.",
        ],
        font_size=17,
        color=TEXT,
        line_gap=7,
    )
    add_card(
        slide,
        6.85,
        1.82,
        5.6,
        1.4,
        "1. Pfa mismatch",
        [
            f"RF empirical Pfa is {ctx['pfa_ratio']:.2f}x CA-CFAR, so some fixed-threshold Pd gain is purchased with more false alarms.",
        ],
        CHERRY,
        body_font_size=15,
    )
    add_card(
        slide,
        6.85,
        3.5,
        5.6,
        1.4,
        "2. Condition metadata",
        [
            "RF sees SNR and interference power in the feature vector, which is useful in this benchmark but optimistic for deployment.",
        ],
        MESA,
        body_font_size=15,
    )
    add_card(
        slide,
        6.85,
        5.18,
        5.6,
        1.4,
        "3. No confidence intervals yet",
        [
            "Results are point estimates from one run; the next step is trial-level bootstrap CIs and repeated-seed confirmation.",
        ],
        TURQUOISE,
        body_font_size=15,
    )
    return slide


def build_conclusion_slide(prs: Presentation, ctx: dict, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(slide, "Conclusion", "Final answer to the research question", "Random Forest is stronger overall, especially at low SNR, but not uniformly more interference-robust.", idx, total)
    # FIX: value_font_size=16 to prevent "SUPPORTED" wrapping to "SUPPO/RTED" (was 26)
    add_metric_card(slide, 0.82, 1.76, 2.2, 1.0, "H1", "SUPPORTED", TURQUOISE, fill_hex=PALE_TURQUOISE, value_font_size=16)
    add_metric_card(slide, 3.22, 1.76, 2.2, 1.0, "H2", "MIXED", MESA, fill_hex=PALE_MESA, value_font_size=16)
    add_metric_card(slide, 5.62, 1.76, 2.2, 1.0, "H3", "SUPPORTED", CHERRY, fill_hex=PALE_CHERRY, value_font_size=16)
    add_rect(slide, 0.82, 3.08, 6.65, 2.7, CHERRY, CHERRY, radius=True, line_width=0)
    # FIX: conclusion text reduced from 24pt to 17pt to stay inside the red container
    add_text(
        slide,
        1.12,
        3.42,
        6.05,
        1.7,
        "Best current conclusion: Random Forest improves score-level separation and often wins in low-SNR regimes, but its fixed-threshold Pd advantage must be interpreted alongside a higher empirical false-alarm rate.",
        font_name=TITLE_FONT,
        font_size=17,
        color="FFFDFC",
        bold=True,
    )
    add_card(
        slide,
        7.8,
        1.76,
        4.55,
        1.72,
        "Immediate next steps",
        [
            "Sweep the RF threshold to match held-out Pfa exactly.",
            "Ablate SNR and interference metadata features.",
            "Add bootstrap CIs and repeated-seed runs.",
        ],
        TURQUOISE,
        body_font_size=15,
    )
    add_card(
        slide,
        7.8,
        3.78,
        4.55,
        1.72,
        "Project-ready framing",
        [
            "The pipeline now supports full reruns, analysis-only reruns, Docker packaging, and HPC execution.",
            "That makes follow-up experiments straightforward to add before a resubmission.",
        ],
        MESA,
        body_font_size=15,
    )
    # FIX: summary font reduced from 14pt to 12pt, height increased to prevent wrapping
    add_text(slide, 0.86, 6.1, 11.2, 0.4, f"One-line summary: RF wins on AUC (+{ctx['ml_auc'] - ctx['cfar_auc']:.4f}) and on many low-SNR cells, but H2 remains mixed and the Pfa caveat matters.", font_name=BODY_FONT, font_size=12, color=MUTED, bold=True)
    return slide


def build_qa_slide(prs: Presentation, idx: int, total: int):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_rect(slide, 0, 0, SLIDE_W, SLIDE_H, CANVAS, CANVAS, radius=False, line_width=0)
    add_rect(slide, 0, 0, SLIDE_W, 0.12, CHERRY, CHERRY, radius=False, line_width=0)
    add_rect(slide, 0, 0, 4.1, SLIDE_H, CHERRY, CHERRY, radius=False, line_width=0)
    add_text(slide, 0.62, 1.15, 2.8, 0.3, "THANK YOU", font_name=BODY_FONT, font_size=12, color="FFF4F2", bold=True)
    add_text(slide, 0.62, 1.62, 2.9, 1.15, "Questions?", font_name=TITLE_FONT, font_size=31, color="FFFDFC", bold=True)
    add_text(slide, 0.62, 3.0, 2.95, 1.0, "We are happy to discuss the benchmark design, the critique-driven limitations, or the HPC follow-up plan.", font_name=BODY_FONT, font_size=16, color="FFF4F2")
    add_image_panel(slide, 4.55, 1.05, 2.55, 2.2, ROC_IMG, "ROC")
    add_image_panel(slide, 7.35, 1.05, 2.55, 2.2, HEATMAP_IMG, "Delta Pd")
    add_image_panel(slide, 10.15, 1.05, 2.55, 2.2, TIME_FREQ_IMG, "Signal view")
    add_card(
        slide,
        4.7,
        3.78,
        7.55,
        2.1,
        "If there is time, likely discussion points",
        [
            "Why AUC is the most trustworthy global comparison in the current paper.",
            "How much the RF advantage could shrink after exact Pfa matching.",
            "What changes first when the workflow is rerun on HPC.",
        ],
        TURQUOISE,
        body_font_size=16,
    )
    # FIX: page number box widened (consistent with add_header fix)
    add_text(slide, 12.15, 7.0, 0.7, 0.2, f"{idx}/{total}", font_name=BODY_FONT, font_size=10, color=MUTED, align=PP_ALIGN.RIGHT)
    return slide


def write_outline():
    outline = """# Suggested Speaking Outline

## 2-presenter split
- Presenter 1: Slides 1-6. Cover motivation, research question, benchmark design, pipeline, and time-frequency intuition. Target 7 minutes.
- Presenter 2: Slides 7-11. Cover global results, condition-wise results, robustness, limitations, and conclusion. Target 7 minutes.
- Both presenters: Slide 12 and Q&A. Keep 1 minute buffer before questions.

## 3-presenter split
- Presenter 1: Slides 1-4. Motivation, question, hypotheses, and benchmark design. Target 4.5 to 5 minutes.
- Presenter 2: Slides 5-7. Pipeline, signal intuition, and global results. Target 4.5 to 5 minutes.
- Presenter 3: Slides 8-11. Condition-wise results, robustness, limitations, and conclusion. Target 4.5 to 5 minutes.
- All available presenters: Slide 12 and Q&A.

## Timing guide
- Slides 1-2: 2.0 minutes
- Slides 3-5: 4.0 minutes
- Slides 6-8: 4.0 minutes
- Slides 9-11: 4.0 minutes
- Slide 12 and transitions: 1.0 minute

## Conversion note
- The deck is saved as a PowerPoint file at `presentation/final_project_presentation_unm.pptx`.
- Google Slides can import the `.pptx` directly.
"""
    OUTLINE_FILE.write_text(outline, encoding="utf-8")


def load_context() -> dict:
    text = read_text(FINAL_PROJECT_TEX)
    metrics = {
        "title": parse_title(text),
        "authors": parse_authors(text),
        "cfar_pd": float(parse_newcommand(text, "OverallCFARPd")),
        "cfar_pfa": float(parse_newcommand(text, "OverallCFARPfa")),
        "cfar_auc": float(parse_newcommand(text, "OverallCFARAUC")),
        "ml_pd": float(parse_newcommand(text, "OverallMLPd")),
        "ml_pfa": float(parse_newcommand(text, "OverallMLPfa")),
        "ml_auc": float(parse_newcommand(text, "OverallMLAUC")),
        "low_snr_delta_pd": float(parse_newcommand(text, "LowSNRDeltaPd")),
        "low_snr_positive_share": float(parse_newcommand(text, "LowSNRPositiveShare")),
        "robustness_advantage": float(parse_newcommand(text, "RobustnessAdvantage")),
        "condition_auc_advantage": float(parse_newcommand(text, "ConditionAUCAdvantage")),
    }
    metrics["pfa_ratio"] = metrics["ml_pfa"] / metrics["cfar_pfa"]

    condition_rows = read_csv_rows(CONDITION_CSV)
    best_delta_row = max(condition_rows, key=lambda row: float(row["delta_pd_ml_minus_cfar"]))
    metrics["best_delta_pd"] = float(best_delta_row["delta_pd_ml_minus_cfar"])
    metrics["best_delta_snr"] = float(best_delta_row["snr_db"])
    metrics["best_delta_interference"] = float(best_delta_row["interference_db"])

    robustness_rows = read_csv_rows(ROBUSTNESS_CSV)
    labels = []
    for row in robustness_rows:
        snr = float(row["snr_db"])
        value = float(row["robustness_advantage_ml_minus_cfar"])
        if snr in {-16.0, -12.0, -8.0, -4.0, 0.0, 4.0}:
            labels.append((snr, value))
    metrics["robustness_labels"] = labels

    return metrics


def build_deck(ctx: dict):
    prs = Presentation()
    prs.slide_width = inches(SLIDE_W)
    prs.slide_height = inches(SLIDE_H)

    total_slides = 12
    build_title_slide(prs, ctx)
    build_motivation_slide(prs, ctx, 2, total_slides)
    build_question_slide(prs, 3, total_slides)
    build_benchmark_slide(prs, ctx, 4, total_slides)
    build_pipeline_slide(prs, 5, total_slides)
    build_time_frequency_slide(prs, 6, total_slides)
    build_global_results_slide(prs, ctx, 7, total_slides)
    build_condition_slide(prs, ctx, 8, total_slides)
    build_robustness_slide(prs, ctx, 9, total_slides)
    build_limitations_slide(prs, ctx, 10, total_slides)
    build_conclusion_slide(prs, ctx, 11, total_slides)
    build_qa_slide(prs, 12, total_slides)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT_FILE)
    write_outline()


def main():
    required = [
        FINAL_PROJECT_TEX,
        ROC_IMG,
        HEATMAP_IMG,
        ROBUSTNESS_IMG,
        TIME_FREQ_IMG,
        CONDITION_CSV,
        ROBUSTNESS_CSV,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        missing_str = "\n".join(str(path) for path in missing)
        raise SystemExit(f"Missing required inputs:\n{missing_str}")

    ctx = load_context()
    build_deck(ctx)
    print(f"Wrote {OUTPUT_FILE}")
    print(f"Wrote {OUTLINE_FILE}")


if __name__ == "__main__":
    main()