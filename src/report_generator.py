"""Executive and governance report generator for CredSight AI with CSV and PDF exports."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.data_loader import load_saved_metadata
from src.train import load_model_metrics


def generate_markdown_report() -> str:
    """Generate comprehensive executive Markdown report."""
    meta = load_saved_metadata() or {}
    artifacts = load_model_metrics() or {}

    champ = artifacts.get("champion_model", "N/A")
    comparison = artifacts.get("comparison_table", [])
    records = meta.get("total_records", "30,000")
    rate = meta.get("default_rate_pct", "22.12")

    md = f"""# CredSight AI — Credit Scoring & Risk Analysis Report
*Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*

---

## 1. Executive Summary & Dataset Overview
- **Dataset:** UCI Default of Credit Card Clients (ID: 350)
- **Source:** {meta.get("source", "UCI Machine Learning Repository")}
- **Total Validated Records:** {records:,}
- **Observed Default Rate:** {rate}% (Class imbalance: ~3.5 Non-Defaults to 1 Default)
- **Target Variable:** `default payment next month` (1 = Default, 0 = Non-Default)
- **Champion Classifier:** **{champ}**
- **Decision Threshold:** {artifacts.get("default_threshold", 0.50)}

---

## 2. Model Benchmark & Evaluation Summary
All models evaluated on identical stratified 20% test split (6,000 records).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for row in comparison:
        md += f"| {row['Model']} | {row['Accuracy']:.3f} | {row['Precision']:.3f} | {row['Recall']:.3f} | {row['F1-Score']:.3f} | {row['ROC-AUC']:.3f} | {row['PR-AUC']:.3f} |\n"

    md += """
---

## 3. Important Risk Contributing Features
Top predictive drivers determined by permutation importance on test records:
"""
    feat_imp = artifacts.get("feature_importances", {}).get(champ, [])[:8]
    for item in feat_imp:
        md += f"- **{item['feature']}**: {item['importance_mean']:.4f} ROC-AUC impact\n"

    md += """
---

## 4. Responsible AI & Underwriting Disclaimer
> **Notice:** This application is an educational and analytical machine learning project. 
> Predictions are empirical estimates based on historical statistical patterns in the UCI dataset 
> and should not be used as the sole basis for real financial, lending, or credit decisions.
"""
    return md


def generate_pdf_report_bytes() -> bytes:
    """Generate a clean, professional PDF report using ReportLab."""
    meta = load_saved_metadata() or {}
    artifacts = load_model_metrics() or {}

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#111318"),
    )
    h2_style = ParagraphStyle(
        "ReportH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#10B981"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#334155"),
    )

    story = []

    # Title
    story.append(Paragraph("CredSight AI — Credit Scoring & Risk Analysis Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%B %d, %Y - %H:%M')} | UCI Dataset: ID 350",
            body_style,
        )
    )
    story.append(Spacer(1, 14))

    # Section 1
    story.append(Paragraph("1. Executive Summary & Dataset Overview", h2_style))
    summary_text = (
        f"<b>Dataset:</b> UCI Default of Credit Card Clients (30,000 observations).<br/>"
        f"<b>Target Variable:</b> default (22.12% observed default rate).<br/>"
        f"<b>Selected Champion Classifier:</b> {artifacts.get('champion_model', 'Gradient Boosting')}.<br/>"
        f"<b>Pipeline:</b> Zero-leakage scikit-learn Pipeline with financial feature engineering."
    )
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 10))

    # Section 2 Table
    story.append(Paragraph("2. Model Benchmark Comparison", h2_style))
    table_data = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for row in artifacts.get("comparison_table", []):
        table_data.append(
            [
                row["Model"],
                f"{row['Accuracy']:.3f}",
                f"{row['Precision']:.3f}",
                f"{row['Recall']:.3f}",
                f"{row['F1-Score']:.3f}",
                f"{row['ROC-AUC']:.3f}",
            ]
        )

    t = Table(table_data, colWidths=[150, 75, 75, 75, 75, 80])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B1D23")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 14))

    # Section 3 Disclaimer
    story.append(Paragraph("3. Responsible AI & Governance", h2_style))
    disclaimer = (
        "<b>Notice:</b> This application is an educational and analytical machine learning project. "
        "Predictions are empirical estimates based on historical statistical patterns in the UCI dataset "
        "and should not be used as the sole basis for real financial, lending, or credit decisions."
    )
    story.append(Paragraph(disclaimer, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
