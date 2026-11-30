"""Data Quality Center for CredSight AI.

Automated auditing of dataset health:
- Missing value analysis & percentage
- Duplicate rows check
- Outlier detection via IQR
- Class imbalance diagnostics
- Documented Data Health Score (0-100)
- Actionable warnings and recommendations
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.charts import _apply_clean_layout
from src.data_loader import FEATURE_COLUMNS, load_or_fetch_dataset, load_saved_metadata
from src.styles import render_info_banner, render_kpi_card, render_mock_banner


def compute_data_health_score(df: pd.DataFrame) -> tuple[int, list[str]]:
    """Compute an objective 0-100 data health index with documented deductions."""
    score = 100
    deductions = []

    # 1. Missing values deduction (up to -25)
    missing_ratio = df.isna().mean().mean()
    if missing_ratio > 0.10:
        score -= 25
        deductions.append(f"High missingness across features: {missing_ratio:.1%} (-25 pts)")
    elif missing_ratio > 0.01:
        score -= 10
        deductions.append(f"Moderate missing values present: {missing_ratio:.1%} (-10 pts)")

    # 2. Duplicate rows deduction (up to -20)
    dup_ratio = df.duplicated().mean()
    if dup_ratio > 0.05:
        score -= 20
        deductions.append(f"High duplicate row proportion: {dup_ratio:.1%} (-20 pts)")
    elif dup_ratio > 0.0:
        score -= 5
        deductions.append(f"Minor duplicate rows found: {int(df.duplicated().sum())} rows (-5 pts)")

    # 3. Class imbalance severity (up to -20)
    if "default" in df.columns:
        minority_ratio = df["default"].mean()
        if minority_ratio < 0.10 or minority_ratio > 0.90:
            score -= 20
            deductions.append(f"Severe target imbalance: {minority_ratio:.1%} default rate (-20 pts)")
        elif minority_ratio < 0.25:
            score -= 10
            deductions.append(f"Moderate target imbalance: {minority_ratio:.1%} default rate (-10 pts)")

    # 4. Outlier frequency across numerical features (up to -15)
    num_cols = ["limit_bal", "bill_amt1", "pay_amt1"]
    outlier_counts = 0
    for col in num_cols:
        if col in df.columns:
            q25, q75 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q75 - q25
            outlier_counts += ((df[col] < (q25 - 3 * iqr)) | (df[col] > (q75 + 3 * iqr))).sum()
    if outlier_counts > (0.05 * len(df)):
        score -= 10
        deductions.append("Extreme outliers detected in credit and bill distributions (-10 pts)")

    final_score = int(np.clip(score, 0, 100))
    return final_score, deductions


def render_data_quality_page() -> None:
    """Render the Data Quality Center."""
    try:
        df, meta = load_or_fetch_dataset()
    except Exception as e:
        render_mock_banner("Dataset Unavailable", f"Could not load dataset: {e}")
        return

    render_info_banner(
        "Data Quality Center & Health Diagnostics",
        "Automated auditing of dataset schema, missingness, duplicate rates, outlier anomalies, and health scoring.",
        icon_name="Activity",
    )

    health_score, notes = compute_data_health_score(df)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Data Health Score", f"{health_score} / 100", "Composite health index", icon_name="CheckCircle", accent="emerald" if health_score >= 80 else "amber")
    with c2:
        render_kpi_card("Missing Values", f"{meta.get('missing_values_total', 0)}", "Zero missingness in UCI ID 350", icon_name="ShieldCheck", accent="indigo")
    with c3:
        render_kpi_card("Duplicate Rows", f"{meta.get('duplicate_rows', 0)}", f"{round(df.duplicated().mean()*100, 2)}% of dataset", icon_name="AlertCircle", accent="sky")
    with c4:
        render_kpi_card("Default Rate", f"{meta.get('default_rate_pct', 22.12)}%", "Target class balance", icon_name="Gauge", accent="crimson")

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    col_audit, col_score_break = st.columns([1.3, 1])

    with col_score_break:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Health Score Calculation Logic
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.8rem;">
                    Scores begin at 100 and apply documented penalties across missing values, duplicates, imbalance, and outliers.
                </div>
                """,
                unsafe_allow_html=True,
            )
            if notes:
                st.markdown("**Identified Deductions & Considerations:**")
                for note in notes:
                    st.markdown(f"<div style='font-size: 0.82rem; color: #CBD5E1; margin-bottom: 0.3rem;'>• {note}</div>", unsafe_allow_html=True)
            else:
                st.success("No significant data quality penalties detected.")

            st.markdown(
                """
                <div style="font-size: 0.85rem; font-weight: 600; color: #F8FAFC; margin-top: 1rem; margin-bottom: 0.35rem;">
                    Pre-Training Recommendations:
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; line-height: 1.5;">
                    1. Use <code>class_weight='balanced'</code> or threshold tuning to handle the 22.1% default rate.<br/>
                    2. Retain duplicate check in pipeline.<br/>
                    3. Standardize skewed numerical features (bill_amt, pay_amt) prior to linear models.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_audit:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Feature Data Types & Outlier Summary
                </div>
                """,
                unsafe_allow_html=True,
            )
            audit_rows = []
            for col in FEATURE_COLUMNS:
                col_data = df[col]
                q25, q75 = col_data.quantile(0.25), col_data.quantile(0.75)
                iqr = q75 - q25
                outliers = int(((col_data < (q25 - 1.5 * iqr)) | (col_data > (q75 + 1.5 * iqr))).sum())
                audit_rows.append(
                    {
                        "Feature": col,
                        "Type": str(col_data.dtype),
                        "Unique Values": int(col_data.nunique()),
                        "Missing (%)": f"{col_data.isna().mean():.1%}",
                        "Outliers (1.5 IQR)": outliers,
                        "Min": round(float(col_data.min()), 1),
                        "Max": round(float(col_data.max()), 1),
                    }
                )
            st.dataframe(pd.DataFrame(audit_rows), width='stretch', hide_index=True)
