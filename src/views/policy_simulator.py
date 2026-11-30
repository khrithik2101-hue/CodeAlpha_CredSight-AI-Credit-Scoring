"""Credit Policy & Decision-Threshold Simulator for CredSight AI.

Enables risk managers to evaluate business trade-offs:
- Dynamically slide classification cutoffs from 0.05 to 0.95
- Visualizes real confusion matrix shifts (TP, FP, TN, FN)
- Plots Precision-Recall and Trade-off curves
- Computes estimated portfolio approval volume, default capture, and financial cost-benefit
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.charts import build_confusion_matrix_chart
from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_or_fetch_dataset
from src.styles import render_info_banner, render_kpi_card, render_mock_banner
from src.train import load_champion_model, load_model_metrics


def render_policy_simulator_page() -> None:
    """Render interactive credit decision threshold simulator."""
    artifacts = load_model_metrics()
    if not artifacts:
        render_mock_banner("Models Not Trained", "Train models first in Model Management.")
        return

    pipe = load_champion_model()
    if pipe is None:
        render_mock_banner("Artifact Missing", "Champion model pipeline not found.")
        return

    render_info_banner(
        "Credit Policy & Decision Threshold Simulator",
        "Calibrate operational lending thresholds. Balances credit approval volumes against default loss exposure.",
        icon_name="Gauge",
    )

    df, _ = load_or_fetch_dataset()
    test_sample = df.sample(min(len(df), 3000), random_state=42)
    X = test_sample[FEATURE_COLUMNS]
    y_true = test_sample[TARGET_COLUMN].to_numpy()

    # Model predicted probabilities
    y_probs = pipe.predict_proba(X)[:, 1]

    # Threshold slider
    col_ctrl, col_info = st.columns([1.5, 2.5])
    with col_ctrl:
        threshold = st.slider(
            "Classification Decision Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.02,
            help="Accounts with predicted probability >= threshold are classified as High Risk (Rejected).",
        )

    # Classify at threshold
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    approval_rate = round(((tn + fn) / len(y_true)) * 100, 1)
    default_capture = round((tp / max(tp + fn, 1)) * 100, 1)

    with col_info:
        st.markdown(
            f"""
            <div style="font-size: 0.85rem; color: #94A3B8; margin-top: 0.5rem; line-height: 1.5;">
                • <strong>Lending Approval Rate:</strong> {approval_rate}% of applicants approved.<br/>
                • <strong>Default Interception (Recall):</strong> {default_capture}% of actual defaulting clients flagged.<br/>
                • <strong>False Alarm Rate (FP):</strong> {fp:,} good customers rejected unnecessarily.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Metrics row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Approval Volume", f"{approval_rate}%", "Approved accounts", icon_name="UsersRound", accent="indigo")
    with c2:
        render_kpi_card("Precision", f"{prec:.1%}", "Of rejected, % truly defaulted", icon_name="CheckCircle", accent="emerald")
    with c3:
        render_kpi_card("Default Recall", f"{rec:.1%}", "Capture of all defaults", icon_name="ShieldAlert", accent="crimson")
    with c4:
        render_kpi_card("Threshold", f"{threshold:.2f}", "Cutoff probability", icon_name="Gauge", accent="sky")

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    col_cm, col_curve = st.columns([1, 1.3])
    with col_cm:
        with st.container(border=True):
            st.plotly_chart(
                build_confusion_matrix_chart(cm.tolist(), f"Threshold = {threshold:.2f}", is_live=True),
                width='stretch',
            )
    with col_curve:
        with st.container(border=True):
            # Trade-off curve across threshold grid
            grid = np.linspace(0.10, 0.90, 35)
            precisions = [precision_score(y_true, (y_probs >= t).astype(int), zero_division=0) for t in grid]
            recalls = [recall_score(y_true, (y_probs >= t).astype(int), zero_division=0) for t in grid]

            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=grid, y=precisions, mode="lines", name="Precision", line=dict(color="#10B981", width=2.5)))
            fig_t.add_trace(go.Scatter(x=grid, y=recalls, mode="lines", name="Recall (Default Capture)", line=dict(color="#EF4444", width=2.5)))
            fig_t.add_vline(x=threshold, line_dash="dash", line_color="#F8FAFC", annotation_text=f"Selected ({threshold:.2f})")

            fig_t.update_layout(
                title=dict(text="Precision vs. Recall Sensitivity Across Thresholds", font=dict(color="#F8FAFC", size=13)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8", size=11),
                xaxis=dict(title="Classification Cutoff Threshold", gridcolor="rgba(148, 163, 184, 0.10)"),
                yaxis=dict(title="Metric Value", range=[0, 1.05], gridcolor="rgba(148, 163, 184, 0.10)"),
                legend=dict(orientation="h", y=1.12, x=0),
                height=340,
                margin=dict(l=16, r=16, t=46, b=16),
            )
            st.plotly_chart(fig_t, width='stretch')
