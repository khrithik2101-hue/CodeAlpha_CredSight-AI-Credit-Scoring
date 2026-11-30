"""Model Analytics page displaying real held-out evaluation benchmarks and curves on the UCI dataset."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    build_calibration_chart,
    build_confusion_matrix_chart,
    build_feature_importance_chart,
    build_model_comparison_chart,
    build_pr_curve_chart,
    build_roc_curve_chart,
)
from src.styles import render_info_banner, render_kpi_card, render_mock_banner
from src.train import load_model_metrics


def render_model_analytics_page() -> None:
    """Render real model benchmarks, confusion matrices, ROC/PR curves, and feature importance."""
    artifacts = load_model_metrics()
    if not artifacts:
        render_mock_banner(
            "Models Not Trained Yet",
            "Please go to the Model Management page to initiate training on the UCI dataset.",
        )
        return

    champ = artifacts["champion_model"]
    render_info_banner(
        f"Classifier Benchmark Suite — Champion: {champ}",
        f"Evaluated on 6,000 held-out test accounts (20% stratified split) from the UCI Credit Card dataset. "
        f"Cross-validated to protect against overfitting.",
        icon_name="ChartNoAxesCombined",
    )

    metrics_df = pd.DataFrame(artifacts["comparison_table"])
    model_names = metrics_df["Model"].tolist()
    default_idx = model_names.index(champ) if champ in model_names else 0

    selected_model = st.selectbox(
        "Select Model to Inspect",
        options=model_names,
        index=default_idx,
        key="analytics_model_select",
    )
    row = metrics_df[metrics_df["Model"] == selected_model].iloc[0]

    # Metrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Test Accuracy", f"{row['Accuracy']:.1%}", "Overall accuracy", icon_name="CheckCircle", accent="indigo")
    with c2:
        render_kpi_card("Precision / Recall", f"{row['Precision']:.2f} / {row['Recall']:.2f}", "Default class (1)", icon_name="Activity", accent="sky")
    with c3:
        render_kpi_card("F1-Score", f"{row['F1-Score']:.3f}", "Harmonic mean", icon_name="Activity", accent="amber")
    with c4:
        render_kpi_card("ROC-AUC Score", f"{row['ROC-AUC']:.3f}", "Discriminative ability", icon_name="ShieldCheck", accent="emerald")
    with c5:
        render_kpi_card("3-Fold CV AUC", f"{row['CV ROC-AUC Mean']:.3f}", f"± {row['CV ROC-AUC Std']:.3f}", icon_name="Gauge", accent="indigo")

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 1.25])
    with col_l:
        with st.container(border=True):
            cm = artifacts["confusion_matrices"][selected_model]
            st.plotly_chart(
                build_confusion_matrix_chart(cm, selected_model, is_live=True),
                width='stretch',
            )
    with col_r:
        with st.container(border=True):
            roc_data = {
                name: (vals["fpr"], vals["tpr"], vals["auc"])
                for name, vals in artifacts["roc_curves"].items()
            }
            st.plotly_chart(
                build_roc_curve_chart(roc_data, is_live=True),
                width='stretch',
            )

    # PR curve and Feature importance
    col_pr, col_imp = st.columns(2)
    with col_pr:
        with st.container(border=True):
            st.plotly_chart(
                build_pr_curve_chart(artifacts["pr_curves"]),
                width='stretch',
            )
    with col_imp:
        with st.container(border=True):
            imp_list = artifacts["feature_importances"].get(selected_model, [])
            st.plotly_chart(
                build_feature_importance_chart(imp_list, selected_model),
                width='stretch',
            )

    # Benchmark Comparison Table
    with st.container(border=True):
        st.markdown(
            """
            <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                Classifier Benchmark Comparison Table
            </div>
            <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.75rem;">
                All models evaluated on identical test records with class imbalance handling.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_model_comparison_chart(metrics_df, is_live=True), width='stretch')
        st.dataframe(
            metrics_df.style.format(
                {
                    "Accuracy": "{:.3f}",
                    "Precision": "{:.3f}",
                    "Recall": "{:.3f}",
                    "F1-Score": "{:.3f}",
                    "ROC-AUC": "{:.3f}",
                    "PR-AUC": "{:.3f}",
                    "CV ROC-AUC Mean": "{:.3f}",
                    "CV ROC-AUC Std": "{:.3f}",
                    "Train Time (ms)": "{:.1f}",
                    "Inference (ms/row)": "{:.3f}",
                }
            ),
            width='stretch',
            hide_index=True,
        )
