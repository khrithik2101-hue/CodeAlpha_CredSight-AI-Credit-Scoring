"""Model Monitoring & Data Drift Center for CredSight AI.

Monitors operational reliability:
- Compare baseline training dataset against newly uploaded batches
- Compute Population Stability Index (PSI) and Kolmogorov-Smirnov distribution shifts
- Visualizes statistical feature drift and prediction distribution divergence
- Explicitly guards against asserting accuracy decay without ground-truth labels
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import ks_2samp

from src.charts import _apply_clean_layout
from src.data_loader import FEATURE_COLUMNS, load_or_fetch_dataset
from src.predict import is_model_trained, predict_batch_dataframe
from src.styles import render_info_banner, render_kpi_card, render_mock_banner
from src.train import load_champion_model


def calculate_psi(baseline: np.ndarray, target: np.ndarray, num_buckets: int = 10) -> float:
    """Calculate Population Stability Index (PSI) between baseline and incoming sample."""
    # Remove NaN
    b_clean = baseline[~np.isnan(baseline)]
    t_clean = target[~np.isnan(target)]
    if len(b_clean) < 10 or len(t_clean) < 10:
        return 0.0

    # Quantile bins based on baseline
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bins = np.percentile(b_clean, percentiles)
    bins[0] = -np.inf
    bins[-1] = np.inf
    # Ensure unique bin edges
    bins = np.unique(bins)
    if len(bins) < 2:
        return 0.0

    b_counts, _ = np.histogram(b_clean, bins=bins)
    t_counts, _ = np.histogram(t_clean, bins=bins)

    b_dist = np.maximum(b_counts / len(b_clean), 0.0001)
    t_dist = np.maximum(t_counts / len(t_clean), 0.0001)

    psi_val = np.sum((t_dist - b_dist) * np.log(t_dist / b_dist))
    return float(np.clip(psi_val, 0.0, 10.0))


def render_model_monitoring_page() -> None:
    """Render the Model Monitoring and Distribution Drift view."""
    if not is_model_trained():
        render_mock_banner("Models Not Trained", "Train models first to activate drift monitoring.")
        return

    render_info_banner(
        "Model Monitoring & Population Stability Center",
        "Detect dataset drift and prediction distribution shifts between the baseline training dataset and incoming production batches.",
        icon_name="Activity",
    )

    base_df, meta = load_or_fetch_dataset()

    col_bench, col_upload = st.columns([1, 1.2])

    with col_bench:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Baseline Dataset Reference
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(f"• **Reference Dataset:** UCI Credit Card Clients ({len(base_df):,} rows)")
            st.write("• **Baseline Default Rate:** 22.12%")
            st.write("• **Drift Standard:** Population Stability Index (PSI) & KS 2-Sample Test")
            st.caption("PSI Thresholds: < 0.10: Stable | 0.10 - 0.25: Moderate Shift | > 0.25: Significant Drift")

    with col_upload:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Production Batch Evaluation
                </div>
                """,
                unsafe_allow_html=True,
            )
            data_source = st.radio(
                "Choose Comparison Batch",
                options=["Simulated Production Batch (Sample with Shift)", "Upload New Production CSV"],
            )

    if data_source.startswith("Simulated"):
        # Create a sample batch with intentional moderate shift in limit and repayment delay
        prod_sample = base_df.sample(2500, random_state=999).copy()
        prod_sample["limit_bal"] = prod_sample["limit_bal"] * 0.85
        prod_sample["pay_1"] = prod_sample["pay_1"] + np.random.choice([0, 1], size=len(prod_sample), p=[0.7, 0.3])
    else:
        file = st.file_uploader("Upload Comparison CSV", type=["csv"])
        if file is not None:
            prod_sample = pd.read_csv(file)
        else:
            st.info("Upload a batch CSV file to compare against baseline.")
            return

    # Run Drift Analysis across key features
    features_to_monitor = ["limit_bal", "pay_1", "bill_amt1", "pay_amt1", "age"]
    drift_records = []

    for feat in features_to_monitor:
        if feat in prod_sample.columns and feat in base_df.columns:
            b_arr = base_df[feat].to_numpy(dtype=float)
            t_arr = prod_sample[feat].to_numpy(dtype=float)

            psi = calculate_psi(b_arr, t_arr)
            ks_stat, p_val = ks_2samp(b_arr[~np.isnan(b_arr)], t_arr[~np.isnan(t_arr)])

            status = "Significant Drift" if psi >= 0.25 else ("Moderate Shift" if psi >= 0.10 else "Stable")

            drift_records.append(
                {
                    "Feature": feat,
                    "Baseline Mean": round(float(np.nanmean(b_arr)), 1),
                    "Batch Mean": round(float(np.nanmean(t_arr)), 1),
                    "PSI Score": round(psi, 4),
                    "KS P-Value": f"{p_val:.3e}",
                    "Status": status,
                }
            )

    drift_df = pd.DataFrame(drift_records)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            """
            <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                Feature-Level Distribution Stability Summary
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(drift_df, width='stretch', hide_index=True)

    # Prediction Distribution Divergence
    pipe = load_champion_model()
    base_probs = pipe.predict_proba(base_df.sample(2500, random_state=42)[FEATURE_COLUMNS])[:, 1]
    prod_probs = pipe.predict_proba(prod_sample[FEATURE_COLUMNS])[:, 1]
    prob_psi = calculate_psi(base_probs, prod_probs)

    c_psi1, c_psi2 = st.columns(2)
    with c_psi1:
        render_kpi_card("Prediction PSI", f"{prob_psi:.3f}", "Overall probability shift", icon_name="Gauge", accent="emerald" if prob_psi < 0.1 else "amber")
    with c_psi2:
        render_kpi_card("Batch Predicted Defaults", f"{round(np.mean(prod_probs >= 0.50)*100, 1)}%", f"Baseline was {round(np.mean(base_probs >= 0.50)*100, 1)}%", icon_name="ShieldAlert", accent="sky")

    st.caption("Note: Ground-truth default outcomes require repayment maturation. Model performance degradation cannot be conclusively asserted without verified actual labels.")
