"""Batch Prediction view with validation, missing value auditing, and summary analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.charts import RISK_COLORS, _apply_clean_layout
from src.data_loader import FEATURE_COLUMNS
from src.predict import is_model_trained, predict_batch_dataframe
from src.styles import render_info_banner, render_mock_banner


def render_batch_prediction_page() -> None:
    """Render the standalone batch credit scoring center."""
    if not is_model_trained():
        render_mock_banner("Models Not Trained", "Train models first to activate bulk scoring.")
        return

    render_info_banner(
        "Bulk Portfolio Risk Underwriting (Batch Scoring)",
        "Upload client portfolios (.csv) to perform automated schema validation, missingness imputation, and risk scoring.",
        icon_name="Upload",
    )

    tab_upload, tab_template = st.tabs(["Upload Portfolio File", "Download Input Template"])

    with tab_template:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Standard Batch CSV Format
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                    The CSV should contain the 23 explanatory variables (or a subset; missing columns are imputed with training medians).
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Create a 3-row sample template
            sample_template = pd.DataFrame(
                [
                    {
                        "customer_id": "CUS-SAMPLE-101", "limit_bal": 200000.0, "sex": 1, "education": 2, "marriage": 1, "age": 32,
                        "pay_1": 0, "pay_2": 0, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
                        "bill_amt1": 25000.0, "bill_amt2": 24000.0, "bill_amt3": 23000.0,
                        "bill_amt4": 22000.0, "bill_amt5": 21000.0, "bill_amt6": 20000.0,
                        "pay_amt1": 3000.0, "pay_amt2": 3000.0, "pay_amt3": 3000.0,
                        "pay_amt4": 3000.0, "pay_amt5": 3000.0, "pay_amt6": 3000.0,
                    },
                    {
                        "customer_id": "CUS-SAMPLE-102", "limit_bal": 50000.0, "sex": 2, "education": 3, "marriage": 2, "age": 25,
                        "pay_1": 2, "pay_2": 2, "pay_3": 1, "pay_4": 0, "pay_5": 0, "pay_6": 0,
                        "bill_amt1": 48000.0, "bill_amt2": 46000.0, "bill_amt3": 44000.0,
                        "bill_amt4": 42000.0, "bill_amt5": 40000.0, "bill_amt6": 38000.0,
                        "pay_amt1": 1000.0, "pay_amt2": 1000.0, "pay_amt3": 1000.0,
                        "pay_amt4": 1000.0, "pay_amt5": 1000.0, "pay_amt6": 1000.0,
                    },
                ]
            )
            st.dataframe(sample_template, width='stretch', hide_index=True)
            csv_temp = sample_template.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Sample Batch Template (.csv)",
                data=csv_temp,
                file_name="credsight_batch_template.csv",
                mime="text/csv",
            )

    with tab_upload:
        with st.container(border=True):
            uploaded = st.file_uploader("Upload CSV Portfolio File", type=["csv"])

            if uploaded is not None:
                try:
                    raw_df = pd.read_csv(uploaded)
                except Exception as e:
                    st.error(f"Failed to read CSV: {e}")
                    return

                # Validation
                missing_cols = [c for c in FEATURE_COLUMNS if c not in raw_df.columns]
                present_cols = [c for c in FEATURE_COLUMNS if c in raw_df.columns]

                st.markdown(f"**Accounts Detected:** {len(raw_df):,} | **Feature Match:** {len(present_cols)} / {len(FEATURE_COLUMNS)}")
                if missing_cols:
                    st.warning(f"Note: {len(missing_cols)} columns missing from upload. The pipeline will impute missing columns automatically.")

                threshold = st.slider("Scoring Decision Threshold", 0.10, 0.90, 0.50, 0.05, key="batch_thresh")

                if st.button("Execute Batch Prediction", type="primary"):
                    with st.spinner("Processing through ML pipeline..."):
                        scored_df = predict_batch_dataframe(raw_df, threshold=threshold)

                    st.success(f"Batch prediction complete for {len(scored_df):,} accounts!")

                    # Analytics summary
                    total = len(scored_df)
                    high_risk = int((scored_df["predicted_default"] == 1).sum())
                    low_risk = total - high_risk

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Scored Accounts", f"{total:,}")
                    c2.metric("Approved (Low/Mod)", f"{low_risk:,} ({round(low_risk/total*100,1)}%)")
                    c3.metric("Flagged (High Risk)", f"{high_risk:,} ({round(high_risk/total*100,1)}%)")

                    # Risk distribution chart
                    pie_data = pd.DataFrame(
                        {
                            "Risk Tier": ["Low/Moderate Risk", "High Risk"],
                            "Count": [low_risk, high_risk],
                        }
                    )
                    fig_p = px.pie(
                        pie_data,
                        names="Risk Tier",
                        values="Count",
                        hole=0.6,
                        color="Risk Tier",
                        color_discrete_map={"Low/Moderate Risk": "#10B981", "High Risk": "#EF4444"},
                    )
                    _apply_clean_layout(fig_p, "Batch Risk Classification Breakdown")
                    st.plotly_chart(fig_p, width='stretch')

                    st.markdown("**Scored Portfolio Preview:**")
                    st.dataframe(scored_df.head(50), width='stretch')

                    out_csv = scored_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="Download Scored Results (.csv)",
                        data=out_csv,
                        file_name="scored_portfolio_results.csv",
                        mime="text/csv",
                        type="primary",
                        width='stretch',
                    )
