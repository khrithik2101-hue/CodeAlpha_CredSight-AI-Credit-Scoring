"""What-If Scenario Simulator for CredSight AI.

Enables interactive sensitivity testing:
- Load an actual client record or start from baseline
- Tweak financial variables via sliders (repayment delays, limit balance, recent bill, payments)
- Re-run the actual trained ML pipeline in real time
- Side-by-side comparison of baseline vs. simulated hypothetical scenario
- Delta probability & credit score gauge visualizers
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.charts import build_risk_gauge_chart
from src.data_loader import load_or_fetch_dataset
from src.icons import get_icon_svg
from src.predict import is_model_trained, predict_single_applicant
from src.styles import render_info_banner, render_kpi_card, render_mock_banner


def render_what_if_simulator_page() -> None:
    """Render interactive scenario analysis view."""
    if not is_model_trained():
        render_mock_banner("Models Not Trained", "Train models first to activate What-If Simulation.")
        return

    render_info_banner(
        "Interactive What-If Scenario Simulator",
        "Modify financial and behavioral variables to evaluate sensitivity impacts on the applicant's predicted default probability.",
        icon_name="RefreshCw",
    )

    df, _ = load_or_fetch_dataset()

    # Client Selection / Preset
    col_preset, col_reset = st.columns([3, 1])
    with col_preset:
        preset_mode = st.selectbox(
            "Select Baseline Customer Profile",
            options=[
                "High Risk Client Sample (Late Payments, High Util)",
                "Moderate Risk Client Sample (Revolving, Low Repayment)",
                "Low Risk Client Sample (Clean History, Paid in Full)",
                "Random Customer from Dataset",
            ],
        )

    # Preset initial values
    if preset_mode.startswith("High Risk"):
        base_vals = {
            "limit_bal": 50000.0, "age": 28, "sex": 2, "education": 2, "marriage": 2,
            "pay_1": 2, "pay_2": 2, "pay_3": 1, "pay_4": 0, "pay_5": 0, "pay_6": 0,
            "bill_amt1": 48000.0, "bill_amt2": 45000.0, "bill_amt3": 42000.0,
            "bill_amt4": 40000.0, "bill_amt5": 38000.0, "bill_amt6": 35000.0,
            "pay_amt1": 1500.0, "pay_amt2": 1500.0, "pay_amt3": 1500.0,
            "pay_amt4": 1500.0, "pay_amt5": 1500.0, "pay_amt6": 1500.0,
        }
    elif preset_mode.startswith("Moderate Risk"):
        base_vals = {
            "limit_bal": 120000.0, "age": 35, "sex": 1, "education": 2, "marriage": 1,
            "pay_1": 0, "pay_2": 0, "pay_3": 0, "pay_4": 0, "pay_5": 0, "pay_6": 0,
            "bill_amt1": 65000.0, "bill_amt2": 62000.0, "bill_amt3": 60000.0,
            "bill_amt4": 58000.0, "bill_amt5": 55000.0, "bill_amt6": 52000.0,
            "pay_amt1": 3000.0, "pay_amt2": 3000.0, "pay_amt3": 3000.0,
            "pay_amt4": 3000.0, "pay_amt5": 3000.0, "pay_amt6": 3000.0,
        }
    elif preset_mode.startswith("Low Risk"):
        base_vals = {
            "limit_bal": 300000.0, "age": 42, "sex": 2, "education": 1, "marriage": 1,
            "pay_1": -1, "pay_2": -1, "pay_3": -1, "pay_4": -1, "pay_5": -1, "pay_6": -1,
            "bill_amt1": 15000.0, "bill_amt2": 12000.0, "bill_amt3": 10000.0,
            "bill_amt4": 8000.0, "bill_amt5": 7000.0, "bill_amt6": 5000.0,
            "pay_amt1": 15000.0, "pay_amt2": 12000.0, "pay_amt3": 10000.0,
            "pay_amt4": 8000.0, "pay_amt5": 7000.0, "pay_amt6": 5000.0,
        }
    else:
        sample_row = df.sample(1, random_state=123).iloc[0]
        base_vals = {col: float(sample_row[col]) for col in sample_row.index if col != "default"}

    # Base prediction
    base_pred = predict_single_applicant(base_vals)

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    # Simulator Sliders
    col_sliders, col_out = st.columns([1.2, 1])

    with col_sliders:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                    Hypothetical Scenario Adjustments
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                    Tweak variables below to see real-time impact on default risk.
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 1. Repayment status slider
            new_pay_1 = st.slider(
                "September Repayment Delay (pay_1)",
                min_value=-2,
                max_value=4,
                value=int(base_vals["pay_1"]),
                help="-1=Paid in full, 0=Revolving credit, 1=1 month delay, 2=2 months delay...",
            )

            # 2. Limit balance slider
            new_limit = st.slider(
                "Credit Limit (limit_bal NT$)",
                min_value=10000.0,
                max_value=800000.0,
                value=float(base_vals["limit_bal"]),
                step=10000.0,
            )

            # 3. Bill amount slider
            new_bill1 = st.slider(
                "Latest Billed Balance (bill_amt1 NT$)",
                min_value=0.0,
                max_value=float(new_limit * 1.5),
                value=float(min(base_vals["bill_amt1"], new_limit * 1.5)),
                step=5000.0,
            )

            # 4. Payment amount slider
            new_pay1 = st.slider(
                "Latest Payment Made (pay_amt1 NT$)",
                min_value=0.0,
                max_value=float(new_bill1 * 1.2 + 5000.0),
                value=float(min(base_vals["pay_amt1"], new_bill1 * 1.2 + 5000.0)),
                step=2000.0,
            )

            # Construct simulated record
            sim_vals = base_vals.copy()
            sim_vals["pay_1"] = new_pay_1
            sim_vals["limit_bal"] = new_limit
            sim_vals["bill_amt1"] = new_bill1
            sim_vals["pay_amt1"] = new_pay1

            sim_pred = predict_single_applicant(sim_vals)

    with col_out:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    Baseline vs. Simulated Outcome
                </div>
                """,
                unsafe_allow_html=True,
            )

            diff_prob = round(sim_pred["default_probability"] - base_pred["default_probability"], 2)
            diff_score = sim_pred["credit_score"] - base_pred["credit_score"]

            col_b, col_s = st.columns(2)
            with col_b:
                render_kpi_card(
                    label="Baseline Probability",
                    value=f"{base_pred['default_probability']:.1f}%",
                    subtext=f"Score: {base_pred['credit_score']} ({base_pred['risk_tier']})",
                    accent="indigo",
                    icon_name="ShieldCheck",
                )
            with col_s:
                render_kpi_card(
                    label="Simulated Probability",
                    value=f"{sim_pred['default_probability']:.1f}%",
                    subtext=f"Score: {sim_pred['credit_score']} ({sim_pred['risk_tier']})",
                    accent="emerald" if diff_prob <= 0 else "crimson",
                    icon_name="Activity",
                )

            st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

            # Delta callout
            if diff_prob < 0:
                st.success(f"Risk Reduced: Default probability dropped by {abs(diff_prob):.2f}% points (+{diff_score} credit score).")
            elif diff_prob > 0:
                st.error(f"Risk Elevated: Default probability increased by +{diff_prob:.2f}% points ({diff_score} credit score).")
            else:
                st.info("No probability change from baseline.")

            st.plotly_chart(
                build_risk_gauge_chart(sim_pred["credit_score"], sim_pred["risk_tier"], is_live=True),
                width='stretch',
            )
