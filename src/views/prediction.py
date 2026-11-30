"""Credit Risk Prediction interface powered by the trained ML pipeline and real UCI features."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import build_risk_gauge_chart
from src.icons import get_icon_svg
from src.predict import is_model_trained, predict_batch_dataframe, predict_single_applicant
from src.styles import render_info_banner, render_mock_banner
from src.train import load_model_metrics


def render_prediction_page() -> None:
    """Render the underwriting simulator using the actual 23 explanatory features of the UCI dataset."""
    if not is_model_trained():
        render_mock_banner(
            "Model Not Trained Yet",
            "Please navigate to the Model Management page and click 'Train Models' to generate model artifacts.",
        )
        return

    artifacts = load_model_metrics()
    champ_model = artifacts.get("champion_model", "Gradient Boosting") if artifacts else "Champion"

    render_info_banner(
        f"Active Credit Underwriting Simulator ({champ_model})",
        "Enter applicant financial parameters based on the UCI credit card explanatory features to compute default probability.",
        icon_name="ShieldCheck",
    )

    tab_single, tab_batch = st.tabs(["Single Applicant Underwriting", "Batch File Scoring"])

    with tab_single:
        col_form, col_res = st.columns([1.15, 1])

        with col_form:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                        Applicant Profile & Financial History
                    </div>
                    <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                        Real UCI explanatory features: Credit limit, repayment delay status, bills, and payments.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                with st.form("uci_credit_risk_form"):
                    # Demographics & Credit Limit
                    r1_1, r1_2 = st.columns(2)
                    with r1_1:
                        limit_bal = st.number_input(
                            "Credit Limit (NT$)",
                            min_value=10000.0,
                            max_value=2000000.0,
                            value=150000.0,
                            step=10000.0,
                        )
                        age = st.number_input("Age (Years)", min_value=18, max_value=85, value=34, step=1)
                        sex = st.selectbox("Gender", options=[(1, "Male"), (2, "Female")], format_func=lambda x: x[1])[0]

                    with r1_2:
                        education = st.selectbox(
                            "Education Level",
                            options=[
                                (1, "Graduate School"),
                                (2, "University"),
                                (3, "High School"),
                                (4, "Others"),
                            ],
                            format_func=lambda x: x[1],
                            index=1,
                        )[0]
                        marriage = st.selectbox(
                            "Marital Status",
                            options=[(1, "Married"), (2, "Single"), (3, "Others / Divorced")],
                            format_func=lambda x: x[1],
                            index=1,
                        )[0]

                    st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: #CBD5E1; margin-top: 0.5rem;'>Repayment Delay History (Past 6 Months)</div>", unsafe_allow_html=True)
                    st.caption("-1 = Paid in full, 0 = Revolving balance, 1 = 1 month delay, 2 = 2 months delay, etc.")

                    status_labels = {
                        -2: "No consumption (-2)",
                        -1: "Paid in full (-1)",
                        0: "Revolving credit (0)",
                        1: "Delay 1 month (1)",
                        2: "Delay 2 months (2)",
                        3: "Delay 3+ months (3)",
                    }

                    p1, p2, p3 = st.columns(3)
                    with p1:
                        pay_1 = st.selectbox("September (pay_1)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)
                        pay_2 = st.selectbox("August (pay_2)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)
                    with p2:
                        pay_3 = st.selectbox("July (pay_3)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)
                        pay_4 = st.selectbox("June (pay_4)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)
                    with p3:
                        pay_5 = st.selectbox("May (pay_5)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)
                        pay_6 = st.selectbox("April (pay_6)", options=list(status_labels.keys()), format_func=lambda x: status_labels[x], index=2)

                    st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: #CBD5E1; margin-top: 0.5rem;'>Recent Bill & Payment Amounts (NT$)</div>", unsafe_allow_html=True)
                    b1, b2 = st.columns(2)
                    with b1:
                        bill_amt1 = st.number_input("Bill Sep (bill_amt1)", value=35000.0, step=2000.0)
                        bill_amt2 = st.number_input("Bill Aug (bill_amt2)", value=32000.0, step=2000.0)
                        bill_amt3 = st.number_input("Bill Jul (bill_amt3)", value=28000.0, step=2000.0)
                        bill_amt4 = st.number_input("Bill Jun (bill_amt4)", value=25000.0, step=2000.0)
                        bill_amt5 = st.number_input("Bill May (bill_amt5)", value=20000.0, step=2000.0)
                        bill_amt6 = st.number_input("Bill Apr (bill_amt6)", value=18000.0, step=2000.0)

                    with b2:
                        pay_amt1 = st.number_input("Paid Sep (pay_amt1)", value=5000.0, step=1000.0)
                        pay_amt2 = st.number_input("Paid Aug (pay_amt2)", value=4500.0, step=1000.0)
                        pay_amt3 = st.number_input("Paid Jul (pay_amt3)", value=4000.0, step=1000.0)
                        pay_amt4 = st.number_input("Paid Jun (pay_amt4)", value=3500.0, step=1000.0)
                        pay_amt5 = st.number_input("Paid May (pay_amt5)", value=3000.0, step=1000.0)
                        pay_amt6 = st.number_input("Paid Apr (pay_amt6)", value=2500.0, step=1000.0)

                    threshold = st.slider("Decision Threshold (Cutoff)", min_value=0.20, max_value=0.80, value=0.50, step=0.05)

                    submitted = st.form_submit_button("Predict Credit Risk", type="primary", width='stretch')

        if submitted:
            applicant_dict = {
                "limit_bal": float(limit_bal),
                "sex": int(sex),
                "education": int(education),
                "marriage": int(marriage),
                "age": int(age),
                "pay_1": int(pay_1),
                "pay_2": int(pay_2),
                "pay_3": int(pay_3),
                "pay_4": int(pay_4),
                "pay_5": int(pay_5),
                "pay_6": int(pay_6),
                "bill_amt1": float(bill_amt1),
                "bill_amt2": float(bill_amt2),
                "bill_amt3": float(bill_amt3),
                "bill_amt4": float(bill_amt4),
                "bill_amt5": float(bill_amt5),
                "bill_amt6": float(bill_amt6),
                "pay_amt1": float(pay_amt1),
                "pay_amt2": float(pay_amt2),
                "pay_amt3": float(pay_amt3),
                "pay_amt4": float(pay_amt4),
                "pay_amt5": float(pay_amt5),
                "pay_amt6": float(pay_amt6),
            }
            st.session_state["uci_prediction"] = predict_single_applicant(
                applicant_dict, threshold=threshold, model_name=champ_model
            )

        with col_res:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                        Risk Assessment Output
                    </div>
                    <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                        Real-time ML prediction based on actual financial ratios and repayment patterns.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                pred = st.session_state.get("uci_prediction")
                if not pred:
                    st.markdown(
                        f"""
                        <div style="text-align: center; padding: 4rem 1.5rem; color: #94A3B8;">
                            <div style="margin-bottom: 0.75rem; color: #475569;">
                                {get_icon_svg("Gauge", size=42, color="#475569")}
                            </div>
                            <div style="font-size: 1rem; font-weight: 600; color: #CBD5E1;">Ready to Assess</div>
                            <div style="font-size: 0.82rem; margin-top: 0.35rem;">
                                Enter applicant financial profile and click <strong>Predict Credit Risk</strong>.
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    risk_tier = pred["risk_tier"]
                    badge_cls = pred["badge_class"]
                    icon_tag = "ShieldCheck" if badge_cls == "low" else "ShieldAlert"

                    st.markdown(
                        f"""
                        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.75rem;">
                            <span style="font-size: 0.85rem; color: #94A3B8;">Model: <strong>{pred['model_used']}</strong></span>
                            <span class="risk-pill {badge_cls}">
                                {get_icon_svg(icon_tag, size=14)}
                                <span>{risk_tier}</span>
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.plotly_chart(
                        build_risk_gauge_chart(pred["credit_score"], risk_tier, is_live=True),
                        width='stretch',
                    )

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Default Probability", f"{pred['default_probability']}%")
                    m2.metric("Credit Utilization", f"{pred['utilization_pct']}%")
                    m3.metric("Decision Cutoff", f"{pred['threshold_used']}")

                    st.markdown(
                        """
                        <div style="font-size: 0.85rem; font-weight: 600; color: #CBD5E1; margin: 1rem 0 0.4rem;">
                            Key Risk Contributing Drivers
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    for insight in pred["insights"]:
                        st.markdown(f"<div style='font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.3rem;'>• {insight}</div>", unsafe_allow_html=True)

    with tab_batch:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.2rem;">
                    Batch Underwriting Inference
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 0.85rem;">
                    Upload a CSV of accounts with the 23 UCI explanatory variables to score multiple applications at once.
                </div>
                """,
                unsafe_allow_html=True,
            )

            file = st.file_uploader("Upload CSV file", type=["csv"])
            if file is not None:
                upload_df = pd.read_csv(file)
                st.write(f"Uploaded {len(upload_df):,} accounts.")
                scored = predict_batch_dataframe(upload_df)
                st.dataframe(scored.head(25), width='stretch')

                csv_bytes = scored.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Scored Results (.csv)",
                    data=csv_bytes,
                    file_name="uci_scored_accounts.csv",
                    mime="text/csv",
                    type="primary",
                )
