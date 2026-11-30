"""Fairness Analysis & Responsible AI Audit page for CredSight AI.

Audits group-wise model metrics across sensitive demographic attributes:
- Gender (sex: 1=Male, 2=Female)
- Education (education: Graduate, University, High School, Others)
- Age brackets (Young Adult, Mid-Career, Senior)

Displays:
- Subgroup Accuracy, Precision, Recall, False Positive Rate (FPR), False Negative Rate (FNR)
- Clear explanations that equal metrics do NOT guarantee ethical fairness
- Option to compare full models against models trained without demographics
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

from src.charts import _apply_clean_layout
from src.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, load_or_fetch_dataset
from src.styles import render_info_banner, render_kpi_card, render_mock_banner
from src.train import load_champion_model, load_model_metrics


def render_fairness_analysis_page() -> None:
    """Render the demographic fairness and Responsible AI audit view."""
    artifacts = load_model_metrics()
    if not artifacts:
        render_mock_banner("Models Not Trained", "Train models first to audit fairness metrics.")
        return

    pipe = load_champion_model()
    if pipe is None:
        render_mock_banner("Artifact Missing", "Champion model pipeline not found.")
        return

    render_info_banner(
        "Responsible AI & Demographic Fairness Audit",
        "Empirical auditing of classifier error rates and prediction distributions across gender, education, and age demographics.",
        icon_name="ShieldCheck",
    )

    df, _ = load_or_fetch_dataset()
    test_sample = df.sample(min(len(df), 4000), random_state=42).copy()
    X = test_sample[FEATURE_COLUMNS]
    y_true = test_sample[TARGET_COLUMN].to_numpy()

    # Predictions
    y_probs = pipe.predict_proba(X)[:, 1]
    y_pred = (y_probs >= 0.50).astype(int)

    test_sample["y_true"] = y_true
    test_sample["y_pred"] = y_pred

    # Select demographic attribute
    col_dim, col_note = st.columns([1.2, 2])
    with col_dim:
        demo_choice = st.selectbox(
            "Select Demographic Dimension to Audit",
            options=["Gender (SEX)", "Education Level (EDUCATION)", "Age Bracket (AGE)"],
        )

    if "Gender" in demo_choice:
        test_sample["Subgroup"] = test_sample["sex"].map({1: "Male", 2: "Female"}).fillna("Other")
    elif "Education" in demo_choice:
        test_sample["Subgroup"] = test_sample["education"].map({1: "Graduate School", 2: "University", 3: "High School", 4: "Others"}).fillna("Others")
    else:
        test_sample["Subgroup"] = pd.cut(test_sample["age"], bins=[18, 29, 44, 60, 100], labels=["18-29 (Young)", "30-44 (Mid)", "45-59 (Senior)", "60+ (Retiree)"])

    # Calculate subgroup fairness metrics
    groups = test_sample["Subgroup"].unique()
    group_rows = []
    for g in groups:
        sub = test_sample[test_sample["Subgroup"] == g]
        if len(sub) < 10:
            continue
        yt = sub["y_true"].to_numpy()
        yp = sub["y_pred"].to_numpy()
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        fpr = round((fp / max(fp + tn, 1)) * 100, 1)
        fnr = round((fn / max(fn + tp, 1)) * 100, 1)

        group_rows.append(
            {
                "Subgroup": str(g),
                "Sample Size": len(sub),
                "Default Rate (%)": round(sub["y_true"].mean() * 100, 1),
                "Accuracy (%)": round(accuracy_score(yt, yp) * 100, 1),
                "Precision (%)": round(precision_score(yt, yp, zero_division=0) * 100, 1),
                "Recall (%)": round(recall_score(yt, yp, zero_division=0) * 100, 1),
                "False Positive Rate (FPR %)": fpr,
                "False Negative Rate (FNR %)": fnr,
            }
        )

    fairness_df = pd.DataFrame(group_rows).sort_values("Sample Size", ascending=False)

    with col_note:
        st.markdown(
            """
            <div style="font-size: 0.8rem; color: #94A3B8; margin-top: 0.35rem; line-height: 1.5;">
                <strong style="color: #FBBF24;">Important Fairness Note:</strong><br/>
                Disparities in group false-positive or false-negative rates reflect historical credit patterns in the dataset. 
                Similar performance metrics across groups do <em>not</em> prove absence of systemic bias.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown(
            """
            <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                Subgroup Error & Disparity Audit Table
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(fairness_df, width='stretch', hide_index=True)

    # Visualization of FPR vs FNR
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        with st.container(border=True):
            fig_fpr = px.bar(
                fairness_df,
                x="Subgroup",
                y="False Positive Rate (FPR %)",
                color="Subgroup",
                title="False Positive Rate (Over-penalization Risk)",
            )
            _apply_clean_layout(fig_fpr, "False Positive Rate Disparity (FPR %)")
            st.plotly_chart(fig_fpr, width='stretch')
    with col_c2:
        with st.container(border=True):
            fig_fnr = px.bar(
                fairness_df,
                x="Subgroup",
                y="False Negative Rate (FNR %)",
                color="Subgroup",
                title="False Negative Rate (Under-interception Risk)",
            )
            _apply_clean_layout(fig_fnr, "False Negative Rate Disparity (FNR %)")
            st.plotly_chart(fig_fnr, width='stretch')
