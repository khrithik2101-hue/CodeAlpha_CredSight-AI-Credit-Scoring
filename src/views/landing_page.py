"""Project Introduction Landing Page for CredSight AI.

Provides a professional fintech SaaS homepage experience explaining the platform,
the credit risk challenge, objectives, ML workflow, models, capabilities, tech stack,
and regulatory disclaimers, with interactive navigation to the analytics dashboard.
"""

from __future__ import annotations

import streamlit as st

from src.icons import get_icon_svg
from src.train import load_model_metrics


def set_nav_to_overview() -> None:
    """Callback to switch active navigation to Overview."""
    st.session_state["credsight_master_nav"] = "Overview"


def render_landing_page() -> None:
    """Render the full project introduction landing page."""
    artifacts = load_model_metrics() or {}
    champ_model = artifacts.get("champion_model", "Gradient Boosting")
    champ_auc = artifacts.get("champion_auc", 0.784)

    # ==========================================
    # SECTION 1: HERO SECTION
    # ==========================================
    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #1B1D23 0%, #15171C 100%); border: 1px solid #30333B; border-radius: 16px; padding: 2.75rem 2.25rem; margin-bottom: 2rem; box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);">
            <div style="display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 2rem;">
                <div style="flex: 1; min-width: 320px; max-width: 680px;">
                    <div style="display: inline-flex; align-items: center; gap: 0.5rem; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 9999px; padding: 0.35rem 0.85rem; font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 1rem;">
                        {get_icon_svg("ShieldCheck", size=14, color="#10B981")}
                        <span>Fintech Machine Learning Intelligence</span>
                    </div>
                    <h1 style="font-size: 2.6rem; font-weight: 800; letter-spacing: -0.03em; color: #F3F4F6; line-height: 1.15; margin: 0 0 1rem 0;">
                        Understand Credit Risk.<br/><span style="color: #10B981;">Predict Smarter.</span>
                    </h1>
                    <p style="font-size: 1.05rem; line-height: 1.6; color: #9CA3AF; margin: 0 0 1.75rem 0;">
                        An ML-powered credit risk analytics platform that analyses historical financial data, 
                        identifies repayment patterns, and estimates the probability of customer default.
                    </p>
                    <div style="display: flex; flex-wrap: wrap; gap: 1rem; align-items: center;">
                        <div style="color: #6B7280; font-size: 0.82rem;">
                            ✓ 30,000 UCI Records &nbsp;•&nbsp; ✓ Explainable AI (SHAP) &nbsp;•&nbsp; ✓ 4 Trained Classifiers
                        </div>
                    </div>
                </div>
                <div style="flex: 1; min-width: 280px; max-width: 440px;">
                    <div style="background: #22252C; border: 1px solid #30333B; border-radius: 12px; padding: 1.25rem;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; border-bottom: 1px solid #30333B; padding-bottom: 0.75rem;">
                            <span style="font-size: 0.82rem; font-weight: 600; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em;">Credit Risk Pulse</span>
                            <span style="background: rgba(16, 185, 129, 0.15); color: #10B981; font-size: 0.72rem; padding: 0.2rem 0.6rem; border-radius: 9999px; font-weight: 600;">Champion ML Active</span>
                        </div>
                        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.75rem;">
                            <div>
                                <div style="font-size: 0.75rem; color: #6B7280;">Predicted Probability</div>
                                <div style="font-size: 1.75rem; font-weight: 700; color: #10B981;">18.4%</div>
                            </div>
                            <div style="text-align: right;">
                                <div style="font-size: 0.75rem; color: #6B7280;">FICO Equivalent</div>
                                <div style="font-size: 1.75rem; font-weight: 700; color: #F3F4F6;">742 <span style="font-size: 0.85rem; color: #10B981;">(Good)</span></div>
                            </div>
                        </div>
                        <div style="background: #1B1D23; border: 1px solid #30333B; border-radius: 8px; padding: 0.75rem; font-size: 0.78rem; color: #9CA3AF; margin-bottom: 0.5rem;">
                            <div style="display: flex; justify-content: space-between; margin-bottom: 0.35rem;">
                                <span>Repayment Status (pay_1)</span>
                                <span style="color: #10B981; font-weight: 600;">Paid on Time (-1)</span>
                            </div>
                            <div style="display: flex; justify-content: space-between;">
                                <span>Credit Utilization</span>
                                <span style="color: #34D399; font-weight: 600;">24.8% (Healthy)</span>
                            </div>
                        </div>
                        <div style="font-size: 0.72rem; color: #6B7280; text-align: center; margin-top: 0.5rem;">
                            Benchmark: {champ_model} • Held-Out ROC-AUC: {champ_auc:.3f}
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Primary hero action button
    h_col1, h_col2, _ = st.columns([1.5, 2, 3])
    with h_col1:
        st.button(
            "Explore Dashboard →",
            type="primary",
            key="hero_explore_btn",
            on_click=set_nav_to_overview,
            width="stretch",
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 2: THE PROBLEM
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">Industry Problem</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">The Challenge of Credit Risk</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    p1, p2, p3 = st.columns(3)
    with p1:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.65rem; color: #EF4444;">
                    {get_icon_svg("ShieldAlert", size=20, color="#EF4444")}
                    <strong style="color: #F3F4F6; font-size: 0.95rem;">Default Uncertainty</strong>
                </div>
                <div style="font-size: 0.85rem; color: #9CA3AF; line-height: 1.5;">
                    Financial institutions must continuously assess the possibility that customers may fail to repay debts. Unanticipated defaults degrade capital adequacy and portfolio margins.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with p2:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.65rem; color: #F59E0B;">
                    {get_icon_svg("Activity", size=20, color="#F59E0B")}
                    <strong style="color: #F3F4F6; font-size: 0.95rem;">Manual Underwriting Bottlenecks</strong>
                </div>
                <div style="font-size: 0.85rem; color: #9CA3AF; line-height: 1.5;">
                    Manually analysing months of billing statements, past payment delays, and credit utilization histories is labor-intensive, error-prone, and impossible to scale across millions of accounts.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with p3:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.65rem; color: #10B981;">
                    {get_icon_svg("ChartNoAxesCombined", size=20, color="#10B981")}
                    <strong style="color: #F3F4F6; font-size: 0.95rem;">Pattern-Driven Intelligence</strong>
                </div>
                <div style="font-size: 0.85rem; color: #9CA3AF; line-height: 1.5;">
                    Historical customer financial behaviour holds multidimensional signals. Machine Learning models extract non-linear patterns between repayment delays and probability of default.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 3: PROJECT OBJECTIVE
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">Core Mission</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">What CredSight AI Does</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    o1, o2, o3 = st.columns(3)
    with o1:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">01. DATA INGESTION & EDA</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Analyse Historical Financial Data</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Connects directly to 30,000 real accounts to analyze credit limits, bill statements, and payment amounts across multiple billing cycles.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">04. MODEL BENCHMARKING</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Train & Compare Classifiers</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Trains Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting under stratified cross-validation and rigorous evaluation.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with o2:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">02. BEHAVIOURAL PROFILING</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Understand Customer Repayment</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Engineers critical ratios including payment-to-bill proportions, revolving balances, and historical delinquency months.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">05. REAL-TIME PREDICTION</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Predict Default Probability</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Computes calibrated default probabilities and maps applicants into FICO-equivalent credit tiers (Low, Medium, High Risk).
                </div>
                """,
                unsafe_allow_html=True,
            )
    with o3:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">03. RISK PATTERN RECOGNITION</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Identify Default Patterns</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Discovers how compounding payment delay codes (pay_1 >= 2) exponentially elevate default probability.
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height: 0.4rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; margin-bottom: 0.25rem;">06. ANALYTICAL INSIGHTS</div>
                <div style="font-size: 0.95rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.35rem;">Visualize Model Performance</div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">
                    Delivers ROC/PR curves, confusion matrices, SHAP waterfall charts, and demographic fairness audits.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 4: HOW IT WORKS
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">End-to-End Pipeline</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">From Financial Data to Risk Prediction</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    steps = [
        ("1. Historical Dataset", "Contains historical financial information and repayment records used to train the models (UCI ID 350, 30,000 records)."),
        ("2. Exploratory Data Analysis", "Understand the dataset, identify patterns, examine distributions, and analyse default behaviour across variables."),
        ("3. Data Preprocessing", "Prepare the dataset for Machine Learning by handling necessary transformations, ratio engineering, and stratified splitting."),
        ("4. Machine Learning Training", "Train classification algorithms using historical examples with class-weight balancing to counteract the ~22% default imbalance."),
        ("5. Model Evaluation", "Evaluate model performance using appropriate metrics (ROC-AUC, PR-AUC, F1-score) and compare the trained algorithms."),
        ("6. Credit Risk Prediction", "Use the trained champion pipeline to estimate default probability and SHAP attribution for new customer information."),
    ]

    for idx, (step_title, step_desc) in enumerate(steps, 1):
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display: flex; align-items: flex-start; gap: 1rem;">
                    <div style="display: flex; align-items: center; justify-content: center; width: 32px; height: 32px; border-radius: 8px; background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(16, 185, 129, 0.3); color: #10B981; font-weight: 700; font-size: 0.85rem; flex-shrink: 0;">
                        {idx}
                    </div>
                    <div>
                        <div style="font-size: 0.98rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.2rem;">{step_title}</div>
                        <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.45;">{step_desc}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 5: MACHINE LEARNING MODELS
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">Core Algorithms</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">Models Behind the Prediction</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <strong style="color: #F3F4F6; font-size: 1.05rem;">Logistic Regression</strong>
                    <span style="font-size: 0.7rem; color: #34D399; background: rgba(52, 211, 153, 0.12); border: 1px solid rgba(52, 211, 153, 0.25); padding: 0.15rem 0.5rem; border-radius: 9999px;">Linear Baseline</span>
                </div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.5; margin-bottom: 0.75rem;">
                    A classification algorithm that estimates the probability of customer default by learning relationships between financial features and the target variable.
                </div>
                <div style="font-size: 0.75rem; color: #6B7280; border-top: 1px solid #30333B; padding-top: 0.5rem;">
                    Strength: Highly interpretable odds ratios and calibrated probabilities.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with m2:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <strong style="color: #F3F4F6; font-size: 1.05rem;">Decision Tree</strong>
                    <span style="font-size: 0.7rem; color: #9CA3AF; background: #22252C; border: 1px solid #30333B; padding: 0.15rem 0.5rem; border-radius: 9999px;">Rule-Based</span>
                </div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.5; margin-bottom: 0.75rem;">
                    A model that learns decision rules from historical data and uses these rules to classify customer risk based on orthogonal feature splits.
                </div>
                <div style="font-size: 0.75rem; color: #6B7280; border-top: 1px solid #30333B; padding-top: 0.5rem;">
                    Strength: Captures non-linear thresholds like steep risk jumps at 2+ months delay.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with m3:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <strong style="color: #F3F4F6; font-size: 1.05rem;">Random Forest</strong>
                    <span style="font-size: 0.7rem; color: #10B981; background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.25); padding: 0.15rem 0.5rem; border-radius: 9999px;">Ensemble</span>
                </div>
                <div style="font-size: 0.84rem; color: #9CA3AF; line-height: 1.5; margin-bottom: 0.75rem;">
                    An ensemble learning algorithm that combines multiple decision trees to produce predictions, reducing variance and improving generalizability.
                </div>
                <div style="font-size: 0.75rem; color: #6B7280; border-top: 1px solid #30333B; padding-top: 0.5rem;">
                    Evaluation Champion: {champ_model} achieved top held-out ROC-AUC ({champ_auc:.3f}).
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 6: PROJECT FEATURES
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">Live Functionality</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">Production-Ready Project Features</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    feat_cols = st.columns(4)
    features_list = [
        ("Dataset Explorer", "30,000 real accounts, multi-column search, distribution profiling, and data dictionary."),
        ("Credit Risk Prediction", "Real-time underwriting calculator, FICO score mapping, and risk tier categorization."),
        ("Explainable AI (XAI)", "SHAP TreeExplainer waterfall charts detailing exact positive and protective risk drivers."),
        ("What-If Simulator", "Interactive financial variable sensitivity sliders comparing baseline vs. simulated scenarios."),
        ("Batch Prediction", "Bulk CSV ingestion, schema validation, batch risk scoring, and one-click results export."),
        ("Model Arena", "Held-out comparison leaderboard across 4 classifiers with interactive ROC & PR curves."),
        ("Data Quality Center", "Automated 0–100 Data Health Index scoring missingness, duplicates, and outliers."),
        ("Fairness Analysis", "Responsible AI subgroup error auditing across Gender, Education, and Age demographics."),
        ("Model Monitoring", "Population Stability Index (PSI) and Kolmogorov-Smirnov drift detection for live inference."),
        ("Policy Simulator", "Interactive cutoff threshold calibration adjusting approval rates and default capture trade-offs."),
        ("Prediction History", "Persistent local SQLite audit database recording applicant scoring history with search filters."),
        ("AI Data Analyst", "Deterministic conversational assistant answering queries directly from live model metrics."),
    ]

    for i, (f_title, f_desc) in enumerate(features_list):
        col = feat_cols[i % 4]
        with col:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.4rem; color: #10B981;">
                        {get_icon_svg("CheckCircle", size=15, color="#10B981")}
                        <strong style="color: #F3F4F6; font-size: 0.9rem;">{f_title}</strong>
                    </div>
                    <div style="font-size: 0.8rem; color: #9CA3AF; line-height: 1.4;">
                        {f_desc}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("<div style='height: 0.25rem;'></div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 7: TECHNOLOGY STACK
    # ==========================================
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <div style="font-size: 0.78rem; font-weight: 600; color: #10B981; text-transform: uppercase; letter-spacing: 0.05em;">Architecture</div>
            <h2 style="font-size: 1.6rem; font-weight: 700; color: #F3F4F6; margin: 0.2rem 0 0.5rem 0;">Built With Modern Open Source Technologies</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        with st.container(border=True):
            st.markdown(
                """
                <strong style="color: #10B981; font-size: 0.92rem;">Python 3.14 & Scikit-Learn</strong>
                <div style="font-size: 0.82rem; color: #9CA3AF; margin-top: 0.35rem; line-height: 1.45;">
                    Production pipelines, ColumnTransformers, stratified cross-validation, and model persistence.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with t2:
        with st.container(border=True):
            st.markdown(
                """
                <strong style="color: #10B981; font-size: 0.92rem;">Streamlit & Plotly</strong>
                <div style="font-size: 0.82rem; color: #9CA3AF; margin-top: 0.35rem; line-height: 1.45;">
                    Reactive fintech interface, custom CSS design system, and dark-theme interactive financial charts.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with t3:
        with st.container(border=True):
            st.markdown(
                """
                <strong style="color: #10B981; font-size: 0.92rem;">SHAP & TreeExplainer</strong>
                <div style="font-size: 0.82rem; color: #9CA3AF; margin-top: 0.35rem; line-height: 1.45;">
                    Local game-theoretic feature attribution identifying positive and protective default drivers.
                </div>
                """,
                unsafe_allow_html=True,
            )
    with t4:
        with st.container(border=True):
            st.markdown(
                """
                <strong style="color: #10B981; font-size: 0.92rem;">ReportLab & SQLite</strong>
                <div style="font-size: 0.82rem; color: #9CA3AF; margin-top: 0.35rem; line-height: 1.45;">
                    Formal executive PDF document generation and persistent local audit logging of predictions.
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ==========================================
    # SECTION 8: PROJECT DISCLAIMER
    # ==========================================
    st.markdown(
        """
        <div style="background: rgba(245, 158, 11, 0.06); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 12px; padding: 1.25rem 1.5rem; margin-bottom: 2rem;">
            <div style="display: flex; align-items: flex-start; gap: 0.75rem;">
                <div style="color: #F59E0B; margin-top: 2px;">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>
                        <line x1="12" y1="9" x2="12" y2="13"/>
                        <line x1="12" y1="17" x2="12.01" y2="17"/>
                    </svg>
                </div>
                <div>
                    <strong style="color: #F59E0B; font-size: 0.88rem;">Educational & Governance Notice</strong>
                    <p style="font-size: 0.84rem; color: #D1D5DB; margin: 0.35rem 0 0 0; line-height: 1.5;">
                        This application is an educational Machine Learning prototype for credit default risk analysis. Its predictions are statistical estimates based on historical data and should not be treated as guaranteed outcomes or standalone financial decisions. This project predicts default risk and does not calculate an official credit score such as CIBIL.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ==========================================
    # SECTION 9: START EXPERIENCE
    # ==========================================
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1B1D23 0%, #15171C 100%); border: 1px solid #30333B; border-radius: 16px; padding: 2.25rem; text-align: center; margin-bottom: 1.5rem;">
            <h2 style="font-size: 1.85rem; font-weight: 700; color: #F3F4F6; margin: 0 0 0.5rem 0;">Explore CredSight AI</h2>
            <p style="font-size: 0.95rem; color: #9CA3AF; max-width: 580px; margin: 0 auto 1.5rem auto; line-height: 1.5;">
                Access the full suite of portfolio analytics, interactive underwriting predictions, model arena, and governance tools.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b_col1, b_col2, b_col3 = st.columns([1, 1.5, 1])
    with b_col2:
        st.button(
            "Open Analytics Dashboard →",
            type="primary",
            key="bottom_explore_btn",
            on_click=set_nav_to_overview,
            width="stretch",
        )
