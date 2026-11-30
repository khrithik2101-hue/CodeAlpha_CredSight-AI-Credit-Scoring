"""Main Streamlit entrypoint for CredSight AI – Financial Analytics Platform.

Includes:
0. Project Introduction (Executive Landing Page & Platform Blueprint)
1. Overview (Real UCI Dataset Snapshot & Macro KPIs)
2. Dataset Explorer (Profiling, Filtering, Grid & Data Dictionary)
3. Credit Risk Prediction (Real-Time Underwriting & Explainable AI with SHAP)
4. What-If Simulator (Interactive Scenario & Financial Sensitivity Testing)
5. Batch Prediction (Bulk Portfolio Scoring, Validation & CSV Export)
6. Model Comparison Arena (Leaderboard, Multi-Classifier ROC/PR Curves)
7. Model Management (Training, Serialization, Registry & Fairness Toggle)
8. Data Quality Center (Outliers, Missingness & 0-100 Health Score)
9. Fairness Analysis (Responsible AI Subgroup Error Auditing across Demographics)
10. Model Monitoring (Population Stability Index / PSI & KS Drift Detection)
11. Credit Policy Simulator (Operational Threshold Trade-offs & Confusion Shifts)
12. Prediction History (Searchable Local SQLite Audit Log)
13. AI Data Analyst (Local Deterministic Conversational Assistant)
14. Reports & Governance (Executive Governance PDF & CSV Exports)
15. Settings (Application Configuration, Dataset Architecture & Disclaimers)
"""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_or_fetch_dataset, load_saved_metadata
from src.icons import get_icon_svg
from src.predict import is_model_trained
from src.styles import inject_custom_css, render_page_header
from src.train import load_model_metrics
from src.views.ai_analyst import render_ai_analyst_page
from src.views.batch_prediction import render_batch_prediction_page
from src.views.data_quality import render_data_quality_page
from src.views.dataset_explorer import render_dataset_explorer_page
from src.views.fairness_analysis import render_fairness_analysis_page
from src.views.landing_page import render_landing_page
from src.views.model_management import render_model_management_page
from src.views.model_monitoring import render_model_monitoring_page
from src.views.model_performance import render_model_analytics_page
from src.views.overview import render_overview_page
from src.views.policy_simulator import render_policy_simulator_page
from src.views.prediction import render_prediction_page
from src.views.prediction_history_view import render_prediction_history_page
from src.views.reports import render_reports_page
from src.views.settings import render_settings_page
from src.views.what_if_simulator import render_what_if_simulator_page

# Master navigation items list
NAV_SECTIONS: list[dict[str, str]] = [
    {"name": "Project Introduction", "icon": "ShieldCheck", "subtitle": "Executive Overview, Workflow Architecture & Model Foundations"},
    {"name": "Overview", "icon": "LayoutDashboard", "subtitle": "Portfolio Snapshot & Macro KPIs (UCI Credit Card Clients)"},
    {"name": "Dataset Explorer", "icon": "Users", "subtitle": "Interactive Dataset Profiling, Variable Dictionary & Filterable Grid"},
    {"name": "Credit Risk Prediction", "icon": "ShieldCheck", "subtitle": "Underwriting Simulator, FICO Proxy & Explainable AI (SHAP)"},
    {"name": "What-If Simulator", "icon": "RefreshCw", "subtitle": "Interactive Scenario Analysis & Financial Variable Sensitivity"},
    {"name": "Batch Prediction", "icon": "Upload", "subtitle": "Bulk Portfolio Risk Scoring, Validation & CSV Export"},
    {"name": "Model Comparison Arena", "icon": "ChartNoAxesCombined", "subtitle": "Leaderboard, Multi-Classifier ROC/PR Curves & Trade-offs"},
    {"name": "Model Management", "icon": "Cpu", "subtitle": "Train, Retrain, Inspect Persisted Pipelines & Fairness Toggle"},
    {"name": "Data Quality Center", "icon": "Activity", "subtitle": "Missingness, Duplicate Audit, Outliers & Data Health Score"},
    {"name": "Fairness Analysis", "icon": "ShieldCheck", "subtitle": "Responsible AI Audit Across Gender, Education & Age Subgroups"},
    {"name": "Model Monitoring", "icon": "Gauge", "subtitle": "Population Stability Index (PSI) & Dataset Drift Center"},
    {"name": "Credit Policy Simulator", "icon": "Settings", "subtitle": "Calibrate Operational Lending Thresholds & Confusion Shift"},
    {"name": "Prediction History", "icon": "FileText", "subtitle": "Searchable Local SQLite Audit Log of Scored Applicants"},
    {"name": "AI Data Analyst", "icon": "UsersRound", "subtitle": "Local Data-Aware Conversational Intelligence Assistant"},
    {"name": "Reports & Governance", "icon": "FileText", "subtitle": "Executive Governance Reporting with Formal PDF & CSV Exports"},
    {"name": "Settings", "icon": "Settings", "subtitle": "Application Configuration, Dataset Architecture & Governance Disclosures"},
]

NAV_NAMES = [s["name"] for s in NAV_SECTIONS]
ICON_MAP = {s["name"]: s["icon"] for s in NAV_SECTIONS}
SUBTITLE_MAP = {s["name"]: s["subtitle"] for s in NAV_SECTIONS}


def main() -> None:
    st.set_page_config(
        page_title="CredSight AI — Credit Scoring & Risk Analysis",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    model_trained = is_model_trained()
    artifacts = load_model_metrics()
    meta = load_saved_metadata()

    # Default to Project Introduction if no selection is made yet
    if "credsight_master_nav" not in st.session_state:
        st.session_state["credsight_master_nav"] = "Project Introduction"

    with st.sidebar:
        # Platform Branding
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <div class="sidebar-brand-icon">
                    {get_icon_svg("ShieldCheck", size=20, color="#FFFFFF")}
                </div>
                <div class="sidebar-brand-text">
                    <h2>CredSight AI</h2>
                    <p>Credit Risk Intelligence Platform</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation Menu",
            options=NAV_NAMES,
            key="credsight_master_nav",
        )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

        # Operational status card
        if model_trained and artifacts:
            champ = artifacts.get("champion_model", "Gradient Boosting")
            st.markdown(
                f"""
                <div class="sidebar-status-card">
                    <div style="display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.35rem; color: #10B981;">
                        {get_icon_svg("CheckCircle", size=14, color="#10B981")}
                        <strong style="color: #F3F4F6;">Active ML Pipeline</strong>
                    </div>
                    <div>Champion: <span style="color: #10B981; font-weight: 600;">{champ}</span></div>
                    <div>UCI Dataset: 30,000 Records</div>
                    <div>Fairness: {'Demographics Excluded' if artifacts.get('demographics_excluded') else 'Standard'}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="sidebar-status-card">
                    <div style="display: flex; align-items: center; gap: 0.45rem; margin-bottom: 0.35rem; color: #F59E0B;">
                        {get_icon_svg("AlertCircle", size=14, color="#F59E0B")}
                        <strong style="color: #F3F4F6;">Dataset Loaded</strong>
                    </div>
                    <div>UCI Dataset connected.</div>
                    <div style="margin-top: 0.35rem;">Go to <strong>Model Management</strong> to train models.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Route page content
    if selected_page == "Project Introduction":
        render_landing_page()
    else:
        active_icon = ICON_MAP.get(selected_page, "LayoutDashboard")
        active_subtitle = SUBTITLE_MAP.get(selected_page, "Credit Risk Assessment")

        render_page_header(
            title="CredSight AI — Credit Scoring & Risk Analysis",
            subtitle=active_subtitle,
            icon_name=active_icon,
            is_live=model_trained,
            badge_text="Active ML • UCI ID 350" if model_trained else "Dataset Connected",
        )

        if selected_page == "Overview":
            render_overview_page()
        elif selected_page == "Dataset Explorer":
            render_dataset_explorer_page()
        elif selected_page == "Credit Risk Prediction":
            render_prediction_page()
        elif selected_page == "What-If Simulator":
            render_what_if_simulator_page()
        elif selected_page == "Batch Prediction":
            render_batch_prediction_page()
        elif selected_page == "Model Comparison Arena":
            render_model_analytics_page()
        elif selected_page == "Model Management":
            render_model_management_page()
        elif selected_page == "Data Quality Center":
            render_data_quality_page()
        elif selected_page == "Fairness Analysis":
            render_fairness_analysis_page()
        elif selected_page == "Model Monitoring":
            render_model_monitoring_page()
        elif selected_page == "Credit Policy Simulator":
            render_policy_simulator_page()
        elif selected_page == "Prediction History":
            render_prediction_history_page()
        elif selected_page == "AI Data Analyst":
            render_ai_analyst_page()
        elif selected_page == "Reports & Governance":
            render_reports_page()
        elif selected_page == "Settings":
            render_settings_page()


if __name__ == "__main__":
    main()
