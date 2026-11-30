"""Settings and configuration page for CredSight AI."""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_saved_metadata
from src.styles import render_info_banner
from src.train import load_model_metrics


def render_settings_page() -> None:
    """Render application settings, dataset architecture, and system information."""
    meta = load_saved_metadata() or {}
    artifacts = load_model_metrics() or {}

    render_info_banner(
        "Application Configuration & Governance",
        "View active dataset connectivity, prediction thresholds, architecture, and Responsible AI guidelines.",
        icon_name="Settings",
    )

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    Active Dataset Configuration
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("**Primary Dataset:** UCI Default of Credit Card Clients (ID: 350)")
            st.write(f"**Records:** {meta.get('total_records', '30,000'):,}")
            st.write(f"**Source:** {meta.get('source', 'UCI Repository')}")
            st.write(f"**Last Sync:** {meta.get('last_loaded', 'Recent')}")

            st.markdown("---")
            st.markdown(
                """
                <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.35rem;">
                    Second Dataset Architecture (Statlog German Credit)
                </div>
                <div style="font-size: 0.8rem; color: #94A3B8;">
                    The dataset loader is architected to allow secondary dataset support (e.g. Statlog German Credit, UCI ID 144) 
                    via distinct standalone preprocessing and training modules. Because features differ from credit cards, 
                    cross-dataset contamination is strictly isolated.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with c2:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    Model Governance & Responsible AI
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(f"**Active Champion Model:** {artifacts.get('champion_model', 'Gradient Boosting')}")
            st.write(f"**Default Cutoff Threshold:** {artifacts.get('default_threshold', 0.50)}")
            st.write(f"**Demographics Excluded:** {artifacts.get('demographics_excluded', False)}")

            st.markdown(
                """
                <div style="background: rgba(245, 158, 11, 0.08); border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 8px; padding: 0.75rem; margin-top: 0.75rem;">
                    <strong style="color: #FBBF24; font-size: 0.82rem;">Responsible AI Disclaimer:</strong><br/>
                    <span style="font-size: 0.78rem; color: #CBD5E1;">
                    This application is an educational machine learning project. Predictions are estimates based on 
                    historical dataset patterns and should not be used as the sole basis for real financial, lending, 
                    or credit decisions.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            """
            <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                System & Environment Information
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("• **Application Version:** CredSight AI v2.0 (Full UCI ML Pipeline Integration)")
        st.write("• **Tech Stack:** Python 3.14, Streamlit, Scikit-Learn, Plotly, ReportLab, ucimlrepo")
        st.write("• **Project:** CodeAlpha Machine Learning Internship Submission")
