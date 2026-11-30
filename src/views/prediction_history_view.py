"""Prediction History Audit Center for CredSight AI.

Provides an audit log of past applicant evaluations stored in SQLite:
- Search by Customer ID or Prediction ID
- Filter by Risk Tier
- Export history to CSV
- Delete individual or all records
"""

from __future__ import annotations

import streamlit as st

from src.prediction_history import clear_prediction_history, delete_prediction, get_prediction_history
from src.styles import render_info_banner


def render_prediction_history_page() -> None:
    """Render the searchable prediction audit trail."""
    render_info_banner(
        "Prediction History & Audit Log (Local SQLite)",
        "Audit trail of applicant risk assessments, model timestamps, and underwriting decisions.",
        icon_name="FileText",
    )

    with st.container(border=True):
        col_s, col_f, col_act = st.columns([2, 1, 1])
        with col_s:
            search = st.text_input("Search Customer ID or Prediction ID", placeholder="e.g. CUS-APPLICANT or PRED-")
        with col_f:
            risk_sel = st.selectbox("Filter Risk Category", options=["All", "Low Risk", "Moderate Risk", "High Risk"])
        with col_act:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Clear Entire Audit Log", type="secondary", width='stretch'):
                clear_prediction_history()
                st.success("Audit history cleared.")
                st.rerun()

    history_df = get_prediction_history(search_term=search, risk_filter=risk_sel, limit=200)

    with st.container(border=True):
        st.markdown(f"**Found {len(history_df):,} historical prediction records:**")
        if not history_df.empty:
            st.dataframe(history_df, width='stretch', hide_index=True)

            csv_data = history_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Audit History (.csv)",
                data=csv_data,
                file_name="credsight_prediction_audit_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No prediction history recorded yet. Use the Credit Risk Prediction simulator to evaluate applicants.")
