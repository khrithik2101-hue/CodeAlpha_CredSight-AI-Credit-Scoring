"""Customer Data explorer page supporting live dataset filtering and summary insights."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.icons import get_icon_svg
from src.styles import render_info_banner, render_mock_banner


def render_customer_data_page(df: pd.DataFrame, is_live: bool = False) -> None:
    """Render filterable customer portfolio table."""
    if is_live:
        render_info_banner(
            "Customer Portfolio Registry",
            f"Querying {len(df):,} customer records across risk brackets and employment segments.",
            icon_name="Users",
        )
    else:
        render_mock_banner(
            "Portfolio Explorer (Preview)",
            "Browsing customer records. Filter by risk tier, employment, or search by ID.",
        )

    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.1, 1.2, 1.1, 1.1])
        with f1:
            selected_risks = st.multiselect(
                "Risk Tier",
                options=["Low Risk", "Medium Risk", "High Risk"],
                default=["Low Risk", "Medium Risk", "High Risk"],
            )
        with f2:
            emp_options = sorted(df["Employment Status"].unique().tolist())
            selected_emp = st.multiselect(
                "Employment Status",
                options=emp_options,
                default=emp_options,
            )
        with f3:
            if "Home Ownership" in df.columns:
                home_options = sorted(df["Home Ownership"].unique().tolist())
                selected_home = st.multiselect(
                    "Home Ownership",
                    options=home_options,
                    default=home_options,
                )
            else:
                selected_home = None
        with f4:
            search_id = st.text_input(
                "Search Customer ID",
                placeholder="e.g. CUS-10015",
            ).strip()

    filtered = df[
        df["Risk Category"].isin(selected_risks)
        & df["Employment Status"].isin(selected_emp)
    ]
    if selected_home is not None and "Home Ownership" in filtered.columns:
        filtered = filtered[filtered["Home Ownership"].isin(selected_home)]
    if search_id:
        filtered = filtered[
            filtered["Customer ID"].str.contains(search_id, case=False, na=False)
        ]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Filtered Records", f"{len(filtered):,}")
    avg_income = int(filtered["Annual Income ($)"].mean()) if len(filtered) else 0
    s2.metric("Avg Annual Income", f"${avg_income:,}")
    avg_loan = int(filtered["Loan Amount ($)"].mean()) if len(filtered) else 0
    s3.metric("Avg Loan Request", f"${avg_loan:,}")
    if "Default Prob (%)" in filtered.columns and len(filtered):
        s4.metric("Avg Default Risk", f"{filtered['Default Prob (%)'].mean():.1f}%")
    else:
        avg_score = int(filtered["Credit Score"].mean()) if len(filtered) else 0
        s4.metric("Avg Credit Score", f"{avg_score}")

    with st.container(border=True):
        st.dataframe(filtered, width='stretch', hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Filtered Records (.csv)",
            data=csv_bytes,
            file_name="credit_portfolio_filtered.csv",
            mime="text/csv",
        )
