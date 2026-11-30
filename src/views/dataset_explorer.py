"""Dataset Explorer page for CredSight AI.

Provides deep inspection of the UCI Default of Credit Card Clients dataset:
- Search, filter, column selection, pagination
- Missing value, duplicate, and data type audit
- Target distribution analysis and data quality profiling
- Data dictionary explaining real dataset fields
- Download cleaned dataset CSV
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import DATA_DICTIONARY, load_or_fetch_dataset, load_saved_metadata
from src.styles import render_info_banner, render_mock_banner


def render_dataset_explorer_page() -> None:
    """Render the comprehensive dataset exploration interface."""
    try:
        df, meta = load_or_fetch_dataset()
    except Exception as e:
        render_mock_banner("Dataset Unavailable", f"Error loading dataset: {e}")
        return

    render_info_banner(
        "UCI Credit Card Clients Data Explorer",
        f"Inspecting {len(df):,} rows and {len(df.columns)} variables from {meta.get('source', 'UCI Repository')}.",
        icon_name="Users",
    )

    tab_profile, tab_data, tab_dict = st.tabs(
        ["Dataset Profile & Quality", "Data Grid & Filters", "Data Dictionary"]
    )

    with tab_profile:
        # Overview quality indicators
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records", f"{meta['total_records']:,}")
        m2.metric("Total Features", f"{meta['total_features']}")
        m3.metric("Missing Values", f"{meta['missing_values_total']}")
        m4.metric("Duplicate Rows", f"{meta['duplicate_rows']}")

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

        col_left, col_right = st.columns([1, 1.25])
        with col_left:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                        Target Distribution & Imbalance
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                t_counts = df["default"].value_counts().reset_index()
                t_counts.columns = ["Target Value", "Account Count"]
                t_counts["Class Description"] = t_counts["Target Value"].map(
                    {0: "Non-Default (Paid)", 1: "Default"}
                )
                t_counts["Percentage"] = (t_counts["Account Count"] / len(df) * 100).round(2)
                st.dataframe(t_counts, width='stretch', hide_index=True)
                st.caption(
                    "Observed default rate is 22.12%. Because of this class imbalance, accuracy can be "
                    "misleading, necessitating ROC-AUC and F1-score evaluation."
                )

        with col_right:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                        Statistical Summary (Key Financials)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                summary_cols = ["limit_bal", "age", "bill_amt1", "pay_amt1"]
                st.dataframe(
                    df[summary_cols].describe().T[["mean", "std", "min", "50%", "max"]].round(1),
                    width='stretch',
                )

    with tab_data:
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.5, 1, 1])
            with f1:
                col_selection = st.multiselect(
                    "Select Columns to Display",
                    options=list(df.columns),
                    default=["limit_bal", "sex", "education", "age", "pay_1", "bill_amt1", "pay_amt1", "default"],
                )
            with f2:
                default_filter = st.selectbox(
                    "Filter by Target",
                    options=["All Accounts", "Non-Default (0)", "Default (1)"],
                )
            with f3:
                limit_filter = st.slider(
                    "Minimum Credit Limit (NT$)",
                    min_value=int(df["limit_bal"].min()),
                    max_value=int(df["limit_bal"].max()),
                    value=int(df["limit_bal"].min()),
                    step=50000,
                )

            filtered_df = df[df["limit_bal"] >= limit_filter]
            if default_filter == "Non-Default (0)":
                filtered_df = filtered_df[filtered_df["default"] == 0]
            elif default_filter == "Default (1)":
                filtered_df = filtered_df[filtered_df["default"] == 1]

            display_cols = col_selection if col_selection else list(df.columns)

            # Pagination
            page_size = 20
            total_pages = max(1, (len(filtered_df) - 1) // page_size + 1)
            p_col1, p_col2 = st.columns([1, 4])
            with p_col1:
                page_idx = st.number_input("Page", min_value=1, max_value=total_pages, value=1)
            with p_col2:
                st.write(f"Showing page {page_idx} of {total_pages} ({len(filtered_df):,} matching rows)")

            start_idx = (page_idx - 1) * page_size
            end_idx = start_idx + page_size
            st.dataframe(filtered_df[display_cols].iloc[start_idx:end_idx], width='stretch')

            csv_data = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered Dataset (.csv)",
                data=csv_data,
                file_name="uci_credit_card_filtered.csv",
                mime="text/csv",
            )

    with tab_dict:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 0.95rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    UCI Default of Credit Card Clients — Data Dictionary
                </div>
                """,
                unsafe_allow_html=True,
            )
            dict_rows = [
                {
                    "Variable": var,
                    "Attribute Label": info["label"],
                    "Type": info["type"],
                    "Official Description": info["description"],
                }
                for var, info in DATA_DICTIONARY.items()
            ]
            st.dataframe(pd.DataFrame(dict_rows), width='stretch', hide_index=True)
