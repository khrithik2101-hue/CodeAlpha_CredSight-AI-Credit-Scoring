"""Overview dashboard page powered by the real UCI Credit Card Default dataset."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.charts import RISK_COLORS, _apply_clean_layout
from src.data_loader import load_or_fetch_dataset, load_saved_metadata
from src.styles import render_info_banner, render_kpi_card, render_mock_banner
from src.train import load_model_metrics


def render_overview_page() -> None:
    """Render Overview page using real data loaded from dataset/processed/."""
    try:
        df, meta = load_or_fetch_dataset()
    except Exception as e:
        render_mock_banner("Dataset Not Loaded", f"Could not load UCI dataset: {e}")
        return

    artifacts = load_model_metrics()
    champ_model = artifacts.get("champion_model", "None") if artifacts else "Not Trained Yet"
    champ_auc = (
        artifacts["comparison_table"][0]["ROC-AUC"]
        if artifacts and artifacts.get("comparison_table")
        else None
    )

    total_records = len(df)
    defaults = int((df["default"] == 1).sum())
    non_defaults = int((df["default"] == 0).sum())
    default_rate = round((defaults / total_records) * 100, 2) if total_records else 0.0

    render_info_banner(
        "UCI Credit Card Default Portfolio Snapshot",
        f"Real dataset connected: {total_records:,} accounts from UCI Machine Learning Repository (ID: 350). "
        f"Champion Model: {champ_model} (ROC-AUC: {champ_auc if champ_auc else 'N/A'}).",
        icon_name="LayoutDashboard",
    )

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            label="Total Accounts",
            value=f"{total_records:,}",
            subtext="Validated credit client records",
            icon_name="UsersRound",
            accent="indigo",
        )
    with c2:
        render_kpi_card(
            label="Non-Defaulted Accounts",
            value=f"{non_defaults:,}",
            subtext=f"{100 - default_rate:.1f}% Good standing (Class 0)",
            icon_name="ShieldCheck",
            accent="emerald",
        )
    with c3:
        render_kpi_card(
            label="Defaulted Accounts",
            value=f"{defaults:,}",
            subtext=f"{default_rate:.1f}% In default (Class 1)",
            icon_name="ShieldAlert",
            accent="crimson",
        )
    with c4:
        avg_limit = int(df["limit_bal"].mean()) if "limit_bal" in df.columns else 0
        render_kpi_card(
            label="Average Credit Limit",
            value=f"NT$ {avg_limit:,}",
            subtext=f"Observed default rate: {default_rate}%",
            icon_name="Wallet",
            accent="sky",
        )

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    # Row 1: Target distribution donut and Credit Limit Distribution
    ch1, ch2 = st.columns([1, 1.35])
    with ch1:
        with st.container(border=True):
            pie_df = pd.DataFrame(
                {
                    "Status": ["Non-Default (0)", "Default (1)"],
                    "Count": [non_defaults, defaults],
                }
            )
            fig_pie = px.pie(
                pie_df,
                names="Status",
                values="Count",
                hole=0.62,
                color="Status",
                color_discrete_map={
                    "Non-Default (0)": "#10B981",
                    "Default (1)": "#EF4444",
                },
            )
            fig_pie.update_traces(
                textposition="outside",
                textinfo="percent+label",
                marker=dict(line=dict(color="#151E2F", width=2)),
            )
            fig_pie.update_layout(showlegend=False)
            _apply_clean_layout(fig_pie, "Default Class Distribution (~22.1% Imbalance)")
            st.plotly_chart(fig_pie, width='stretch')

    with ch2:
        with st.container(border=True):
            # Limit Bal distribution segmented by default status
            plot_df = df.sample(min(len(df), 4000), random_state=42).copy()
            plot_df["Outcome"] = plot_df["default"].map({0: "Non-Default", 1: "Default"})

            fig_hist = px.histogram(
                plot_df,
                x="limit_bal",
                color="Outcome",
                nbins=30,
                color_discrete_map={"Non-Default": "#10B981", "Default": "#EF4444"},
                barmode="stack",
            )
            fig_hist.update_xaxes(title="Credit Limit (NT$)", gridcolor="rgba(148, 163, 184, 0.10)")
            fig_hist.update_yaxes(title="Account Count", gridcolor="rgba(148, 163, 184, 0.10)")
            fig_hist.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            _apply_clean_layout(fig_hist, "Credit Limit Distribution by Outcome")
            st.plotly_chart(fig_hist, width='stretch')

    # Row 2: Repayment Delay (pay_1) and Age Distribution
    ch3, ch4 = st.columns(2)
    with ch3:
        with st.container(border=True):
            pay_counts = df.groupby(["pay_1", "default"]).size().reset_index(name="count")
            pay_counts["Outcome"] = pay_counts["default"].map({0: "Non-Default", 1: "Default"})
            fig_bar = px.bar(
                pay_counts,
                x="pay_1",
                y="count",
                color="Outcome",
                barmode="group",
                color_discrete_map={"Non-Default": "#10B981", "Default": "#EF4444"},
            )
            fig_bar.update_xaxes(
                title="September Repayment Status (pay_1: -1=Paid, 0=Revolving, 1+=Delay)",
                gridcolor="rgba(148, 163, 184, 0.10)",
            )
            fig_bar.update_yaxes(title="Account Count", gridcolor="rgba(148, 163, 184, 0.10)")
            fig_bar.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            _apply_clean_layout(fig_bar, "Repayment Delay Status vs. Default Outcome")
            st.plotly_chart(fig_bar, width='stretch')

    with ch4:
        with st.container(border=True):
            fig_age = px.histogram(
                plot_df,
                x="age",
                color="Outcome",
                nbins=25,
                color_discrete_map={"Non-Default": "#10B981", "Default": "#EF4444"},
                barmode="overlay",
                opacity=0.75,
            )
            fig_age.update_xaxes(title="Client Age (Years)", gridcolor="rgba(148, 163, 184, 0.10)")
            fig_age.update_yaxes(title="Account Count", gridcolor="rgba(148, 163, 184, 0.10)")
            fig_age.update_layout(legend=dict(orientation="h", y=1.12, x=0, title=dict(text="")))
            _apply_clean_layout(fig_age, "Age Distribution by Default Status")
            st.plotly_chart(fig_age, width='stretch')
