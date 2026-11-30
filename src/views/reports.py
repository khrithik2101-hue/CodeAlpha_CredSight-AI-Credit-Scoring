"""Executive and governance reports page with Markdown and PDF export."""

from __future__ import annotations

import streamlit as st

from src.data_loader import load_or_fetch_dataset, load_saved_metadata
from src.report_generator import generate_markdown_report, generate_pdf_report_bytes
from src.styles import render_info_banner, render_mock_banner
from src.train import load_model_metrics


def render_reports_page() -> None:
    """Render executive risk reports with PDF & Markdown download buttons."""
    artifacts = load_model_metrics()
    if not artifacts:
        render_mock_banner("No Training Artifacts", "Train models first to generate analytics reports.")
        return

    render_info_banner(
        "Executive Risk & Governance Reporting",
        "Generate formal credit risk evaluation reports with data quality audit, model benchmarks, and sample predictions.",
        icon_name="FileText",
    )

    col_preview, col_export = st.columns([1.5, 1])

    with col_export:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    Export Executive Reports
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Markdown export
            md_text = generate_markdown_report()
            st.download_button(
                label="Download Executive Report (.md)",
                data=md_text.encode("utf-8"),
                file_name="credsight_executive_report.md",
                mime="text/markdown",
                width='stretch',
            )

            # PDF export
            try:
                pdf_bytes = generate_pdf_report_bytes()
                st.download_button(
                    label="Download Formal PDF Report (.pdf)",
                    data=pdf_bytes,
                    file_name="credsight_executive_report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width='stretch',
                )
            except Exception as e:
                st.error(f"PDF generation error: {e}")

            # CSV cleaned data export
            df, _ = load_or_fetch_dataset()
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Cleaned Dataset (.csv)",
                data=csv_bytes,
                file_name="uci_credit_card_cleaned.csv",
                mime="text/csv",
                width='stretch',
            )

    with col_preview:
        with st.container(border=True):
            st.markdown(
                """
                <div style="font-size: 1.05rem; font-weight: 600; color: #F8FAFC; margin-bottom: 0.5rem;">
                    Report Preview
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(generate_markdown_report())
