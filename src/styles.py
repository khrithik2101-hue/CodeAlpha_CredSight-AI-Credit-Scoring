"""Centralized design system for CredSight AI – Financial Analytics Platform.

Dark Graphite + Charcoal + Emerald Palette:
- Main background: #111318
- Sidebar background: #15171C
- Primary card background: #1B1D23
- Secondary card background: #22252C
- Borders: #30333B
- Primary accent: #10B981 (Emerald)
- Secondary accent: #34D399 (Mint / Light Emerald)
- Positive indicators: #10B981
- Warning indicators: #F59E0B
- High-risk indicators: #EF4444
- Main text: #F3F4F6
- Secondary text: #9CA3AF
- Muted text: #6B7280
"""

from __future__ import annotations

import html
import streamlit as st

from src.icons import get_icon_svg


def inject_custom_css() -> None:
    """Inject centralized dark graphite and emerald fintech CSS styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

        /* Global typography & resets */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #F3F4F6;
        }

        .stApp {
            background-color: #111318;
        }

        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3.5rem;
            max-width: 1400px;
        }

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #15171C !important;
            border-right: 1px solid #30333B !important;
        }

        section[data-testid="stSidebar"] .stRadio > label {
            display: none;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.3rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: #1B1D23;
            border: 1px solid #30333B;
            border-radius: 8px;
            padding: 0.6rem 0.85rem;
            color: #9CA3AF;
            font-size: 0.85rem;
            font-weight: 500;
            transition: all 0.2s ease;
            cursor: pointer;
            margin-bottom: 0.2rem;
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(16, 185, 129, 0.08);
            border-color: rgba(16, 185, 129, 0.35);
            color: #F3F4F6;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: rgba(16, 185, 129, 0.14) !important;
            border-color: #10B981 !important;
            color: #10B981 !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 8px rgba(16, 185, 129, 0.15);
        }

        /* Streamlit Containers & Cards */
        div[data-testid="stContainer"][border="true"],
        div[data-testid="stForm"] {
            background-color: #1B1D23 !important;
            border: 1px solid #30333B !important;
            border-radius: 12px !important;
            padding: 1.25rem !important;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }

        /* Form Inputs & Selects */
        .stTextInput > div > div > input,
        .stNumberInput > div > div > input,
        .stSelectbox > div > div {
            background-color: #22252C !important;
            border: 1px solid #30333B !important;
            border-radius: 8px !important;
            color: #F3F4F6 !important;
            font-size: 0.88rem !important;
        }

        .stTextInput > div > div > input:focus,
        .stNumberInput > div > div > input:focus {
            border-color: #10B981 !important;
            box-shadow: 0 0 0 1px #10B981 !important;
        }

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            letter-spacing: 0.01em !important;
            transition: all 0.2s ease !important;
            border: 1px solid #30333B !important;
        }

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        button[data-testid="baseButton-primary"] {
            background: #10B981 !important;
            color: #FFFFFF !important;
            border: 1px solid #059669 !important;
            box-shadow: 0 2px 10px rgba(16, 185, 129, 0.25) !important;
        }

        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        button[data-testid="baseButton-primary"]:hover {
            background: #059669 !important;
            box-shadow: 0 4px 14px rgba(16, 185, 129, 0.35) !important;
            transform: translateY(-1px);
        }

        .stButton > button[kind="secondary"],
        .stDownloadButton > button[kind="secondary"] {
            background: #1B1D23 !important;
            color: #F3F4F6 !important;
            border: 1px solid #30333B !important;
        }

        .stButton > button[kind="secondary"]:hover,
        .stDownloadButton > button[kind="secondary"]:hover {
            background: #22252C !important;
            border-color: #4B5563 !important;
            color: #FFFFFF !important;
        }

        /* Streamlit Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background-color: transparent;
            gap: 0.5rem;
            border-bottom: 1px solid #30333B;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: transparent !important;
            color: #9CA3AF !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 0.6rem 1.1rem !important;
            font-weight: 600 !important;
            border: none !important;
        }

        .stTabs [aria-selected="true"] {
            color: #F3F4F6 !important;
            border-bottom: 2px solid #10B981 !important;
            background: rgba(16, 185, 129, 0.08) !important;
        }

        /* Dataframe polish */
        div[data-testid="stDataFrame"] {
            background-color: #1B1D23;
            border: 1px solid #30333B;
            border-radius: 10px;
            overflow: hidden;
        }

        /* Custom Header Bar */
        .fintech-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            background: linear-gradient(135deg, #1B1D23 0%, #15171C 100%);
            border: 1px solid #30333B;
            border-radius: 14px;
            padding: 1.35rem 1.65rem;
            margin-bottom: 1.5rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.3);
        }

        .fintech-header-title-wrap {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }

        .fintech-header-icon {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.3);
            color: #10B981;
        }

        .fintech-header h1 {
            margin: 0;
            font-size: 1.4rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F3F4F6;
        }

        .fintech-header p {
            margin: 0.2rem 0 0 0;
            font-size: 0.85rem;
            color: #9CA3AF;
        }

        .fintech-header-actions {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        /* Status Badges */
        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 9999px;
            padding: 0.35rem 0.85rem;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }

        .status-badge.live {
            background: rgba(16, 185, 129, 0.12);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }

        .status-badge.mock {
            background: rgba(245, 158, 11, 0.12);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.3);
        }

        /* KPI Metric Cards */
        .kpi-card {
            background: #1B1D23;
            border: 1px solid #30333B;
            border-radius: 12px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.2);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 100%;
            transition: transform 0.2s ease, border-color 0.2s ease;
        }

        .kpi-card:hover {
            border-color: rgba(16, 185, 129, 0.4);
            transform: translateY(-2px);
        }

        .kpi-top-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.6rem;
        }

        .kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            color: #9CA3AF;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .kpi-icon-box {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 32px;
            height: 32px;
            border-radius: 8px;
            background: #22252C;
            border: 1px solid #30333B;
        }

        .kpi-icon-box.emerald { background: rgba(16, 185, 129, 0.12); color: #10B981; border-color: rgba(16, 185, 129, 0.25); }
        .kpi-icon-box.amber   { background: rgba(245, 158, 11, 0.12); color: #F59E0B; border-color: rgba(245, 158, 11, 0.25); }
        .kpi-icon-box.crimson { background: rgba(239, 68, 68, 0.12);  color: #EF4444; border-color: rgba(239, 68, 68, 0.25); }
        .kpi-icon-box.neutral { background: rgba(156, 163, 175, 0.12); color: #9CA3AF; border-color: rgba(156, 163, 175, 0.25); }

        .kpi-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #F3F4F6;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }

        .kpi-sub {
            font-size: 0.78rem;
            color: #6B7280;
            margin-top: 0.4rem;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }

        /* Subtle Banners */
        .fintech-banner {
            display: flex;
            align-items: flex-start;
            gap: 0.75rem;
            border-radius: 10px;
            padding: 0.85rem 1.15rem;
            font-size: 0.85rem;
            line-height: 1.45;
            margin-bottom: 1.25rem;
            border: 1px solid #30333B;
        }

        .fintech-banner.info {
            background: rgba(16, 185, 129, 0.06);
            border-color: rgba(16, 185, 129, 0.25);
            color: #D1FAE5;
        }

        .fintech-banner.warning {
            background: rgba(245, 158, 11, 0.08);
            border-color: rgba(245, 158, 11, 0.25);
            color: #FEF3C7;
        }

        /* Risk Pill Badges */
        .risk-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.3rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        .risk-pill.low {
            background: rgba(16, 185, 129, 0.12);
            color: #10B981;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }

        .risk-pill.medium {
            background: rgba(245, 158, 11, 0.12);
            color: #F59E0B;
            border: 1px solid rgba(245, 158, 11, 0.35);
        }

        .risk-pill.high {
            background: rgba(239, 68, 68, 0.12);
            color: #EF4444;
            border: 1px solid rgba(239, 68, 68, 0.35);
        }

        /* Sidebar Branding Box */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.25rem 0 0.85rem 0;
            border-bottom: 1px solid #30333B;
            margin-bottom: 0.85rem;
        }

        .sidebar-brand-icon {
            display: flex;
            align-items: center;
            justify-content: center;
            width: 36px;
            height: 36px;
            border-radius: 8px;
            background: #10B981;
            color: #FFFFFF;
            box-shadow: 0 2px 8px rgba(16, 185, 129, 0.3);
        }

        .sidebar-brand-text h2 {
            margin: 0;
            font-size: 1.05rem;
            font-weight: 700;
            color: #F3F4F6;
            letter-spacing: -0.01em;
        }

        .sidebar-brand-text p {
            margin: 0;
            font-size: 0.72rem;
            color: #9CA3AF;
        }

        .sidebar-status-card {
            background: #1B1D23;
            border: 1px solid #30333B;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-top: 1rem;
            font-size: 0.78rem;
            line-height: 1.5;
            color: #9CA3AF;
        }

        .sidebar-status-card strong {
            color: #F3F4F6;
            font-size: 0.8rem;
        }

        /* SVG Lucide Icon inline */
        .lucide-icon {
            vertical-align: middle;
            display: inline-block;
            flex-shrink: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    icon_name: str = "LayoutDashboard",
    is_live: bool = False,
    badge_text: str | None = None,
) -> None:
    """Render modern fintech header bar with Lucide icon and status pill."""
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    icon_svg = get_icon_svg(icon_name, size=22, color="#10B981")

    status_class = "live" if is_live else "mock"
    status_icon = get_icon_svg("ShieldCheck" if is_live else "AlertCircle", size=13)
    default_text = "Live ML Active" if is_live else "Dataset Connected"
    pill_label = html.escape(badge_text) if badge_text else default_text

    st.markdown(
        f"""
        <div class="fintech-header">
            <div class="fintech-header-title-wrap">
                <div class="fintech-header-icon">
                    {icon_svg}
                </div>
                <div>
                    <h1>{safe_title}</h1>
                    <p>{safe_subtitle}</p>
                </div>
            </div>
            <div class="fintech-header-actions">
                <div class="status-badge {status_class}">
                    {status_icon}
                    <span>{pill_label}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_banner(title: str, message: str, icon_name: str = "Info") -> None:
    """Render a clean information notification banner."""
    icon_svg = get_icon_svg(icon_name, size=18, color="#10B981")
    st.markdown(
        f"""
        <div class="fintech-banner info">
            <div>{icon_svg}</div>
            <div>
                <strong style="color: #F3F4F6;">{html.escape(title)}:</strong> {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mock_banner(title: str, message: str) -> None:
    """Render a warning banner for preview/mock data states."""
    icon_svg = get_icon_svg("AlertCircle", size=18, color="#F59E0B")
    st.markdown(
        f"""
        <div class="fintech-banner warning">
            <div>{icon_svg}</div>
            <div>
                <strong style="color: #F59E0B;">{html.escape(title)}:</strong> {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str,
    icon_name: str = "Activity",
    accent: str = "emerald",
) -> None:
    """Render a refined fintech KPI metric card with Lucide icon."""
    color_map = {
        "emerald": "#10B981",
        "amber": "#F59E0B",
        "crimson": "#EF4444",
        "neutral": "#9CA3AF",
    }
    icon_color = color_map.get(accent, "#10B981")
    icon_svg = get_icon_svg(icon_name, size=16, color=icon_color)

    st.markdown(
        f"""
        <div class="kpi-card">
            <div>
                <div class="kpi-top-row">
                    <span class="kpi-label">{html.escape(label)}</span>
                    <div class="kpi-icon-box {html.escape(accent)}">{icon_svg}</div>
                </div>
                <div class="kpi-value">{html.escape(value)}</div>
            </div>
            <div class="kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
