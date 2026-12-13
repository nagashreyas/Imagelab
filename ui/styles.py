"""Production-grade dark workbench design system for ImageLab."""

from __future__ import annotations

import streamlit as st


def inject_studio_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Base Workbench Surface & Typography */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            -webkit-font-smoothing: antialiased;
        }
        .stApp {
            background-color: #0d1117;
            color: #e6edf3;
        }
        .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #0d1117; }
        ::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }

        /* Sidebar Navigation */
        section[data-testid="stSidebar"] {
            background-color: #090c10 !important;
            border-right: 1px solid #21262d !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            padding: 0.4rem 0.65rem;
            border-radius: 6px;
            margin-bottom: 0.1rem;
            border: 1px solid transparent;
            transition: background-color 0.12s ease;
            cursor: pointer;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #161b22;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #161b22;
            border-color: #30363d;
            box-shadow: inset 2px 0 0 #2f81f7;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #f0f6fc !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 0.855rem !important;
            color: #8b949e !important;
        }

        /* Sidebar Brand */
        .brand-box {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.5rem 0.55rem;
            border-bottom: 1px solid #21262d;
            margin-bottom: 0.75rem;
        }
        .brand-icon {
            width: 28px;
            height: 28px;
            border-radius: 6px;
            background: #161b22;
            border: 1px solid #30363d;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .brand-title {
            font-size: 0.92rem;
            font-weight: 600;
            color: #f0f6fc;
            letter-spacing: -0.01em;
            line-height: 1.2;
        }
        .brand-sub {
            font-size: 0.71rem;
            color: #7d8590;
            line-height: 1.2;
        }

        /* Page Header */
        .studio-page-head {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.75rem;
            padding-bottom: 0.75rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid #21262d;
        }
        .studio-page-title {
            font-size: 1.25rem;
            font-weight: 600;
            color: #f0f6fc;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .studio-page-desc {
            font-size: 0.84rem;
            color: #8b949e;
            margin: 0.18rem 0 0 0;
        }
        .status-chip {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            background: #161b22;
            border: 1px solid #30363d;
            color: #8b949e;
            border-radius: 6px;
            padding: 0.2rem 0.6rem;
            font-size: 0.73rem;
            white-space: nowrap;
        }

        /* Structural Panels (restrained 1px borders, no heavy shadows) */
        .panel-box {
            background: #131922;
            border: 1px solid #21262d;
            border-radius: 8px;
            padding: 0.9rem 1rem;
        }
        .mode-row {
            padding: 0.65rem 0;
            border-bottom: 1px solid #21262d;
        }
        .mode-row:last-child {
            border-bottom: none;
        }
        .mode-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #f0f6fc;
        }
        .mode-desc {
            font-size: 0.81rem;
            color: #8b949e;
            margin-top: 0.15rem;
        }

        /* Technical Reference List */
        .ref-list {
            display: flex;
            flex-direction: column;
            gap: 0.55rem;
        }
        .ref-item {
            display: grid;
            grid-template-columns: 140px 1fr;
            gap: 0.75rem;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid #21262d;
            font-size: 0.83rem;
        }
        .ref-item:last-child {
            border-bottom: none;
            padding-bottom: 0;
        }
        .ref-key {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #7d8590;
        }
        .ref-val {
            color: #c9d1d9;
            line-height: 1.45;
        }
        .edu-formula {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            background: #0d1117;
            border: 1px solid #30363d;
            color: #79c0ff;
            padding: 0.18rem 0.45rem;
            border-radius: 4px;
            font-size: 0.8rem;
            display: inline-block;
        }

        /* Image Viewport Frames */
        .canvas-label-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: #161b22;
            border: 1px solid #30363d;
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            padding: 0.36rem 0.7rem;
            font-size: 0.71rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #8b949e;
        }
        .canvas-badge-orig {
            color: #8b949e;
        }
        .canvas-badge-proc {
            color: #e6edf3;
        }
        .canvas-viewport {
            background: #090c10;
            border: 1px solid #30363d;
            border-radius: 0 0 6px 6px;
            padding: 0.5rem;
            overflow: auto;
            text-align: center;
        }

        /* Upload Dropzone */
        div[data-testid="stFileUploader"] section {
            background: #131922 !important;
            border: 1px dashed #30363d !important;
            border-radius: 8px !important;
            padding: 1.1rem !important;
        }
        div[data-testid="stFileUploader"] section:hover {
            border-color: #2f81f7 !important;
        }

        /* Buttons */
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 6px !important;
            font-weight: 500 !important;
            font-size: 0.84rem !important;
        }

        /* Metrics & Expanders */
        div[data-testid="stMetric"] {
            background: #131922;
            border: 1px solid #21262d;
            border-radius: 6px;
            padding: 0.55rem 0.75rem;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.05rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: break-word !important;
            line-height: 1.3 !important;
        }
        div[data-testid="stMetricLabel"] p {
            white-space: normal !important;
            overflow: visible !important;
        }
        details {
            background: #131922 !important;
            border: 1px solid #21262d !important;
            border-radius: 6px !important;
        }

        /* Status Note */
        .insight-strip {
            background: #131922;
            border: 1px solid #21262d;
            border-left: 2px solid #2f81f7;
            border-radius: 6px;
            padding: 0.55rem 0.85rem;
            font-size: 0.83rem;
            color: #c9d1d9;
            line-height: 1.45;
        }

        @media (max-width: 768px) {
            .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
            .ref-item { grid-template-columns: 1fr; gap: 0.2rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-icon">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#e6edf3" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="3" width="18" height="18" rx="3"/>
                    <circle cx="8.5" cy="8.5" r="1.5"/>
                    <path d="M21 15l-5-5L5 21"/>
                </svg>
            </div>
            <div>
                <div class="brand-title">ImageLab</div>
                <div class="brand-sub">Image Processing Workbench</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, description: str, badge_text: str = "Ready") -> None:
    st.markdown(
        f"""
        <div class="studio-page-head">
            <div>
                <h1 class="studio-page-title">{title}</h1>
                <p class="studio-page-desc">{description}</p>
            </div>
            <div class="status-chip">{badge_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stat_card(label: str, value: str, hint: str) -> None:
    st.markdown(
        f"""
        <div class="panel-box">
            <div class="ref-key">{label}</div>
            <div style="font-size:1.25rem; font-weight:600; color:#f0f6fc; margin-top:0.2rem;">{value}</div>
            <div style="font-size:0.76rem; color:#8b949e; margin-top:0.15rem;">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_takeaway(title: str, body: str) -> None:
    """Render an analytical takeaway strip."""
    st.markdown(
        f'<div class="insight-strip"><b>{title}:</b> {body}</div>',
        unsafe_allow_html=True,
    )
