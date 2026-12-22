"""
UI Styles & Design System for RAG-Bench India.
Cohesive Dark Slate Palette matching modern publication-grade research apps.
"""
import streamlit as st

CSS = """
<style>
    :root {
        --bg-slate-900: #0F172A;
        --bg-slate-800: #1E293B;
        --border-slate-700: #334155;
        --text-slate-100: #F8FAFC;
        --text-slate-300: #CBD5E1;
        --text-slate-400: #94A3B8;
        --accent-blue: #3B82F6;
        --accent-sky: #38BDF8;
        --accent-green: #10B981;
        --accent-amber: #F59E0B;
    }

    .stApp {
        background-color: #0F172A;
        color: #E2E8F0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Header Styling */
    .header-container {
        padding: 0.25rem 0 1.25rem 0;
        border-bottom: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }
    .header-sub {
        font-size: 0.92rem;
        color: #94A3B8;
        margin-top: 0.35rem;
        font-weight: 400;
        letter-spacing: 0.015em;
    }

    /* Modern Segmented Navigation */
    div[data-testid="stSegmentedControl"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 4px !important;
        margin-bottom: 1.75rem !important;
    }
    div[data-testid="stSegmentedControl"] button {
        border-radius: 6px !important;
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.45rem 1.05rem !important;
        border: none !important;
        transition: all 0.15s ease-in-out !important;
    }
    div[data-testid="stSegmentedControl"] button[aria-checked="true"] {
        background-color: #3B82F6 !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.3) !important;
    }

    /* Metric Cards - Truncation Fix */
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.25);
    }
    div[data-testid="stMetric"] label {
        font-size: 0.76rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8 !important;
        font-weight: 600;
        white-space: normal !important;
        word-break: break-word !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.18rem !important;
        font-weight: 700;
        color: #F8FAFC !important;
        letter-spacing: -0.02em;
        white-space: normal !important;
        word-break: break-word !important;
        line-height: 1.3 !important;
    }

    /* Card Containers */
    .dark-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }
    .dark-card-header {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 0.4rem;
    }
    .dark-card-title {
        font-size: 1.15rem;
        font-weight: 600;
        color: #F8FAFC;
        margin-bottom: 0.5rem;
    }
    .dark-card-body {
        font-size: 0.92rem;
        color: #CBD5E1;
        line-height: 1.55;
    }

    /* Badges */
    .badge-supported {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.3);
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-unsupported {
        background-color: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.3);
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-neutral {
        background-color: #334155;
        color: #CBD5E1;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.74rem;
        font-weight: 500;
    }

    /* Section Typography */
    .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.015em;
        margin: 1.5rem 0 0.5rem 0;
    }
    .section-caption {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-bottom: 1.25rem;
        line-height: 1.5;
    }

    /* Table styling */
    div[data-testid="stDataFrame"] {
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
    }
</style>
"""


def inject_styles():
    """Inject custom dark CSS styles into the Streamlit application."""
    st.markdown(CSS, unsafe_allow_html=True)
