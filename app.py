"""
RAG-Bench India: Empirical Benchmark & Adaptive Recommender System.
Modular Application Entry Point & Dispatcher.

Inventors: Prof. Kavitha U, Shaik Abdul Latif, Sharaj G S, Vishal Priya Ranjan S, Karthik M
Applicant: New Horizon College of Engineering, Bangalore
Patent: Indian Patent Act Form 2 Complete Specification (Claims 1–4)
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from ui.styles import inject_styles
from ui.components import render_header, render_sidebar_badges
from ui.pages import (
    render_leaderboard_page,
    render_statistics_page,
    render_live_rag_page,
    render_recommender_page,
    render_architecture_patent_page,
)

# -----------------------------------------------------------------------------
# 1. Streamlit Application Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG-Bench India | Empirical Evaluation Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)

def main():
    # 2. Inject Dark Academic Theme Styles
    inject_styles()

    # 3. Typographic Header & Minimalist Sidebar Badges
    render_header()
    render_sidebar_badges()

    # 4. Top-Level Segmented Control Navigation
    PAGES = [
        "Benchmark Leaderboard",
        "Statistical Analysis",
        "Live RAG & Verification",
        "ML Recommender",
        "Architecture & Patent",
    ]

    target_page = st.session_state.pop("nav_page", None) or st.session_state.pop("nav_target", None)
    if "current_nav_page" not in st.session_state:
        st.session_state["current_nav_page"] = PAGES[0]
    if target_page and target_page in PAGES:
        st.session_state["current_nav_page"] = target_page

    default_page = st.session_state.get("current_nav_page", PAGES[0])
    default_idx = PAGES.index(default_page) if default_page in PAGES else 0

    if hasattr(st, "segmented_control"):
        selected_page = st.segmented_control(
            "Navigation",
            PAGES,
            default=default_page,
            label_visibility="collapsed",
            key=f"nav_seg_{default_page}",
        )
    else:
        selected_page = st.radio(
            "Navigation",
            PAGES,
            index=default_idx,
            horizontal=True,
            label_visibility="collapsed",
            key=f"nav_radio_{default_page}",
        )

    if not selected_page:
        selected_page = default_page
    st.session_state["current_nav_page"] = selected_page

    st.markdown('<div style="margin-bottom: 1.25rem;"></div>', unsafe_allow_html=True)

    # 5. Modular Page Dispatcher
    if selected_page == "Benchmark Leaderboard":
        render_leaderboard_page()
    elif selected_page == "Statistical Analysis":
        render_statistics_page()
    elif selected_page == "Live RAG & Verification":
        render_live_rag_page()
    elif selected_page == "ML Recommender":
        render_recommender_page()
    elif selected_page == "Architecture & Patent":
        render_architecture_patent_page()


# -----------------------------------------------------------------------------
# 6. Direct CLI Execution Guard & Rerouter
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        is_streamlit = get_script_run_ctx() is not None
    except Exception:
        is_streamlit = False

    if is_streamlit:
        main()
    else:
        import subprocess
        cmd = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        print(f"Rerouting 'python app.py' to Streamlit runtime:\n{' '.join(cmd)}")
        try:
            subprocess.run(cmd)
        except KeyboardInterrupt:
            print("\nStreamlit server terminated cleanly.")
else:
    main()

