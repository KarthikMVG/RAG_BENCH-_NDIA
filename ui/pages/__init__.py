"""
UI Pages for RAG-Bench India.
"""
from ui.pages.leaderboard import render_leaderboard_page
from ui.pages.statistics import render_statistics_page
from ui.pages.live_rag import render_live_rag_page
from ui.pages.recommender_view import render_recommender_page
from ui.pages.architecture_patent import render_architecture_patent_page

__all__ = [
    "render_leaderboard_page",
    "render_statistics_page",
    "render_live_rag_page",
    "render_recommender_page",
    "render_architecture_patent_page",
]
