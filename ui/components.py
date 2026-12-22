"""
Shared UI Components & Graphviz Visualizations for RAG-Bench India.
"""
import streamlit as st


def render_header():
    """Render publication-grade typographic header."""
    st.markdown("""
    <div class="header-container">
        <div class="header-title">RAG-Bench India</div>
        <div class="header-sub">
            Empirical Benchmark & Adaptive Recommender System for Indian Legal, Agricultural, Governance, and Educational Domains
            &nbsp;•&nbsp; New Horizon College of Engineering
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar_badges():
    """Render sleek minimalist sidebar metrics without emojis or operational bloat."""
    with st.sidebar:
        st.markdown("""
        <div style="padding-bottom: 0.75rem; border-bottom: 1px solid #334155; margin-bottom: 1rem;">
            <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.01em;">
                Benchmark Metadata
            </div>
            <div style="font-size: 0.78rem; color: #94A3B8; margin-top: 0.15rem;">
                Empirical Evaluation System
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="display: flex; flex-direction: column; gap: 0.65rem; margin-bottom: 1.5rem;">
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.65rem 0.85rem;">
                <div style="font-size: 0.7rem; text-transform: uppercase; color: #94A3B8; font-weight: 600; letter-spacing: 0.05em;">Factorial Space</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-top: 0.15rem;">18 Configurations (3 × 2 × 3)</div>
            </div>
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.65rem 0.85rem;">
                <div style="font-size: 0.7rem; text-transform: uppercase; color: #94A3B8; font-weight: 600; letter-spacing: 0.05em;">Domain Corpora</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-top: 0.15rem;">4 Native Indian Sets</div>
            </div>
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.65rem 0.85rem;">
                <div style="font-size: 0.7rem; text-transform: uppercase; color: #94A3B8; font-weight: 600; letter-spacing: 0.05em;">Ground-Truth Benchmark</div>
                <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-top: 0.15rem;">403 QA Pairs</div>
            </div>
            <div style="background: #1E293B; border: 1px solid #334155; border-radius: 6px; padding: 0.65rem 0.85rem;">
                <div style="font-size: 0.7rem; text-transform: uppercase; color: #94A3B8; font-weight: 600; letter-spacing: 0.05em; margin-bottom: 0.4rem;">Evaluation LLM Backends</div>
                <div style="display: flex; flex-direction: column; gap: 0.35rem;">
                    <div style="font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.76rem; color: #38BDF8;">
                        • Gemini 3.1 Flash-Lite <span style="color: #64748B;">(Google)</span>
                    </div>
                    <div style="font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.76rem; color: #10B981;">
                        • DeepSeek V4 Flash <span style="color: #64748B;">(DeepSeek)</span>
                    </div>
                    <div style="font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.76rem; color: #A78BFA;">
                        • Qwen 3.8 27B <span style="color: #64748B;">(Groq)</span>
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_pipeline_graphviz():
    """Render publication-grade Graphviz flowchart of the RAG-Bench India architecture."""
    dot_source = """
    digraph RAG_Pipeline {
        graph [bgcolor="transparent", rankdir="LR", pad="0.2", nodesep="0.45", ranksep="0.6"];
        node [shape="rect", style="filled,rounded", fillcolor="#1E293B", fontcolor="#F8FAFC", color="#3B82F6", penwidth="1.6", fontname="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto", fontsize="11"];
        edge [color="#64748B", penwidth="1.4", fontcolor="#94A3B8", fontname="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto", fontsize="9"];

        Query [label="User Query / Document
(PDF, Word, Text, Image)", fillcolor="#0F172A", color="#38BDF8"];
        Profiler [label="spaCy Feature Profiler
(6 Syntactic Attributes)"];
        Recommender [label="Random Forest Recommender
(Gini Importance Routing)"];
        ConfigTuple [label="Architecture Tuple
(Chunking × Retriever × LLM)", fillcolor="#1E293B", color="#F59E0B"];
        Indexer [label="Chunker & Indexer
(FAISS / BM25 Index)"];
        Generator [label="LLM Generator
(Gemini / DeepSeek / Groq)"];
        Verifier [label="Patent Claim 4 Verifier
(Atomic Claim Extraction)", fillcolor="#1E293B", color="#EC4899"];
        Output [label="Verified Answer
+ Grounding Evidence Badges", fillcolor="#064E3B", color="#10B981"];

        Query -> Profiler [label="Extracts Syntax"];
        Profiler -> Recommender [label="Feature Vector"];
        Recommender -> ConfigTuple [label="Predicts"];
        ConfigTuple -> Indexer [label="Configures"];
        Query -> Indexer [label="Retrieves Evidence"];
        Indexer -> Generator [label="Top-k Context"];
        Query -> Generator [label="Synthesizes"];
        Generator -> Verifier [label="Candidate Claims"];
        Indexer -> Verifier [label="Context Chunks"];
        Verifier -> Output [label="Filters Unsupported"];
    }
    """
    st.graphviz_chart(dot_source, use_container_width=True)
