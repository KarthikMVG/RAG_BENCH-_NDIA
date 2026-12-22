"""
Benchmark Leaderboard Page for RAG-Bench India.
Displays factorial performance metrics, multi-select filters, and Plotly grouped bar chart.
"""
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
SCORES_CSV = RESULTS_DIR / "scores.csv"


def render_leaderboard_page():
    st.markdown('<div class="section-title">Factorial Benchmark Leaderboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Systematic empirical evaluation of 18 factorial configurations '
        '(3 chunking strategies × 2 retrieval models × 3 generation backends) across 4 Indian domain corpora.</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Factorial Space", "18 Configs", "3 × 2 × 3 Design")
    k2.metric("Benchmark Dataset", "403 Items", "4 Native Corpora")
    k3.metric("Best All-Round Pipeline", "Proposition + FAISS + Gemini", "Overall Mean: 0.5590")
    k4.metric("Max Faithfulness", "Fixed + FAISS + Gemini", "0.9708 (97.1% Grounded)")

    st.markdown("---")

    if not SCORES_CSV.exists():
        st.warning(f"Benchmark results file not found at .")
        return

    df_scores = pd.read_csv(SCORES_CSV)
    metric_cols = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
    
    if "overall_mean" not in df_scores.columns:
        df_scores["overall_mean"] = df_scores[metric_cols].mean(axis=1)

    df_scores = df_scores.sort_values(by="overall_mean", ascending=False).reset_index(drop=True)
    df_scores.index += 1

    with st.expander("Filter Benchmark Configurations", expanded=False):
        f_col1, f_col2, f_col3 = st.columns(3)
        all_chunks = sorted(df_scores["chunking"].unique())
        all_retrievers = sorted(df_scores["retriever"].unique())
        all_llms = sorted(df_scores["llm"].unique())

        sel_chunking = f_col1.multiselect("Chunking Strategy", all_chunks, default=all_chunks)
        sel_retriever = f_col2.multiselect("Retriever Model", all_retrievers, default=all_retrievers)
        sel_llm = f_col3.multiselect("LLM Backend", all_llms, default=all_llms)

    f_df = df_scores[
        df_scores["chunking"].isin(sel_chunking) &
        df_scores["retriever"].isin(sel_retriever) &
        df_scores["llm"].isin(sel_llm)
    ]

    st.markdown('<div class="section-title">Empirical RAGAS Performance Matrix</div>', unsafe_allow_html=True)
    
    display_cols = ["chunking", "retriever", "llm", "faithfulness", "answer_relevancy", "context_recall", "context_precision", "overall_mean"]
    st.dataframe(
        f_df[display_cols].style
        .highlight_max(subset=metric_cols + ["overall_mean"], color="#1E3A8A")
        .format({c: "{:.4f}" for c in metric_cols + ["overall_mean"]}),
        use_container_width=True,
    )

    csv_data = f_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Benchmark CSV Data",
        data=csv_data,
        file_name="rag_bench_india_scores.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # Per-Corpora Performance Matrix & Theoretical Rationale Breakdown
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title" style="margin-top:1.75rem;">Per-Corpus Benchmark Performance Matrices</div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="dark-card" style="margin-bottom:1rem; border-left:3px solid #3B82F6;">
        <div class="dark-card-header" style="color:#60A5FA;">Theoretical Architectural Rationale: Macro & Micro Determinants</div>
        <div style="font-size:0.86rem; color:#CBD5E1; line-height:1.55;">
            <p style="margin-bottom:0.4rem;">
                <b>• Corpus Architecture (Macro):</b> Structural typography governs the optimal chunking strategy. Highly codified legal statutes require <i>Proposition Chunking</i> to isolate independent statutory provisions without cross-clause bleeding, whereas agricultural guides require <i>Semantic Chunking</i> to preserve multi-sentence symptom-to-treatment contexts.
            </p>
            <p style="margin:0;">
                <b>• Query Syntax (Micro):</b> Inverted keyword search (<i>BM25</i>) dominates specific statutory section, fine, and penalty lookups, while dense vector search (<i>FAISS</i>) excels at high-level descriptive and semantic inquiries.
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    scores_corpus_path = RESULTS_DIR / "scores_by_corpus.csv"
    if scores_corpus_path.exists():
        df_corpus_all = pd.read_csv(scores_corpus_path)
    else:
        df_corpus_all = f_df.copy()
        df_corpus_all["corpus"] = "general"

    tab_legal, tab_govt, tab_edu, tab_agri = st.tabs([
        "Legal",
        "Government",
        "Educational",
        "Agricultural",
    ])

    corpus_tabs = [
        (tab_legal, "legal", "Codified statutory acts (IT Act 2000, RTI Act, BNS) prioritizing clause isolation."),
        (tab_govt, "government", "Citizen charters, digital public infrastructure, and welfare scheme eligibility."),
        (tab_edu, "educational", "Pedagogical frameworks (NEP 2020, RTE Act) and academic compendia."),
        (tab_agri, "agricultural", "Agronomic advisories, pest containment protocols, and crop nutrition guides."),
    ]

    for tab_obj, corp_key, corp_desc in corpus_tabs:
        with tab_obj:
            st.caption(corp_desc)
            if "corpus" in df_corpus_all.columns:
                c_df = df_corpus_all[df_corpus_all["corpus"] == corp_key].copy()
            else:
                c_df = df_corpus_all.copy()

            if not c_df.empty:
                c_df = c_df.sort_values(by="overall_mean", ascending=False).reset_index(drop=True)
                c_df.index += 1
                c_display = [c for c in display_cols if c in c_df.columns]
                df_filtered = c_df[c_display].copy()

                def highlight_rank_1(row):
                    if row.name == 1:
                        return ['background-color: rgba(30, 58, 138, 0.35); font-weight: 600;'] * len(row)
                    return [''] * len(row)

                styled_df = (
                    df_filtered.style
                    .apply(highlight_rank_1, axis=1)
                    .highlight_max(
                        subset=[c for c in metric_cols + ["overall_mean"] if c in df_filtered.columns],
                        props='background-color: #1D4ED8; color: #FFFFFF; font-weight: 700;'
                    )
                    .format({c: "{:.4f}" for c in metric_cols + ["overall_mean"] if c in df_filtered.columns})
                )

                st.dataframe(
                    styled_df,
                    height=260,
                    use_container_width=True,
                )

                st.download_button(
                    label=f"Download {corp_key.capitalize()} Benchmark CSV",
                    data=df_filtered.to_csv(index=False).encode('utf-8'),
                    file_name=f"rag_bench_{corp_key.lower()}_matrix.csv",
                    mime="text/csv",
                    use_container_width=False,
                    key=f"dl_{corp_key}_csv",
                )
            else:
                st.info(f"No benchmark records found for {corp_key} domain.")

    # -------------------------------------------------------------------------
    # Plotly Grouped Bar Chart (Clustered Bars bounded in [0.0, 1.0])
    # -------------------------------------------------------------------------
    st.markdown('<div class="section-title" style="margin-top:1.5rem;">Comparative RAGAS Metric Attribution (Grouped Bar Chart)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Statistically valid clustered representation of bounded probability metrics [0.0, 1.0] across architectures.</div>',
        unsafe_allow_html=True,
    )

    chart_df = f_df.copy()
    chart_df["config_label"] = (
        chart_df["chunking"].str.upper() + " | " +
        chart_df["retriever"].str.upper() + " | " +
        chart_df["llm"].str.upper()
    )

    fig = go.Figure()

    metric_meta = [
        ("faithfulness", "Faithfulness", "#3B82F6"),
        ("answer_relevancy", "Answer Relevancy", "#10B981"),
        ("context_recall", "Context Recall", "#F59E0B"),
        ("context_precision", "Context Precision", "#8B5CF6"),
    ]

    for col, name, color in metric_meta:
        fig.add_trace(go.Bar(
            name=name,
            x=chart_df["config_label"],
            y=chart_df[col],
            marker_color=color,
            hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.4f}<extra></extra>"
        ))

    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#1E293B",
        height=520,
        margin=dict(l=40, r=30, t=30, b=120),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            tickangle=-25,
            tickfont=dict(color="#94A3B8", size=10),
            gridcolor="#334155",
            showline=True,
            linecolor="#334155",
        ),
        yaxis=dict(
            title=dict(text="Score (Bounded [0.0, 1.0])", font=dict(color="#94A3B8", size=11)),
            range=[0.0, 1.05],
            gridcolor="#334155",
            tickfont=dict(color="#94A3B8", size=10),
            showline=True,
            linecolor="#334155",
        ),
    )

    st.plotly_chart(fig, use_container_width=True)
