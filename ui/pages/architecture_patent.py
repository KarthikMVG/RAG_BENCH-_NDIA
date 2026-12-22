"""
Architecture & Patent View for RAG-Bench India.
Displays Graphviz pipeline schema and Form 2 patent complete specification claims (Claims 1 to 4).
"""
import streamlit as st
from ui.components import render_pipeline_graphviz


def render_architecture_patent_page():
    """Render Tab 5: System Architecture & Patent Form 2 Claims."""
    st.markdown('<div class="section-title">System Architecture & Patent Specifications</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Implementation details and claims mapping under the Indian Patent Act 1970 (Form 2 Complete Specification).</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Patent Form 2: Complete Specification Claims")

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown("""
        <div class="dark-card" style="margin-bottom: 1rem;">
            <div class="dark-card-header">Patent Claim 1 (Independent)</div>
            <div class="dark-card-title">Domain-Aware Modular Factorial Framework</div>
            <div class="dark-card-body">
                A domain-aware modular retrieval-augmented generation system comprising an orthogonal factorial evaluation framework across four native Indian domain corpora:
                <ul style="margin-top: 0.4rem; padding-left: 1.2rem;">
                    <li><b>Legal Domain:</b> Information Technology Act 2000, Karnataka State Acts, and Bharatiya Nyaya Sanhita 2023.</li>
                    <li><b>Educational Domain:</b> National Education Policy (NEP 2020) and Right to Education (RTE Act 2009).</li>
                    <li><b>Government Domain:</b> Right to Information (RTI Act 2005) and Digital India Public Infrastructure.</li>
                    <li><b>Agricultural Domain:</b> ICAR Agronomic Crop Protocols, Soil Health Guidelines, and PM-KISAN Direct Benefit Transfer.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="dark-card" style="margin-bottom: 1rem;">
            <div class="dark-card-header">Patent Claim 3 (Dependent on Claim 1)</div>
            <div class="dark-card-title">ML-Driven Configuration Recommendation Engine</div>
            <div class="dark-card-body">
                The system as claimed in Claim 1, further comprising a machine learning recommendation subsystem utilizing a Random Forest classifier:
                <ul style="margin-top: 0.4rem; padding-left: 1.2rem;">
                    <li>Extracts quantitative linguistic features (mean word length, noun phrase density, numeric token density, token count) via spaCy syntactic profiling.</li>
                    <li>Maps document and query syntactic attributes to Pareto-optimal architecture configurations (Chunking × Retriever × LLM Backend).</li>
                    <li>Outputs execution confidence scores and deterministic configuration recommendations without manual trial-and-error.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="dark-card" style="margin-bottom: 1rem;">
            <div class="dark-card-header">Patent Claim 2 (Dependent on Claim 1)</div>
            <div class="dark-card-title">Multi-Strategy Document Segmentation</div>
            <div class="dark-card-body">
                The system as claimed in Claim 1, wherein the document segmentation subsystem dynamically selects between three distinct chunking methodologies:
                <ul style="margin-top: 0.4rem; padding-left: 1.2rem;">
                    <li><b>Fixed Token Windows:</b> Uniform 512-token windows with sliding overlap preserving contiguous statutory context.</li>
                    <li><b>Semantic Similarity:</b> Adaptive sentence clustering segmenting text along dense vector cosine distance boundaries.</li>
                    <li><b>Atomic Proposition Decomposition:</b> Deconstructing complex statutory provisions and multi-clause rules into standalone, self-contained atomic assertions.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="dark-card" style="margin-bottom: 1rem;">
            <div class="dark-card-header">Patent Claim 4 (Dependent on Claim 1)</div>
            <div class="dark-card-title">Atomic Hallucination Verification Engine</div>
            <div class="dark-card-body">
                The system as claimed in Claim 1, further comprising an atomic factual verification gate safeguarding public domain advisory queries:
                <ul style="margin-top: 0.4rem; padding-left: 1.2rem;">
                    <li>Decomposes unverified candidate responses into granular atomic factual assertions using dependency-based syntactic splitting.</li>
                    <li>Performs bi-directional token containment and lexical overlap grounding against retrieved source evidence chunks.</li>
                    <li>Suppresses unsupported or hallucinated assertions and formats verified outputs with evidence citations and certainty indices.</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Intellectual Property & Institutional Affiliation")

    i1, i2 = st.columns(2, gap="large")

    with i1:
        st.markdown("""
        <div class="dark-card">
            <div class="dark-card-header">Academic Institution</div>
            <div class="dark-card-title">New Horizon College of Engineering</div>
            <div class="dark-card-body">
                <b>Department:</b> Computer Science & Engineering (Data Science)<br>
                <b>Programme:</b> Bachelor of Engineering (Final Year Thesis)<br>
                <b>Location:</b> Bangalore, Karnataka, India<br>
                <b>Project Guide:</b> Prof. Kavitha U
            </div>
        </div>
        """, unsafe_allow_html=True)

    with i2:
        st.markdown("""
        <div class="dark-card">
            <div class="dark-card-header">Patent Filing Details</div>
            <div class="dark-card-title">Patent Form 2 (Complete Specification)</div>
            <div class="dark-card-body">
                <b>Title:</b> Domain-Aware Modular Retrieval-Augmented Generation System with Atomic Hallucination Verification and Adaptive ML-based Configuration Recommender<br>
                <b>Inventors:</b> Prof. Kavitha U, Shaik Abdul Latif, Sharaj G S, Vishal Priya Ranjan S, Karthik M<br>
                <b>Applicant:</b> New Horizon College of Engineering, Bangalore
            </div>
        </div>
        """, unsafe_allow_html=True)
